"""Experiment and agent configuration. Every run is defined by one committed YAML file."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

FACTORS = "abcd"
#: The eight cells of the 2^(4-1) design with D = ABC.
FACTORIAL_CELLS = ("", "ad", "bd", "cd", "ab", "ac", "bc", "abcd")


@dataclass(frozen=True)
class Limits:
    """Limits that are identical in every configuration of an experiment."""

    max_steps: int = 40
    max_tokens: int = 800_000  # prompt + completion tokens, summed over all calls
    max_wall_seconds: int = 1800
    command_seconds: int = 120
    max_output_chars: int = 10_000


@dataclass(frozen=True)
class ModelSettings:
    """Everything needed to reproduce the model server. A tag alone is not a version."""

    kind: str = "llama-server"  # or "replay"
    url: str = "http://127.0.0.1:8080"
    name: str = ""
    weights_sha256: str = ""
    server_version: str = ""
    context_length: int = 32_768
    max_completion_tokens: int = 2048
    # The model card's values without thinking. Its presence penalty of 1.5 is left out,
    # because edits must repeat existing code exactly.
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    seed: int = 0
    thinking: bool = False
    parallel_slots: int = 1
    replay_file: str = ""


@dataclass(frozen=True)
class AgentConfig:
    """One agent under test: either the built-in agent with factors, or an external command."""

    name: str
    factors: str = ""
    kind: str = "builtin"  # or "command"
    command: tuple[str, ...] = ()
    limits: Limits = field(default_factory=Limits)
    model: ModelSettings = field(default_factory=ModelSettings)

    def __post_init__(self) -> None:
        if self.kind not in ("builtin", "command"):
            raise ValueError(f"agent {self.name!r}: unknown kind {self.kind!r}")
        if self.kind == "command" and not self.command:
            raise ValueError(f"agent {self.name!r}: kind 'command' needs a command")
        if set(self.factors) - set(FACTORS) or len(set(self.factors)) != len(self.factors):
            raise ValueError(f"agent {self.name!r}: bad factors {self.factors!r}")

    def has(self, factor: str) -> bool:
        """Whether a factor (a, b, c or d) is switched on."""
        return factor in self.factors

    def hash(self) -> str:
        """Identity of the configuration. Prompts are included because they change behaviour."""
        payload = asdict(self)
        payload["prompt"] = prompt_text("system")
        return digest(payload)[:16]


@dataclass(frozen=True)
class Experiment:
    """A task list crossed with agents and repeats."""

    name: str
    tasks: str
    agents: tuple[AgentConfig, ...]
    repeats: int = 1
    order_seed: int = 0
    infra_retries: int = 2
    min_free_disk_gb: float = 5.0

    def agent(self, name: str) -> AgentConfig:
        """Look an agent up by name."""
        for a in self.agents:
            if a.name == name:
                return a
        raise KeyError(f"no agent {name!r}; have {[a.name for a in self.agents]}")


def digest(value: Any) -> str:
    """SHA-256 of a value in canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def prompt_text(name: str) -> str:
    """Read a prompt shipped with the package."""
    return (Path(__file__).parent / "prompts" / f"{name}.txt").read_text(encoding="utf-8")


def load_experiment(path: str | Path) -> Experiment:
    """Load an experiment. Unknown keys are errors, so a typo cannot silently use a default."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    limits, model = raw.pop("limits", {}), raw.pop("model", {})
    agents = []
    for spec in raw.pop("agents"):
        spec = dict(spec)
        agents.append(
            AgentConfig(
                limits=Limits(**{**limits, **spec.pop("limits", {})}),
                model=ModelSettings(**{**model, **spec.pop("model", {})}),
                command=tuple(spec.pop("command", ())),
                **spec,
            )
        )
    if len({a.name for a in agents}) != len(agents):
        raise ValueError("agent names must be unique")
    return Experiment(agents=tuple(agents), **raw)
