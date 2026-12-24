"""The agent's tools. Factors A, B and C each change this toolbox; factor D is in context.py."""

from __future__ import annotations

import ast
import json
import re
import shlex
import tomllib
from collections.abc import Callable
from typing import Any

import tree_sitter_python
from tree_sitter import Language, Parser

from .config import AgentConfig
from .sandbox import Sandbox

WINDOW = 100
_PYTHON = Language(tree_sitter_python.language())


class ToolError(Exception):
    """A mistake the model can correct. The message is shown to it."""


def clip(text: str, limit: int) -> str:
    """Keep the start and end of long output; errors are usually at the end."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters omitted ...]\n{text[-half:]}"


def replace_once(raw: bytes, old: str, new: str) -> bytes:
    """Replace the single occurrence of ``old``. Keeps CRLF files CRLF."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ToolError("the file is not UTF-8 text") from e
    crlf = "\r\n" in text and "\n" not in text.replace("\r\n", "")
    if crlf:
        text, old, new = (s.replace("\r\n", "\n") for s in (text, old, new))
    count = text.count(old)
    if count == 0:
        raise ToolError("old_text was not found. Copy it exactly, including spaces.")
    if count > 1:
        raise ToolError(f"old_text appears {count} times. Include more lines to make it unique.")
    text = text.replace(old, new)
    return (text.replace("\n", "\r\n") if crlf else text).encode("utf-8")


def syntax_error(path: str, data: bytes) -> str | None:
    """Describe a syntax error in a Python, JSON or TOML file, or return None."""
    try:
        if path.endswith((".py", ".pyi")):
            ast.parse(data)
        elif path.endswith(".json"):
            json.loads(data)
        elif path.endswith(".toml"):
            tomllib.loads(data.decode("utf-8"))
    except SyntaxError as e:
        return f"line {e.lineno}: {e.msg}: {(e.text or '').strip()}"
    except ValueError as e:
        return str(e)
    return None


def find_definitions(source: bytes, name: str) -> list[tuple[int, int, str]]:
    """(first line, last line, header) of every class or function called ``name``."""
    found, stack = [], [Parser(_PYTHON).parse(source).root_node]
    while stack:
        node = stack.pop()
        if node.type in ("function_definition", "class_definition"):
            ident = node.child_by_field_name("name")
            if ident is not None and ident.text == name.encode():
                header = source[node.start_byte:node.end_byte].split(b"\n", 1)[0]
                found.append((node.start_point[0] + 1, node.end_point[0] + 1,
                              header.decode(errors="replace").strip()))
        stack.extend(node.children)
    return sorted(found)


def summarise_pytest(output: str, limit: int = 3000) -> str:
    """Reduce pytest output to its verdict, the failing tests and the first few error lines."""
    lines = output.splitlines()
    verdict = next((x.strip("= ") for x in reversed(lines)
                    if re.search(r"\d+ (passed|failed|error)|no tests ran", x)), "")
    failed = [x for x in lines if re.match(r"(FAILED|ERROR) ", x)]
    errors = [x for x in lines if x.startswith("E  ")]
    if not verdict:
        return clip("pytest did not finish normally:\n" + "\n".join(lines[-25:]), limit)
    parts = [verdict, *failed[:10]]
    if len(failed) > 10:
        parts.append(f"... and {len(failed) - 10} more")
    if errors:
        parts += ["First errors:", *errors[:15]]
    return clip("\n".join(parts), limit)


def _schema(name: str, description: str, required: dict[str, str],
            optional: dict[str, str] | None = None) -> dict[str, Any]:
    def prop(text: str) -> dict[str, str]:
        return {"type": "integer" if text.startswith("(int)") else "string",
                "description": text.removeprefix("(int) ")}
    props = {k: prop(v) for k, v in {**required, **(optional or {})}.items()}
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": list(required)}}}


class Toolbox:
    """The tools one configuration offers, bound to a sandbox."""

    def __init__(self, config: AgentConfig, sandbox: Sandbox):
        self.config, self.box = config, sandbox
        self.submitted = False
        path = "File path, relative to the repository root"
        self._tools: dict[str, tuple[dict[str, Any], Callable[..., str]]] = {}
        self._add(_schema("bash", "Run a shell command in the repository.",
                          {"command": "The command to run"}), self.bash)
        if config.has("a"):
            self._add(_schema("view_file", f"Show {WINDOW} numbered lines of a file.",
                              {"path": path}, {"line": "(int) First line to show, default 1"}),
                      self.view_window)
            self._add(_schema("search", "Search file contents with a regular expression.",
                              {"pattern": "Regular expression"},
                              {"path": "Directory or file to search, default everything"}),
                      self.search)
            self._add(_schema("find_symbol", "Find where a Python class or function is defined.",
                              {"name": "Exact name of the class or function"}), self.find_symbol)
        else:
            self._add(_schema("view_file", "Show a file.", {"path": path}), self.view_file)
        self._add(_schema("edit_file",
                          "Replace old_text, which must appear exactly once, with new_text. "
                          "To create a file, leave old_text empty.",
                          {"path": path, "old_text": "Exact text to replace",
                           "new_text": "Replacement text"}), self.edit_file)
        if config.has("c"):
            self._add(_schema("run_tests", "Run tests with pytest and get a short summary.",
                              {"target": "Test files or test ids, separated by spaces"}),
                      self.run_tests)
        self._add(_schema("submit", "Finish and hand in the current state of the repository.", {}),
                  self.submit)

    def _add(self, schema: dict[str, Any], fn: Callable[..., str]) -> None:
        self._tools[schema["function"]["name"]] = (schema, fn)

    @property
    def schemas(self) -> list[dict[str, Any]]:
        """Tool descriptions in the format chat models expect."""
        return [schema for schema, _ in self._tools.values()]

    def call(self, name: str, arguments: str | dict[str, Any]) -> tuple[str, bool]:
        """Run a tool. Returns its output and whether the call was well formed and worked."""
        try:
            if name not in self._tools:
                raise ToolError(f"there is no tool {name!r}; use one of {list(self._tools)}")
            args = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
            schema, fn = self._tools[name]
            spec = schema["function"]["parameters"]
            if not isinstance(args, dict):
                raise ToolError("arguments must be a JSON object")
            missing = set(spec["required"]) - set(args)
            unknown = set(args) - set(spec["properties"])
            if missing or unknown:
                raise ToolError(f"missing arguments {sorted(missing)}, unknown {sorted(unknown)}")
            for key, value in args.items():
                if spec["properties"][key]["type"] == "integer":
                    args[key] = int(value)
                elif not isinstance(value, str):
                    raise ToolError(f"{key} must be text")
            return clip(fn(**args), self.config.limits.max_output_chars), True
        except json.JSONDecodeError as e:
            return (f"Error: arguments are not valid JSON: {e}. If the call was cut off, "
                    "make it much shorter."), False
        except (ToolError, PermissionError, ValueError) as e:
            return f"Error: {e}", False
        except FileNotFoundError as e:
            return f"Error: file not found: {e}", False

    def bash(self, command: str) -> str:
        """Run a shell command."""
        seconds = self.config.limits.command_seconds
        r = self.box.exec(command, timeout=seconds)
        note = f"\n[stopped after {seconds} seconds]" if r.timed_out else ""
        return f"{r.output}{note}\n[exit code {r.exit_code}]"

    def view_file(self, path: str) -> str:
        """Baseline viewer: the plain file."""
        return self.box.read_file(path).decode("utf-8", errors="replace")

    def view_window(self, path: str, line: int = 1) -> str:
        """Factor A viewer: a window with line numbers."""
        lines = self.box.read_file(path).decode("utf-8", errors="replace").splitlines()
        start = max(1, min(line, max(1, len(lines))))
        end = min(len(lines), start + WINDOW - 1)
        body = "\n".join(f"{n:5} {lines[n - 1]}" for n in range(start, end + 1))
        return f"{path}, lines {start}-{end} of {len(lines)}\n{body}"

    def search(self, pattern: str, path: str = ".") -> str:
        """Factor A search: ripgrep where the sandbox has it, otherwise grep."""
        p, where = shlex.quote(pattern), shlex.quote(path)
        r = self.box.exec(
            "RG=$(command -v rg || ls /opt/patchwork/rg 2>/dev/null); "
            f'if [ -n "$RG" ]; then "$RG" -n --no-heading --color never -m 20 -e {p} -- {where}; '
            f"else grep -rnIE --exclude-dir=.git -m 20 -e {p} -- {where}; fi | cut -c1-300 "
            "| head -n 80; exit ${PIPESTATUS[0]}")
        if not r.output.strip():
            return "No matches."
        return r.output

    def find_symbol(self, name: str) -> str:
        """Factor A symbol lookup with tree-sitter."""
        if not name.isidentifier():
            raise ToolError("name must be a single Python identifier, such as MyClass")
        r = self.box.exec(f"git grep -lw --untracked -e {name} -- '*.py' | head -n 200")
        hits = []
        for path in r.output.splitlines():
            for start, end, header in find_definitions(self.box.read_file(path), name):
                hits.append(f"{path}:{start}-{end}: {header}")
        return "\n".join(hits[:50]) or f"No definition of {name} was found."

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        """Search and replace. Factor B rejects edits that break a file that parsed before."""
        if old_text:
            before = self.box.read_file(path)
            after = replace_once(before, old_text, new_text)
        else:
            try:
                self.box.read_file(path)
            except FileNotFoundError:
                before, after = b"", new_text.encode("utf-8")
            else:
                raise ToolError("the file exists; give the old_text to replace")
        if self.config.has("b"):
            problem = syntax_error(path, after)
            was_valid = not before or syntax_error(path, before) is None
            if problem and was_valid:
                raise ToolError(f"edit rejected, file unchanged. It would break {path}: {problem}")
        self.box.write_file(path, after)
        return f"Edited {path}."

    def run_tests(self, target: str) -> str:
        """Factor C: targeted tests with a short failure summary."""
        targets = " ".join(shlex.quote(t) for t in shlex.split(target))
        if not targets:
            raise ToolError("name at least one test file or test id")
        seconds = self.config.limits.command_seconds
        r = self.box.exec(
            f"python -m pytest -q --tb=short --color=no -rfE -p no:cacheprovider {targets}",
            timeout=seconds)
        if r.timed_out:
            return f"The tests did not finish within {seconds} seconds."
        return summarise_pytest(r.output)

    def submit(self) -> str:
        """End the run."""
        self.submitted = True
        return "Submitted."
