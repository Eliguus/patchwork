"""Results database and trajectory files. SQLite, so a run can be stopped and resumed."""

from __future__ import annotations

import gzip
import json
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import AgentConfig

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments(
  name TEXT PRIMARY KEY, created TEXT NOT NULL, fingerprint TEXT NOT NULL,
  provenance TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS configs(hash TEXT PRIMARY KEY, name TEXT, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, experiment TEXT NOT NULL REFERENCES experiments(name),
  position INTEGER NOT NULL, task TEXT NOT NULL, repo TEXT NOT NULL, agent TEXT NOT NULL,
  config_hash TEXT NOT NULL REFERENCES configs(hash), repeat INTEGER NOT NULL,
  state TEXT NOT NULL DEFAULT 'pending' CHECK(state IN ('pending','running','done')),
  status TEXT, resolved INTEGER, reason TEXT, steps INTEGER, tokens INTEGER,
  prompt_tokens INTEGER, completion_tokens INTEGER, seconds REAL, bad_calls INTEGER,
  grade TEXT, diff TEXT, trajectory TEXT, started TEXT, finished TEXT, extra TEXT,
  infra_retries INTEGER NOT NULL DEFAULT 0,
  UNIQUE(experiment, task, config_hash, repeat));
CREATE TABLE IF NOT EXISTS infra_failures(
  id INTEGER PRIMARY KEY, run INTEGER NOT NULL REFERENCES runs(id), time TEXT, error TEXT);
"""


def now() -> str:
    """Current UTC time as text."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    """One results directory: ``results.sqlite`` plus ``trajectories/``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "trajectories").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "results.sqlite", isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        """Close the database."""
        self.db.close()

    def create(self, name: str, fingerprint: str, provenance: dict[str, Any],
               agents: Iterable[AgentConfig], plan: list[dict[str, Any]]) -> None:
        """Queue an experiment. Calling it again with the same definition changes nothing."""
        old = self.db.execute("SELECT fingerprint FROM experiments WHERE name=?",
                              (name,)).fetchone()
        if old:
            if old["fingerprint"] != fingerprint:
                raise ValueError(f"experiment {name!r} already exists with a different "
                                 "definition; give the changed one a new name")
            return
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.execute("INSERT INTO experiments VALUES(?,?,?,?)",
                            (name, now(), fingerprint, json.dumps(provenance)))
            for a in agents:
                self.db.execute("INSERT OR IGNORE INTO configs VALUES(?,?,?)",
                                (a.hash(), a.name, json.dumps(asdict(a))))
            self.db.executemany(
                "INSERT INTO runs(experiment,position,task,repo,agent,config_hash,repeat) "
                "VALUES(:experiment,:position,:task,:repo,:agent,:config_hash,:repeat)", plan)
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def recover(self, name: str) -> int:
        """Put runs that were interrupted back in the queue. Returns how many."""
        return self.db.execute("UPDATE runs SET state='pending', started=NULL "
                               "WHERE experiment=? AND state='running'", (name,)).rowcount

    def claim(self, name: str) -> sqlite3.Row | None:
        """Take the next run in order."""
        return self.db.execute(
            "UPDATE runs SET state='running', started=? WHERE id=(SELECT id FROM runs WHERE "
            "experiment=? AND state='pending' ORDER BY position LIMIT 1) RETURNING *",
            (now(), name)).fetchone()

    def infra_failure(self, run_id: int, error: str, max_retries: int) -> bool:
        """Log a harness failure. True if the run was queued again, False if it gave up."""
        self.db.execute("BEGIN IMMEDIATE")
        self.db.execute("INSERT INTO infra_failures(run,time,error) VALUES(?,?,?)",
                        (run_id, now(), error[:2000]))
        used = self.db.execute("SELECT infra_retries FROM runs WHERE id=?",
                               (run_id,)).fetchone()[0]
        retry = used < max_retries
        if retry:
            self.db.execute("UPDATE runs SET state='pending', infra_retries=infra_retries+1 "
                            "WHERE id=?", (run_id,))
        else:
            self.db.execute("UPDATE runs SET state='done', status='infra_failed', resolved=0, "
                            "reason='infrastructure', finished=? WHERE id=?", (now(), run_id))
        self.db.execute("COMMIT")
        return retry

    def finish(self, run_id: int, **values: Any) -> None:
        """Save a result. The run becomes ``done`` in the same transaction."""
        values = {**values, "state": "done", "finished": now()}
        sets = ", ".join(f"{k}=:{k}" for k in values)
        self.db.execute(f"UPDATE runs SET {sets} WHERE id=:id", {**values, "id": run_id})

    def runs(self, name: str, only_done: bool = True) -> list[sqlite3.Row]:
        """Runs of an experiment in execution order."""
        extra = " AND state='done'" if only_done else ""
        return self.db.execute(f"SELECT * FROM runs WHERE experiment=?{extra} ORDER BY position",
                               (name,)).fetchall()

    def infra_count(self, name: str) -> int:
        """How many infrastructure failures an experiment had."""
        return self.db.execute("SELECT COUNT(*) FROM infra_failures JOIN runs ON run=runs.id "
                               "WHERE experiment=?", (name,)).fetchone()[0]


class TrajectoryWriter:
    """Writes steps as they happen, then compresses the file."""

    def __init__(self, root: Path, run_id: int):
        self.final = root / "trajectories" / f"{run_id:06d}.jsonl.gz"
        self.partial = self.final.with_suffix("")
        self.file = open(self.partial, "w", encoding="utf-8", newline="\n")  # noqa: SIM115

    def __call__(self, event: dict[str, Any]) -> None:
        self.file.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.file.flush()

    def close(self) -> str:
        """Compress and return the path relative to the store."""
        self.file.close()
        self.final.write_bytes(gzip.compress(self.partial.read_bytes(), mtime=0))
        self.partial.unlink()
        return f"trajectories/{self.final.name}"


def read_trajectory(root: str | Path, name: str) -> list[dict[str, Any]]:
    """Read a saved trajectory."""
    with gzip.open(Path(root) / name, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
