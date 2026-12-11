# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""A session's store, opened: $store/harness.lock (one Site per store), $store/current.json (the session in use),
$store/sessions/<id>/ (log.jsonl, spill/, report). Opening one that holds a session takes it up again: the record
repaired (a torn last line cut), read, inspected; the caller then closes the calls a crash left open
(resume.close_dangling), marks the jobs interrupted and gives the model the note."""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cap_harness.log import SessionLog, StoreLock, repair
from cap_harness.resume import ResumeState, inspect


@dataclass
class OpenSession:
    session_id: str
    directory: Path
    log: SessionLog
    entries: list[dict[str, Any]]
    resumed: ResumeState | None             # None: a new session
    down_s: float | None                    # how long no Site held the store (a restart's gap): from alive_until
    lock: StoreLock
    alive_until: float | None = None        # when the last Site was last alive (wall clock): the later of its record's
    #                                         last line and its lock's last beat (StoreLock.last_alive)

    def close(self) -> None:
        self.log.close()
        self.lock.release()


def open_store(store: Path, *, new: bool = False, run_id: str | None = None) -> OpenSession:
    store = Path(store)
    lock = StoreLock(store)
    beat = lock.last_alive()                    # the last holder's last beat: before this one's own writes the file
    lock.acquire()
    run_id = run_id or f"run-{secrets.token_hex(4)}"
    current = store / "current.json"
    if current.exists() and not new:
        meta = json.loads(current.read_text())
        directory = store / "sessions" / meta["session_id"]
        res = repair(directory / "log.jsonl")
        if res.corrupt_at is not None:                # set aside; a new session (the operator is told by the caller)
            bad = directory / "log.jsonl"
            bad.rename(directory / f"log.corrupt-{int(time.time())}.jsonl")
            res = repair(directory / "log.jsonl")
        st = inspect(res.entries)
        down = until = None
        if res.entries:
            # alive till its last line at least, and past it while its lock still beat (a Site quiet in a long wait)
            until = float(res.entries[-1].get("ts", time.time()))
            if beat is not None:
                until = max(until, beat)
            down = max(0.0, time.time() - until)
        log = SessionLog(directory / "log.jsonl", run_id=run_id, epoch=st.epoch, next_seq=st.next_seq)
        return OpenSession(meta["session_id"], directory, log, list(res.entries), st, down, lock, until)
    session_id = f"s-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
    directory = store / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    log = SessionLog(directory / "log.jsonl", run_id=run_id)
    log.write_file(current, json.dumps({"session_id": session_id, "created": time.time()}))
    log.flush(10.0)
    return OpenSession(session_id, directory, log, [], None, None, lock)
