# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""A session's record: an append-only JSONL file, one entry per line, each line checked by its own CRC.

    {"v": 1, "seq": n, "ts": wall s, "mono": monotonic s, "run": run id, "epoch": e, "type": ..., <body>, "crc": "8hex"}

- Appending is O(1) on the caller's thread (the event loop never waits for the disk): the line is encoded there and
  queued; one writer thread writes the lines in order, fsyncs at once after a batch holding a durable entry
  (entries.DURABLE, or durable=True), else every fsync_every_s. Whole-file writes (the session's current.json, the
  world's snapshot) go through the same thread, so they keep their order with the lines.
- lag_s() says how long the oldest entry not yet on the disk has waited (the harness warns past 30 s and pauses its
  goal past 60 s: without its record a restart cannot be trusted); error is the last failure the writer met.
- read_log() checks every line: a torn last line (a crash in the middle of its write) is dropped; a bad line before
  the end stops the reading there and is reported, the caller then sets the file aside and opens a new epoch from the
  last checkpoint. repair() also cuts a torn last line away, before a writer appends again.
- StoreLock: one Site per store (fcntl's exclusive lock on <store>/harness.lock).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import queue
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cap_harness.entries import DURABLE

logger = logging.getLogger(__name__)

VERSION = 1


def _canonical(entry: dict[str, Any]) -> str:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def encode(entry: dict[str, Any]) -> str:
    """The line for an entry (without its crc): the entry, then its crc over the rest."""
    body = {k: v for k, v in entry.items() if k != "crc"}
    crc = f"{zlib.crc32(_canonical(body).encode()):08x}"
    return _canonical({**body, "crc": crc}) + "\n"


def decode(line: str) -> dict[str, Any] | None:
    """The entry of a line, or None when it does not parse or its crc does not match."""
    try:
        entry = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(entry, dict) or not isinstance(entry.get("crc"), str):
        return None
    crc = entry.pop("crc")
    if f"{zlib.crc32(_canonical(entry).encode()):08x}" != crc:
        return None
    return entry


@dataclass
class ReadResult:
    entries: list[dict[str, Any]] = field(default_factory=list)
    torn_tail: bool = False                  # the last line was cut short and dropped
    corrupt_at: int | None = None            # the 0-based line where a bad line stopped the reading (not the last)
    good_bytes: int = 0                      # the file's length up to the end of its last good line

    @property
    def next_seq(self) -> int:
        return int(self.entries[-1]["seq"]) + 1 if self.entries else 0


RepairResult = ReadResult


def read_log(path: Path) -> ReadResult:
    """The entries of a record, checked (see the module's note)."""
    out = ReadResult()
    if not path.exists():
        return out
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    complete = raw.endswith(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    for i, b in enumerate(lines):
        last = i == len(lines) - 1
        entry = decode(b.decode("utf-8", errors="replace"))
        if entry is None or (last and not complete):
            if last:
                out.torn_tail = True
            else:
                out.corrupt_at = i
            break
        out.entries.append(entry)
        out.good_bytes += len(b) + 1
    return out


def repair(path: Path) -> ReadResult:
    """The record read (read_log) and, when its last line was torn, cut back to its last whole line - so a writer can
    append to it again (a torn line left in place would be mid-file, and read as corruption). A bad line before the
    end is the caller's to set aside."""
    res = read_log(path)
    if res.torn_tail and res.corrupt_at is None:
        os.truncate(path, res.good_bytes)
        res.torn_tail = False
    return res


class SessionLog:
    """The writer of one record (see the module's note). Not for two processes: the store's lock keeps one."""

    def __init__(self, path: Path, *, run_id: str, epoch: int = 0, next_seq: int = 0, fsync_every_s: float = 5.0,
                 clock: Any = time) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.epoch = int(epoch)
        self._seq = int(next_seq)
        self._fsync_every = float(fsync_every_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._oldest_pending: float | None = None     # monotonic time of the oldest item not yet written
        self._pending = 0
        self.error: str | None = None
        self.written = 0
        self.fsyncs = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self._closed_ok = True            # what its close's own flush came to
        self._thread = threading.Thread(target=self._run, name="harness-log", daemon=True)
        self._thread.start()

    # ---- the caller's side (any thread; the event loop's mostly)

    def append(self, type_: str, body: dict[str, Any] | None = None, *, durable: bool | None = None) -> dict[str, Any]:
        """The entry appended (its seq given here, in the order of the calls) - queued, not yet on the disk."""
        if self._closed:
            raise RuntimeError("the session's log is closed")
        with self._lock:
            entry = {"v": VERSION, "seq": self._seq, "ts": round(self._clock.time(), 6),
                     "mono": round(self._clock.monotonic(), 6), "run": self.run_id, "epoch": self.epoch,
                     "type": str(type_), **(body or {})}
            self._seq += 1
            line = encode(entry)
            if self._oldest_pending is None:
                self._oldest_pending = self._clock.monotonic()
            self._pending += 1
        self._q.put(("line", line, type_ in DURABLE if durable is None else bool(durable)))
        return entry

    def write_file(self, path: Path, text: str, *, durable: bool = True) -> None:
        """A whole file replaced (written aside, then renamed) by the writer, in its order with the lines."""
        with self._lock:
            if self._oldest_pending is None:
                self._oldest_pending = self._clock.monotonic()
            self._pending += 1
        self._q.put(("file", (Path(path), text), durable))

    def new_epoch(self, epoch: int) -> None:
        with self._lock:
            self.epoch = int(epoch)

    @property
    def next_seq(self) -> int:
        with self._lock:
            return self._seq

    def lag_s(self) -> float:
        """How long the oldest entry not yet on the disk has waited [s] (0: all written)."""
        with self._lock:
            return 0.0 if self._oldest_pending is None else max(0.0, self._clock.monotonic() - self._oldest_pending)

    def flush(self, timeout: float | None = 10.0) -> bool:
        """Everything appended so far written and fsynced (True), or not by the timeout. A closed record's: what its
        close came to, at once - its writer is gone."""
        if self._closed:
            return self._closed_ok
        done = threading.Event()
        self._q.put(("barrier", done, True))
        return done.wait(timeout)

    def close(self, timeout: float = 10.0) -> bool:
        if self._closed:
            return self._closed_ok
        ok = self._closed_ok = self.flush(timeout)
        self._closed = True
        self._q.put(("stop", None, False))
        self._thread.join(timeout)
        return ok

    # ---- the writer thread

    def _run(self) -> None:
        f = None
        good: int | None = None              # the file's size after the last batch written whole
        last_sync = self._clock.monotonic()
        unsynced = False
        carry: list[tuple[str, Any, bool]] = []   # a batch that failed: written again first, the file cut back first
        while True:
            if carry:
                batch, carry = carry, []
            else:
                wait = max(0.05, self._fsync_every - (self._clock.monotonic() - last_sync)) if unsynced else None
                try:
                    batch = [self._q.get(timeout=wait)]
                except queue.Empty:
                    batch = []
            while True:                                   # what has queued meanwhile, in one go
                try:
                    batch.append(self._q.get_nowait())
                except queue.Empty:
                    break
            sync_now, barriers, stop = False, [], False
            try:
                if f is None:
                    f = open(self.path, "ab")             # noqa: SIM115 - kept open for the session
                    if good is not None:
                        f.truncate(good)                  # the part of a failed batch that did reach the file
                    good = os.fstat(f.fileno()).st_size
                for kind, item, durable in batch:
                    if kind == "line":
                        f.write(item.encode())
                        unsynced = True
                    elif kind == "file":
                        f.flush()
                        target, text = item
                        target.parent.mkdir(parents=True, exist_ok=True)
                        tmp = target.with_name(target.name + ".tmp")
                        with open(tmp, "w") as g:
                            g.write(text)
                            if durable:
                                g.flush()
                                os.fsync(g.fileno())
                        os.replace(tmp, target)
                        unsynced = True
                    elif kind == "barrier":
                        barriers.append(item)
                    elif kind == "stop":
                        stop = True
                    sync_now = sync_now or bool(durable)
                if unsynced and (sync_now or self._clock.monotonic() - last_sync >= self._fsync_every):
                    f.flush()
                    os.fsync(f.fileno())
                    self.fsyncs += 1
                    last_sync = self._clock.monotonic()
                    unsynced = False
                elif batch:
                    f.flush()
                good = os.fstat(f.fileno()).st_size
            except OSError as exc:                        # the batch again, first; lag_s() grows meanwhile
                self.error = f"{type(exc).__name__}: {exc}"
                logger.warning("[harness-log] %s: %s", self.path, self.error)
                if f is not None:
                    with contextlib.suppress(OSError):
                        f.close()
                f = None
                carry = batch
                time.sleep(0.5)
                continue
            self.error = None
            lines = sum(1 for k, _, _ in batch if k == "line")
            self.written += lines
            with self._lock:
                self._pending = max(0, self._pending - sum(1 for k, _, _ in batch if k in ("line", "file")))
                if self._pending == 0:
                    self._oldest_pending = None
            for b in barriers:
                b.set()                                   # a barrier is durable: its batch was fsynced
            if stop:
                with contextlib.suppress(OSError):
                    f.flush()
                    os.fsync(f.fileno())
                    f.close()
                return


class StoreLock:
    """One Site per store: an exclusive lock on <store>/harness.lock, held while the Site runs - its file's time moved
    on every HEARTBEAT_S while held, so that the next holder reads when this one was last alive (last_alive)."""

    HEARTBEAT_S = 5.0

    def __init__(self, store: Path) -> None:
        self.path = Path(store) / "harness.lock"
        self._fd: int | None = None
        self._beating: threading.Event | None = None

    def last_alive(self) -> float | None:
        """When the store's last holder was last alive - its file's time (wall clock): None with no file. Read before
        acquire (taking the lock writes the file)."""
        try:
            return self.path.stat().st_mtime
        except OSError:
            return None

    def _beat(self, stop: threading.Event) -> None:
        while not stop.wait(self.HEARTBEAT_S):
            with contextlib.suppress(OSError):
                os.utime(self.path)

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise RuntimeError(f"another Site holds {self.path}") from exc
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        self._fd = fd
        self._beating = threading.Event()
        threading.Thread(target=self._beat, args=(self._beating,), name="store-lock-beat", daemon=True).start()

    def release(self) -> None:
        if self._beating is not None:
            self._beating.set()
            self._beating = None
        if self._fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._fd, fcntl.LOCK_UN)
                os.close(self._fd)
            self._fd = None

    def __enter__(self) -> StoreLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
