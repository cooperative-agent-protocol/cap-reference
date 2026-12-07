# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""What a process of the authority kernel must find again after it stops: one file (RFC-0004).

Write-ahead: the arbiter writes what it was given before any message of the step leaves it (bind before any
authority leaves), a gate writes what it keeps before the attestation or the use it records leaves.

A `save` replaces the file whole. The new content is written beside the old, and takes its name in one step; the
save returns when the content and the name are on the disk. A file that was being written when the power went is
never the one that is read. (A directory that is made for the file is not synced into its own parent: without it
the journal is a missing one.)

Between two saves a process may add what it was given, one line at a time (`append`: on the disk when it returns):
a state of many numbers is then written whole only now and then, and found again as the last save with those lines
done to it once more. The lines follow their state in the one file: there are none without it, and none of an
earlier one. A line that was being written when the power went is read only if all of it got there. Nothing had
left on it: what it records was given to the process, and is then done with nothing said of it - as if every
message of that step had been lost.

A write that fails raises, and what the process then has in memory is not what is kept: it says nothing more until
it has written again (the arbiter first takes up what is kept - `ArbiterNode`). Nothing is added to a file after a
write to it failed, nor to one that was read: its last line may be half a line. The next `save` writes it whole.

A file that is not there, or whose content cannot be read to its last whole line, is a lost journal: the kernel has
a rule for that (the arbiter closes the site until every earlier grant has ended; a gate that has lost its numbers
must not be started as the same gate - `GateNode`), so nothing here guesses. A file that is there and cannot be
opened or read now (`load` raises) is not lost: the process does not start on it.
"""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
from typing import Any

VERSION = 1


class Journal:
    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.saves = 0
        self.lines = 0                  # appended since the last save
        self.bytes = 0
        self._log: int | None = None    # the file as last saved, open at its end; None: nothing is added to it

    def __del__(self) -> None:
        try:
            self._close()
        except (OSError, AttributeError):
            pass

    def load(self) -> dict[str, Any] | None:
        """{"timeline": the clock its times were read off, "state": ..., "lines": [...]} as last saved and added
        to, or None."""
        self._close()
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return None
        try:                                                     # (what follows the last line end was not finished)
            doc, *lines = [json.loads(line) for line in raw.split(b"\n")[:-1]]
        except ValueError:                                       # a whole line that is no line: what it and those
            return self._set_aside()                             # after it recorded has left, and cannot be found
        if not isinstance(doc, dict) or doc.get("version") != VERSION or "state" not in doc:
            return self._set_aside()
        doc["lines"] = lines
        return doc

    def save(self, timeline: str, state: dict[str, Any]) -> None:
        self._close()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps({"version": VERSION, "timeline": timeline, "state": state}, separators=(",", ":")) + "\n"
        new = self.path.with_name(self.path.name + ".new")
        fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            _write(fd, data.encode("utf-8"))
        finally:
            os.close(fd)
        os.replace(new, self.path)
        _sync_dir(self.path.parent)
        self._log = os.open(self.path, os.O_WRONLY | os.O_APPEND)
        self.lines = self.bytes = 0
        self.saves += 1

    def append(self, record: Any) -> None:
        """One more thing done to the state last saved; on the disk when this returns."""
        data = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
        if self._log is None:
            raise OSError(errno.EIO, "nothing is added to this journal before its next save", str(self.path))
        fd, self._log = self._log, None                          # ... unless this line gets there whole
        try:
            _write(fd, data)
        except BaseException:
            os.close(fd)
            raise
        self._log = fd
        self.lines += 1
        self.bytes += len(data)

    def _close(self) -> None:
        fd, self._log = self._log, None                          # (a close that fails has closed all the same)
        if fd is not None:
            os.close(fd)

    def _set_aside(self) -> None:
        """A file whose content is no journal is kept for whoever looks into it, under another name if it can be."""
        try:
            os.replace(self.path, self.path.with_name(self.path.name + ".unreadable"))
        except OSError:
            pass


def _write(fd: int, data: bytes) -> None:
    """All of it, and on the disk."""
    rest = memoryview(data)
    while rest:
        n = os.write(fd, rest)
        if n <= 0:
            raise OSError(errno.EIO, "a write took nothing")
        rest = rest[n:]
    os.fsync(fd)


def _sync_dir(path: Path) -> None:
    """A name is on the disk when its directory is. (Where a directory cannot be synced at all - no POSIX system,
    or a file system without it - a name is as lasting as the system makes it.)"""
    if os.name != "posix":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise
    finally:
        os.close(fd)


class NoJournal:
    """Nothing is kept: every start is a start without a journal (tests, and runs that say so)."""
    saves = lines = bytes = 0

    def load(self) -> None:
        return None

    def save(self, timeline: str, state: dict[str, Any]) -> None:
        self.saves += 1
        self.lines = self.bytes = 0

    def append(self, record: Any) -> None:
        self.lines += 1
