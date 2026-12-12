# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""The journal: what is found again is what was written whole, and anything else is a lost journal."""
from __future__ import annotations

import errno
import os
import stat

import pytest

from cap_sdk.authority.journal import Journal


def test_what_is_saved_and_added_is_found_again(tmp_path):
    path = tmp_path / "a.json"
    journal = Journal(path)
    assert journal.load() is None
    journal.save("line#1", {"n": 1})
    journal.append(["x", 1])
    journal.append(["y", 2])
    doc = Journal(path).load()
    assert (doc["timeline"], doc["state"], doc["lines"]) == ("line#1", {"n": 1}, [["x", 1], ["y", 2]])
    journal.save("line#1", {"n": 2})                                 # a save: what was added before is in it
    journal.append(["z", 3])
    doc = Journal(path).load()
    assert (doc["state"], doc["lines"]) == ({"n": 2}, [["z", 3]]) and list(tmp_path.iterdir()) == [path]


def test_a_line_that_was_being_written_is_not_read(tmp_path):
    path = tmp_path / "a.json"
    journal = Journal(path)
    journal.save("line#1", {})
    journal.append(["x"])
    with path.open("ab") as f:
        f.write(b'["y"]')                                            # the power went before its last byte
    assert Journal(path).load()["lines"] == [["x"]]


@pytest.mark.parametrize("damage", [
    lambda raw: raw.replace(b'["x"]', b'["x"'),                      # a whole line that is no line
    lambda raw: raw[:20],                                            # not even its state
    lambda raw: b"[]\n" + raw,                                       # another program's file
])
def test_a_file_that_cannot_be_read_to_its_last_whole_line_is_a_lost_journal(tmp_path, damage):
    """What the lines after a bad one recorded has left the process: a state without them is not the state."""
    path = tmp_path / "a.json"
    journal = Journal(path)
    journal.save("line#1", {})
    journal.append(["x"])
    journal.append(["y"])
    path.write_bytes(damage(path.read_bytes()))
    assert Journal(path).load() is None
    assert not path.exists() and path.with_name("a.json.unreadable").exists()


def test_a_file_that_cannot_be_opened_now_is_not_a_lost_journal(tmp_path, monkeypatch):
    """The process has no file left to open with, say. What is kept is all there: nothing starts without it."""
    path = tmp_path / "a.json"
    journal = Journal(path)
    journal.save("line#1", {"n": 1})
    journal.append(["x"])

    def none_left(self):
        raise OSError(errno.EMFILE, "too many open files")

    monkeypatch.setattr(type(path), "read_bytes", none_left)
    with pytest.raises(OSError):
        Journal(path).load()
    monkeypatch.undo()
    doc = Journal(path).load()
    assert (doc["state"], doc["lines"]) == ({"n": 1}, [["x"]])


def test_a_write_that_the_system_takes_in_parts_is_finished(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    whole = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: whole(fd, bytes(data)[:3]))
    journal = Journal(path)
    journal.save("line#1", {"n": 1})
    journal.append(["x", 1])
    monkeypatch.undo()
    doc = Journal(path).load()
    assert (doc["state"], doc["lines"]) == ({"n": 1}, [["x", 1]])


def test_a_write_that_takes_nothing_has_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "write", lambda fd, data: 0)
    with pytest.raises(OSError):
        Journal(tmp_path / "a.json").save("line#1", {})


def test_nothing_is_added_after_an_append_that_failed(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    journal = Journal(path)
    journal.save("line#1", {})
    journal.append(["x"])

    def no_sync(fd):
        raise OSError(errno.EIO, "the disk takes nothing")

    monkeypatch.setattr(os, "fsync", no_sync)
    with pytest.raises(OSError):
        journal.append(["y"])
    monkeypatch.undo()
    with pytest.raises(OSError):
        journal.append(["z"])                                        # (the line before it may be half written)
    journal.save("line#1", {"n": 1})
    journal.append(["w"])
    assert Journal(path).load()["lines"] == [["w"]]


def test_nothing_is_added_to_a_file_that_was_read(tmp_path):
    path = tmp_path / "a.json"
    journal = Journal(path)
    journal.save("line#1", {})
    journal.append(["x"])
    assert journal.load()["lines"] == [["x"]]
    with pytest.raises(OSError):
        journal.append(["y"])                                        # (its last line may be half a line)
    journal.save("line#1", {"n": 1})
    journal.append(["y"])
    assert Journal(path).load()["lines"] == [["y"]]


def test_a_save_that_failed_leaves_what_was_kept_and_nothing_is_added_to_it(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    journal = Journal(path)
    journal.save("line#1", {"n": 1})
    journal.append(["x"])

    def no_name(new, old):
        raise OSError(errno.EIO, "the disk takes nothing")

    monkeypatch.setattr(os, "replace", no_name)
    with pytest.raises(OSError):
        journal.save("line#1", {"n": 2})
    monkeypatch.undo()
    with pytest.raises(OSError):
        journal.append(["y"])
    doc = Journal(path).load()
    assert (doc["state"], doc["lines"]) == ({"n": 1}, [["x"]])


def test_a_file_that_would_not_close_is_written_to_no_more(tmp_path, monkeypatch):
    """A close that fails has closed all the same, and the number of that file may be another file's by now."""
    path, other = tmp_path / "a.json", tmp_path / "other"
    journal = Journal(path)
    journal.save("line#1", {"n": 1})
    close, failed = os.close, []

    def close_and_fail(fd):
        close(fd)
        if not failed:
            failed.append(fd)
            raise OSError(errno.EIO, "the disk takes nothing")

    monkeypatch.setattr(os, "close", close_and_fail)
    with pytest.raises(OSError):
        journal.save("line#1", {"n": 2})
    monkeypatch.undo()
    fd = os.open(other, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    try:
        if fd != failed[0]:
            os.dup2(fd, failed[0])                                   # the number that was let go is another file's
        with pytest.raises(OSError):
            journal.append(["x"])
    finally:
        os.close(fd)
        if fd != failed[0]:
            os.close(failed[0])
    assert other.read_bytes() == b"" and Journal(path).load()["state"] == {"n": 1}


@pytest.mark.skipif(os.name != "posix", reason="a directory is synced on POSIX systems")
def test_a_name_is_put_on_the_disk_after_it_is_given(tmp_path, monkeypatch):
    done, sync, replace = [], os.fsync, os.replace

    def synced(fd):
        done.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        sync(fd)

    def named(new, old):
        done.append("name")
        replace(new, old)

    monkeypatch.setattr(os, "fsync", synced)
    monkeypatch.setattr(os, "replace", named)
    Journal(tmp_path / "a.json").save("line#1", {})
    assert done == ["file", "name", "directory"]


@pytest.mark.skipif(os.name != "posix", reason="a directory is synced on POSIX systems")
def test_a_name_that_is_not_on_the_disk_is_a_write_that_failed(tmp_path, monkeypatch):
    """The new file's content is on the disk and its name is not: after the power went, the name could be the old
    file's again. Whoever was told of the save would have acted on what is then not found."""
    path = tmp_path / "a.json"
    journal = Journal(path)
    journal.save("line#1", {"n": 1})
    sync = os.fsync

    def no_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "the disk takes nothing")
        sync(fd)

    monkeypatch.setattr(os, "fsync", no_directory)
    with pytest.raises(OSError):
        journal.save("line#1", {"n": 2})
    with pytest.raises(OSError):
        journal.append(["x"])                                        # (to neither file)
    monkeypatch.undo()
    journal.save("line#1", {"n": 3})
    journal.append(["x"])
    doc = Journal(path).load()
    assert (doc["state"], doc["lines"]) == ({"n": 3}, [["x"]])
