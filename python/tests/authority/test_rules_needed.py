# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""Every rule of the two processes is needed by a test: each is taken out of a copy of the package, one at a time,
and the test that was written for it must then fail.

A rule is taken out by replacing its text. When the source changes, that text is no longer found, and the rule's
entry here fails until it is written again: the table is kept with the code. (The kernel's own rules are broken one
by one in `check_refinement.py`, against the model.)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PYTHON = Path(__file__).resolve().parents[2]

# (the rule that is taken out, the file, the test that needs it, [(its text, the text without it), ...])
RULES = [
    ("no wait for the machine to have come to rest", "node.py", "test_a_gate_that_starts_again_takes_no_word", [
        ("            if line != self._line or not self._settled <= at <= now:\n",
         "            if line != self._line or at > now:\n"),
    ]),
    ("the wait counted from when the gate is told, not from when the planner looked",
     "node.py", "test_a_gate_that_starts_again_takes_no_word", [
        ("            if line != self._line or not self._settled <= at <= now:\n",
         "            if now < self._settled:\n"),
    ]),
    ("what the planner saw on another clock taken", "node.py", "test_on_another_clock_a_gate_says_nothing", [
        ("            if line != self._line or not self._settled <= at <= now:\n",
         "            if not self._settled <= at <= now:\n"),
    ]),
    ("a gate's sight from another clock told", "node.py", "test_a_sight_is_told_with_the_reading", [
        ("line is None or seen_on != self._line:",
         "line is None:"),
    ]),
    ("the site's sight from another clock counted", "node.py", "test_a_sight_is_told_with_the_reading", [
        ("            if k is None or line != self._line:\n"
         "                return []\n"
         "            _, claims = self._do([\"witness\"",
         "            if k is None:\n"
         "                return []\n"
         "            _, claims = self._do([\"witness\""),
    ]),
    ("the number after the last for a gate that lost what it kept",
     "node.py", "test_every_epoch_is_taken_from_the_time_of_day", [
        ("self._do([\"restart\", now, self._epoch(self.arb.epoch)])",
         "self._do([\"restart\", now, None])"),
    ]),
    ("an empty registration not journaled", "node.py", "test_a_machine_that_stands_in_no_cell_is_kept_as_heard", [
        ("if res[0] or res[1] or len(self.arb.heard) != heard:",
         "if res[0] or res[1]:"),
    ]),
    ("no taking up of the journal after a failed write",
     "node.py", "test_what_the_arbiter_could_not_write_it_has_not_done", [
        ("        if self._torn:\n"
         "            self._start(self.arb.epoch)\n",
         "        pass\n"),
    ]),
    ("the epoch this process was in forgotten", "node.py", "test_an_arbiter_that_cannot_take_up_its_journal", [
        ("        if self._torn:\n"
         "            self._start(self.arb.epoch)\n",
         "        if self._torn:\n"
         "            self._start()\n"),
    ]),
    ("no write again before the gate speaks", "node.py", "test_a_gate_says_no_number_that_is_not_on_its_disk", [
        ("        if self._saved is None:\n"
         "            self._save()\n"
         "\n",
         "        pass\n"
         "\n"),
    ]),
    ("only the last start of a gate remembered", "node.py", "test_a_start_of_a_gate_that_was_answered", [
        ("self.renewed[m] = [*self.renewed.get(m, ())[1 - self.STARTS_KEPT:], nonce]",
         "self.renewed[m] = [nonce]"),
    ]),
    ("the starts that were answered not found again", "node.py", "test_a_start_of_a_gate_that_was_answered", [
        ("            self.renewed = {int(m): list(nonces) for m, nonces in state.get(\"renewed\", [])}\n",
         "            self.renewed = {}\n"),
    ]),
    ("a time before now asked of the door", "node.py", "test_the_door_is_asked_for_no_time_before_now", [
        ("t = self.clock.ms() + max(0, for_ms) + self.cfg.eps",
         "t = self.clock.ms() + for_ms + self.cfg.eps"),
    ]),
    ("the gate's waits kept across clocks", "node.py", "test_on_another_clock_every_wait_begins_again", [
        ("        self._last_ask = self._lost_sent = NEVER\n"
         "        self._save()\n",
         "        self._last_ask = getattr(self, '_last_ask', NEVER)\n"
         "        self._lost_sent = getattr(self, '_lost_sent', NEVER)\n"
         "        self._save()\n"),
    ]),
    ("the arbiter's waits kept across clocks", "node.py", "test_on_another_clock_every_wait_begins_again", [
        ("        self._line, self.heard, self._told = line, {}, {}\n",
         "        self._line = line\n"),
    ]),
    ("what the arbiter told kept when it takes up its journal",
     "node.py", "test_what_the_arbiter_heard_and_told_is_timed_anew", [
        ("        self._told: dict[int, int] = {}           # machine -> when it was last told what it is bound in\n",
         "        self._told = getattr(self, '_told', {})\n"),
    ]),
    ("what the arbiter heard kept when it takes up its journal",
     "node.py", "test_what_the_arbiter_heard_and_told_is_timed_anew", [
        ("        self.heard: dict[int, int] = {}           # machine -> when it last said anything\n",
         "        self.heard = getattr(self, 'heard', {})\n"),
    ]),
    ("the next number after a known epoch", "node.py", "test_two_arbiters_that_find_nothing", [
        ("self._do([\"restart\", now, self._epoch(msg.epoch)])",
         "self._do([\"restart\", now, msg.epoch + 1])"),
    ]),
    ("the recorder may call the node", "node.py", "test_a_recorder_is_no_caller_of_the_node", [
        ("        if self._telling:\n",
         "        if False:\n"),
    ]),
    ("what is shown is not what is kept", "node.py", "test_what_the_arbiter_could_not_write_it_has_not_done", [
        ("    def bound(self) -> dict[str, list[int]]:\n"
         "        with self.lock:\n"
         "            self._now()\n",
         "    def bound(self) -> dict[str, list[int]]:\n"
         "        with self.lock:\n"),
    ]),
    ("the planner's word kept across clocks", "node.py", "test_on_another_clock_a_gate_says_nothing", [
        ("        self._envelope: frozenset | None = None    # where the planner last said the machine's stopping envelope is\n",
         "        self._envelope = getattr(self, '_envelope', None)\n"),
    ]),
    ("a reading named with the next timeline", "node.py", "test_a_reading_is_on_the_timeline", [
        ("    line = clock.timeline()\n"
         "    while True:\n"
         "        now, after = clock.ms(), clock.timeline()\n"
         "        if after == line:\n"
         "            return now, line\n"
         "        line = after\n",
         "    return clock.ms(), clock.timeline()\n"),
    ]),
    ("a line that is no line skipped", "journal.py", "test_a_file_that_cannot_be_read_to_its_last_whole_line", [
        ("            doc, *lines = [json.loads(line) for line in raw.split(b\"\\n\")[:-1]]\n",
         "            got = []\n"
         "            for line in raw.split(b\"\\n\")[:-1]:\n"
         "                try:\n"
         "                    got.append(json.loads(line))\n"
         "                except ValueError:\n"
         "                    break\n"
         "            doc, *lines = got\n"),
    ]),
    ("a file of another program read", "journal.py", "test_a_file_that_cannot_be_read_to_its_last_whole_line", [
        ("        if not isinstance(doc, dict) or doc.get(\"version\") != VERSION or \"state\" not in doc:\n"
         "            return self._set_aside()\n",
         "        if not isinstance(doc, dict):\n"
         "            doc = {\"state\": {}}\n"),
    ]),
    ("a short write taken for a whole one", "journal.py", "test_a_write_that_the_system_takes_in_parts", [
        ("    while rest:\n"
         "        n = os.write(fd, rest)\n"
         "        if n <= 0:\n"
         "            raise OSError(errno.EIO, \"a write took nothing\")\n"
         "        rest = rest[n:]\n",
         "    os.write(fd, rest)\n"),
    ]),
    ("a write that takes nothing taken for done", "journal.py", "test_a_write_that_takes_nothing_has_failed", [
        ("        if n <= 0:\n"
         "            raise OSError(errno.EIO, \"a write took nothing\")\n",
         "        if n <= 0:\n"
         "            break\n"),
    ]),
    ("lines added after an append that failed", "journal.py", "test_nothing_is_added_after_an_append_that_failed", [
        ("        fd, self._log = self._log, None                          # ... unless this line gets there whole\n",
         "        fd = self._log\n"),
        ("        try:\n"
         "            _write(fd, data)\n"
         "        except BaseException:\n"
         "            os.close(fd)\n"
         "            raise\n"
         "        self._log = fd\n",
         "        _write(fd, data)\n"),
    ]),
    ("lines added to what was read", "journal.py", "test_nothing_is_added_to_a_file_that_was_read", [
        ("        self._close()\n"
         "        try:\n"
         "            raw = self.path.read_bytes()\n",
         "        try:\n"
         "            raw = self.path.read_bytes()\n"),
    ]),
    ("lines added to the old file after a save that failed",
     "journal.py", "test_a_save_that_failed_leaves_what_was_kept", [
        ("    def save(self, timeline: str, state: dict[str, Any]) -> None:\n"
         "        self._close()\n",
         "    def save(self, timeline: str, state: dict[str, Any]) -> None:\n"),
    ]),
    ("a name not on the disk taken for kept", "journal.py", "test_a_name_that_is_not_on_the_disk", [
        ("        if e.errno != errno.EINVAL:\n"
         "            raise\n",
         "        pass\n"),
    ]),
    ("the numbers of every measure begin alike", "clock.py", "test_the_answer_to_another_measures_question", [
        ("self._number = secrets.randbits(62)",
         "self._number = 0"),
    ]),
    ("no drift between a question and its answer", "clock.py", "test_an_answer_that_was_long_in_the_making", [
        ("bound = (way + 1) // 2 + 2 + self._drifted(now - sent)",
         "bound = (way + 1) // 2 + 2"),
    ]),
    ("no chance below the time of day",
     "clock.py", "test_an_arbiter_that_finds_nothing_takes_the_time_of_day_and_chance", [
        ("return (seconds << EPOCH_CHANCE) | secrets.randbits(EPOCH_CHANCE)",
         "return seconds << EPOCH_CHANCE"),
    ]),
    ("an epoch not past the known one's second", "clock.py", "test_an_epoch_past_a_known_one", [
        ("(above >> EPOCH_CHANCE) + 1)",
         "above >> EPOCH_CHANCE)"),
    ]),
    ("an epoch too large for the wire", "clock.py", "test_an_epoch_fits_the_wire", [
        ("min(int(time.time()), (1 << EPOCH_SECONDS) - 1)",
         "int(time.time())"),
    ]),
    ("the drift that the slower clock cannot see",
     "clock.py", "test_the_bound_grows_by_what_the_slower_clock_cannot_see", [
        ("self.drift = 2.0 * rate / (1.0 - rate)",
         "self.drift = 2.0 * rate"),
    ]),
    ("a time of this clock far from now converted", "clock.py", "test_a_time_far_from_now_is_not_converted", [
        ("if not self.usable(timeline, now) or abs(t - now) > self.keep:",
         "if not self.usable(timeline, now):"),
    ]),
    ("a time of the other clock far from now converted", "clock.py", "test_a_time_far_from_now_is_not_converted", [
        ("        return local if abs(local - now) <= self.keep else None\n",
         "        return local\n"),
    ]),
    ("a file that would not close written to again", "journal.py", "test_a_file_that_would_not_close", [
        ("        fd, self._log = self._log, None                          # (a close that fails has closed all the same)\n"
         "        if fd is not None:\n"
         "            os.close(fd)\n",
         "        if self._log is not None:\n"
         "            os.close(self._log)\n"
         "            self._log = None\n"),
    ]),
    ("a file that cannot be opened taken for lost", "journal.py", "test_a_file_that_cannot_be_opened_now", [
        ("        except FileNotFoundError:\n"
         "            return None\n"
         "        try:",
         "        except FileNotFoundError:\n"
         "            return None\n"
         "        except OSError:\n"
         "            return self._set_aside()\n"
         "        try:"),
    ]),
    ("a name put on the disk before it is given", "journal.py", "test_a_name_is_put_on_the_disk_after_it_is_given", [
        ("        os.replace(new, self.path)\n"
         "        _sync_dir(self.path.parent)\n",
         "        _sync_dir(self.path.parent)\n"
         "        os.replace(new, self.path)\n"),
    ]),
    ("a suspension that leaves the timeline its name", "clock.py", "test_every_suspension_gives_the_timeline_another_name", [
        ("        part = (self._asleep + 500) // 1000\n",
         "        part = (self._asleep + 5000) // 10000\n"),
    ]),
    ("a command let through that takes longer than the brake time to come to rest from",
     "node.py", "test_no_command_is_let_through_that_takes_longer_than_the_brake_time", [
        ("        if self.born is not None or self.clock.timeline() != line or for_ms > self.cfg.brake:\n",
         "        if self.born is not None or self.clock.timeline() != line:\n"),
    ]),
    ("a reading that the clock has not come to taken", "node.py", "test_a_gate_that_starts_again_takes_no_word", [
        ("            if line != self._line or not self._settled <= at <= now:\n",
         "            if line != self._line or at < self._settled:\n"),
    ]),
    ("a sight told with the time it is told at", "node.py", "test_a_sight_is_told_with_the_reading", [
        ("            at = self.link.to_timeline(line, int(since), now)\n",
         "            at = self.link.to_timeline(line, now, now)\n"),
    ]),
]


@pytest.mark.parametrize(("file", "test", "edits"), [pytest.param(*rule[1:], id=rule[0]) for rule in RULES])
def test_a_rule_that_is_taken_out_is_missed(tmp_path, file, test, edits):
    shutil.copytree(PYTHON / "cap_sdk", tmp_path / "cap_sdk", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(PYTHON / "tests" / "authority", tmp_path / "tests" / "authority",
                    ignore=shutil.ignore_patterns("__pycache__"))
    source = tmp_path / "cap_sdk" / "authority" / file
    text = source.read_text(encoding="utf-8")
    for old, new in edits:
        assert text.count(old) == 1, "the rule's text is not in the source as this table has it"
        text = text.replace(old, new)
    source.write_text(text, encoding="utf-8")
    path = os.pathsep.join([str(tmp_path), *(os.path.abspath(p) for p in sys.path if p)])
    run = subprocess.run([sys.executable, "-m", "pytest", "tests/authority", "-q", "-x", "-p", "no:cacheprovider",
                          "-k", test], cwd=tmp_path, env={**os.environ, "PYTHONPATH": path}, capture_output=True,
                         text=True, timeout=120)
    assert run.returncode == 1, run.stdout[-2000:] + run.stderr[-2000:]      # (1: a test failed)
