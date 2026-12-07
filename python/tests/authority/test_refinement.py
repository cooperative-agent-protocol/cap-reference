# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""The kernel against the proved model (cap-spec's formal/smt/authority_inductive.py), at the size a test run has.

The whole check is tests/authority/check_refinement.py (thousands of runs, and every kernel broken in one place
over tens of runs): this runs its direct checks, a few of its runs, and - for each broken kernel that has a schedule
written for it - that the schedule fails on it. Skipped where cap-spec is not checked out beside cap-reference
(CAP_SPEC_DIR names it otherwise)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import check_refinement as check
except ImportError as e:                                   # no cap-spec, or no solver's bindings: not this test's
    pytest.skip(f"the proved model is not at hand: {e}", allow_module_level=True)


def test_the_direct_checks_hold_of_the_kernel_as_written():
    failed = [what for what, holds in check.review_schedules(check.protocol).values() if not holds]
    assert not failed


@pytest.mark.parametrize("seed", range(4))
def test_a_run_of_the_kernel_is_a_run_of_the_proved_model(seed):
    _, err, *_ = check.run((seed, 600, None))
    assert err is None


def test_every_broken_kernel_is_made_from_the_kernel_as_written():
    source = check.KERNEL.read_text()
    missing = [what for what, pairs, _ in check.MUTATIONS if check.mutate(source, pairs) is None]
    assert not missing                                     # the text each one replaces is there, once


@pytest.mark.parametrize("case", [m for m in check.MUTATIONS if m[2] is not None], ids=lambda m: m[0][:60])
def test_the_schedule_written_for_a_broken_kernel_fails_on_it(case):
    what, pairs, schedule = case
    broken = check.mutate(check.KERNEL.read_text(), pairs)
    assert broken is not None
    assert not check.keeps(check.load(broken), schedule), what
