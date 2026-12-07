<!--
SPDX-License-Identifier: Apache-2.0
Copyright 2026 CAP Authors
-->

# Changelog — `cap-reference`

[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format,
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) per
[cap-spec ADR-008](../cap-spec/docs/adr/008-versioning.md).

## [Unreleased]

### Added
- `cap_sdk.authority` - the authority kernel of cap-spec RFC-0004: `kernel` (the arbiter and the gate as plain
  state machines, without I/O), `node` (the two as running processes: a clock, a journal, the policy of what is
  asked for and given back, the door between a gate and its drive), `cells`, `clock`, `journal`, `codec`
  (`CapFrame.authority`). Tests under `tests/authority/`: every step of the kernel replayed on the model proved in
  cap-spec (`check_refinement.py`), a simulated site with faults judged on the true stopping envelopes
  (`site_sim.py`), the nodes' own rules, the journal, the clock and the wire, and each of those rules taken out in
  turn (`test_rules_needed.py`).
- SPDX-License-Identifier headers across all sources.
- Repo-level governance: LICENSE, NOTICE, CODE_OF_CONDUCT.md,
  TRADEMARK_POLICY.md, `.github/` issue + PR templates, FUNDING.yml.
- Construction Domain Pack shim — file rename
  `machine_model_fake.py` → `machine_model_construction_fake.py` signals
  the construction-specific scope of the bundled fake LLM.

### Changed
- Python imports updated `from cap.v0 import ...` → `from cap.v0.core import ...`
  per cap-spec Phase 0.3 namespace reorganization.

### Pending
- C++ SDK v0.1 minimum viable: MachineAgentClient + validator + HAL ABC
  + CMake install + Conan recipe + ABI guard (Autonomous backlog A10).
- `cap-reference/examples/quickstart/` with platform-independent
  docker-compose and a 60-LoC wrapper around the bundled fake LLM.

## [0.1.0] — Unreleased
First public tag — planned alongside cap-spec v0.1.0.
