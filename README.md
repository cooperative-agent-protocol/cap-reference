<!--
SPDX-License-Identifier: Apache-2.0
Copyright 2026 CAP Authors
-->

# CAP Reference Implementation (`cap-reference`)

Reference SDK, Spatial Authority Kernel, and transport adapters for the **Cooperative Agent Protocol (CAP)**, covering Core runtime framing (`Manifest`, `WorkOrder`, `Heartbeat`, `AgentDialogue`, `EntityDescriptor`, `AuthorityFrame`) and the **RFC-0004 Custodial Spatial Authority Kernel**.

## Python SDK (`python/cap_sdk/`)

Complete Python reference implementation supporting both `MachineAgent` and `SiteAgent` runtimes.

| Module | Description |
|--------|-------------|
| `authority/kernel.py` | Pure I/O-free state machines for `Arbiter` and `Gate` (RFC-0004): single `bound` table, counted per-cell attestations, post-freeze timed witnesses, epoch fencing, and `join`/`part` co-working slots |
| `authority/node.py` | Stateful `ArbiterNode` and `GateNode` with four-timestamp RTT clock-offset estimation (`clock.py`), atomic single-file/incremental crash journals (`journal.py`), batch recovery (`BOUND_BATCH`), and protobuf wire codec (`codec.py`) |
| `authority/sieve.py` | **Shape-Pose Sieve** absence certificate (RFC-0004 Section 4.1): CRDT multi-scan free-ray union and $\mathcal{O}(\|G\|\log\|G\|)$ 2D/2.5D FFT correlation against eroded vehicle solid cores |
| `authority/witness.py` | **Refusal-Driven Active Witness Planner**: Adjoint-FFT culprit sensitivity heatmap and monotone submodular viewpoint selection producing structured `AuthorityRefusal` guidance |
| `client.py` / `server.py` | `MachineAgentClient` and `CapRuntimeServicer` over bidirectional gRPC streams with mTLS CN verification and RBAC enforcement |
| `frame.py` / `validator.py` | Typed frame builders and structural/state-transition validators across all CAP frame payloads |
| `security/` | ECDSA P-256 site CA / per-machine certificate generator (`cert_gen.py`) and Role x Message authorization matrix (`rbac.py`) |
| `transport/grpc_adapter.py` | Production gRPC transport adapter (TLS/mTLS) |
| `transport/mqtt_adapter.py` | Experimental MQTT transport adapter (QoS mapping, LWT, deduplication; not used for RFC-0004 authority arbitration) |

### Quickstart & Reproducible Wheel Installation

```bash
# Build or install standalone wheels (no manual .pth required)
pip install ../cap-spec/gen/python
pip install "python/[authority,dev]"

# Run the RFC-0004 Spatial Authority + Sieve + Active Witness test suite
pytest python/tests/authority/ -q
```

## Interop Surfaces & Implementation Status

| Directory | Status | Scope |
|-----------|--------|-------|
| `python/` | **Production Reference** | Full gRPC runtime, security, and RFC-0004 `cap_sdk.authority` (`kernel`, `node`, `sieve`, `witness`) |
| `ts/` | **Interop Harness Only** | Wire-format cross-language serialization checks; full client runtime is not implemented |
| `cpp/` | **Frame-Builder Stub Only** | Seven core protobuf frame-builder helpers; gRPC client and authority kernel are not implemented |
| `templates/` & `examples/` | **Starter Templates** | Minimal Machine Agent and Site Agent usage examples |

## License

Apache License 2.0
