<!--
SPDX-License-Identifier: Apache-2.0
Copyright 2026 CAP Authors
-->

# CAP Reference Implementation (`cap-reference`)

Reference SDK, Spatial Authority Kernel, General Durable Agent Harness, and transport adapters for the **Cooperative Agent Protocol (CAP)**, covering Core runtime framing (`Manifest`, `WorkOrder`, `Heartbeat`, `AgentDialogue`, `EntityDescriptor`, `AuthorityFrame`), the **RFC-0004 Custodial Spatial Authority Kernel**, and the domain-agnostic durable agent loop (`cap_harness`).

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

## General Durable Agent Harness (`python/cap_harness/`)

Domain-agnostic, zero-import-overhead durable LLM agent harness shared by Site and Machine agents. `cap_harness` imports nothing from `cap_sdk`, `cap.v0`, or domain packs—environment and domain actions enter strictly via `Tool` and `Plugin` hooks—and loads zero third-party packages at import time (`anthropic` is loaded lazily only when instantiating `AnthropicMessagesClient`).

| Module | Description |
|--------|-------------|
| `entries.py` / `log.py` | Append-only CRC32-checked JSONL session record (`SessionLog`) on a dedicated non-blocking writer thread with immediate fsync for durable entries, torn-tail crash `repair`, and `StoreLock` heartbeat fencing |
| `assemble.py` | Pure request assembly (`Fixed`, `assemble`, `messages_of`) reconstructing the current epoch's Messages API payload and rolling prompt-cache breakpoints directly from the JSONL record |
| `tool.py` / `schema.py` | `Tool` / `FunctionTool` protocol, API name sanitization (`sanitize_tool_name`, `to_tool_spec`), and lightweight JSON Schema input validation (`problems`) |
| `llm.py` | Streaming `MessagesClient` protocol, error taxonomy (`ApiError`, `classify`), lazy `AnthropicMessagesClient`, and `OwnLoopClient` isolating SDK stream accumulation on a dedicated background event loop |
| `pipeline.py` | Single-turn execution pipeline (`Turns`, `Plugin`, `SpillReader`): pre-execution durability for acting tools (`TOOL_CALL_STARTED`), parallel concurrency-safe reads, transient backoff, cut-tool-call rejection, and large-output spilling |
| `compaction.py` | Context-window epoch compaction (`Compactor`, `context_tokens`) combining cache-preserving model summaries with caller-supplied structured state checkpoints |
| `session.py` / `resume.py` / `memory.py` | Persistent store lifecycle (`open_store`, `OpenSession`), post-crash dangling-call closure and reconciliation notes (`inspect`, `close_dangling`, `resume_note`), and CRC-checked cross-session site notes (`SiteNotes`) |

### Quickstart & Reproducible Wheel Installation

```bash
# Build or install standalone wheels (no manual .pth required)
pip install ../cap-spec/gen/python
pip install "python/[authority,harness,dev]"

# Run the RFC-0004 Spatial Authority + Durable Agent Harness test suites
pytest python/tests/authority/ python/tests/test_cap_harness.py -q
```

## Interop Surfaces & Implementation Status

| Directory | Status | Scope |
|-----------|--------|-------|
| `python/` | **Production Reference** | Full gRPC runtime, security, RFC-0004 `cap_sdk.authority` (`kernel`, `node`, `sieve`, `witness`), and general durable agent harness (`cap_harness`) |
| `ts/` | **Interop Harness Only** | Wire-format cross-language serialization checks; full client runtime is not implemented |
| `cpp/` | **Frame-Builder Stub Only** | Seven core protobuf frame-builder helpers; gRPC client and authority kernel are not implemented |
| `templates/` & `examples/` | **Starter Templates** | Minimal Machine Agent and Site Agent usage examples |

## License

Apache License 2.0
