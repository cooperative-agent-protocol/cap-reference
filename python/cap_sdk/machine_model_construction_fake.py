# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""FakeMachineModel — rule-based implementation for testing.

No external dependencies. Uses simple heuristics and English templates
to generate situation assessments, adjustment proposals, and state descriptions.
"""

from __future__ import annotations

from typing import Any

from .machine_model import MachineModelInterface, SituationAssessment, AdjustmentProposal
from .entity_generator import generate_fake_entity


class FakeMachineModel(MachineModelInterface):
    """Rule-based model for testing and development."""

    def __init__(self, model_id: str = "fake-rule-based") -> None:
        self.model_id = model_id

    async def assess_situation(
        self,
        machine_state: dict[str, Any],
        task_context: dict[str, Any],
    ) -> SituationAssessment:
        facts: dict[str, str] = {}
        warnings: list[str] = []

        # Check fuel
        fuel = machine_state.get("fuel_percent", 100.0)
        facts["fuel_percent"] = f"{fuel:.1f}"
        if fuel < 20:
            warnings.append(f"Low fuel remaining ({fuel:.0f}%)")

        # Check task progress
        progress = task_context.get("completion_ratio", 0.0)
        facts["completion_ratio"] = f"{progress:.2f}"

        # Check mode
        mode = machine_state.get("mode", "unknown")
        facts["mode"] = mode

        if warnings:
            summary = "Warnings detected: " + "; ".join(warnings)
            action = "Report to Site Agent and await instructions"
            confidence = 0.8
        elif progress > 0.8:
            summary = f"Task progressing smoothly ({progress*100:.0f}% complete), nearing completion"
            action = "Continue current plan"
            confidence = 0.9
        else:
            summary = f"Operating normally ({progress*100:.0f}% complete)"
            action = "Continue current plan"
            confidence = 0.95

        return SituationAssessment(
            summary=summary,
            recommended_action=action,
            confidence=confidence,
            observed_facts=facts,
        )

    async def propose_adjustment(
        self,
        machine_state: dict[str, Any],
        task_context: dict[str, Any],
        issue: str,
    ) -> AdjustmentProposal:
        if "hard" in issue.lower():
            return AdjustmentProposal(
                proposal_summary="Propose reducing excavation depth by 0.3 m to improve efficiency in hard soil.",
                proposed_parameters={"depth_reduction_m": "0.3"},
                expected_outcome="Shorter cycle time and reduced bucket load",
                confidence=0.7,
            )

        if "obstacle" in issue.lower():
            return AdjustmentProposal(
                proposal_summary="Propose adjusting the working envelope to avoid the obstacle.",
                proposed_parameters={"avoid_obstacle": "true"},
                expected_outcome="Safe continuation of work",
                confidence=0.6,
            )

        return AdjustmentProposal(
            proposal_summary=f"Propose reviewing operating parameters for issue '{issue}'.",
            proposed_parameters={},
            expected_outcome="Improved operating condition",
            confidence=0.5,
        )

    async def generate_entity_descriptor(
        self,
        machine_info: dict[str, Any],
    ) -> dict[str, Any]:
        return generate_fake_entity(machine_info)

    async def update_manager(
        self,
        machine_state: dict[str, Any],
        task_context: dict[str, Any],
    ) -> dict[str, Any]:
        rules = []
        knowledge = []

        fuel = machine_state.get("fuel_percent", 100.0)
        if fuel < 30:
            rules.append(f"Fuel remaining {fuel:.0f}% — avoid prolonged tasks and prioritize refueling")
            knowledge.append("Low fuel condition detected")

        task = task_context.get("skill", "")
        if task == "construction.excavate_batch":
            rules.append("During excavation: limit swing speed when the bucket is full")
            rules.append("Report cycle completion once excavation depth reaches target")
            knowledge.append("Applying standard excavation task procedure")
        elif task == "construction.haul_route":
            rules.append("During haul: limit maximum speed to 20 km/h while loaded")
            rules.append("Transition to dump procedure upon arrival at dump zone")
            knowledge.append("Applying standard haul task procedure")

        return {
            "interaction_rules": rules,
            "state_transition_rules": rules,
            "current_knowledge": knowledge,
        }

    async def validate_state(
        self,
        entity_descriptor: dict[str, Any],
        machine_state: dict[str, Any],
    ) -> dict[str, Any]:
        anomalies = []
        suggestions = []

        fuel = machine_state.get("fuel_percent", 100.0)
        if fuel < 10:
            anomalies.append(f"Critical fuel level ({fuel:.0f}%)")
            suggestions.append("Enter safe_stop immediately and request refueling")

        mode = machine_state.get("mode", "")
        if mode == "safe_stop":
            anomalies.append("Machine is in safe_stop mode")
            suggestions.append("Inspect root cause and report to Site Agent")

        return {
            "valid": len(anomalies) == 0,
            "anomalies": anomalies,
            "suggestions": suggestions,
        }

    async def simulate_interaction(
        self,
        self_entity: dict[str, Any],
        target_entity: dict[str, Any],
        task_context: dict[str, Any],
    ) -> dict[str, Any]:
        self_name = self_entity.get("canonical_name", "machine")
        target_name = target_entity.get("canonical_name", "target")
        skill = task_context.get("skill", "operation")
        volume = task_context.get("target_volume_m3", 0)

        steps = [
            f"{self_name} approaches {target_name}",
            f"Start {skill}",
            "Execute according to operating parameters",
            "Send ProgressEvent upon completion",
        ]

        return {
            "interaction_type": skill,
            "predicted_outcome": f"{self_name} executes {skill} on {target_name}. Target: {volume}m³",
            "expected_state_changes": [
                {"entity_id": target_entity.get("entity_id", ""), "property": "volume_m3", "from": "current", "to": f"-{volume}"},
            ],
            "step_list": steps,
            "confidence": 0.8,
        }

    async def think(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Rule-based think: dynamically selects tools from the available set.

        Uses the `tools` argument to resolve machine-type-specific tool names.
        Excavator has: move_to_dig_point, dig, swing_to_load, load_truck, wait_for_truck
        Dump truck has: drive_to, wait_for_load, haul_to_dump, dump_payload, return_to_load
        """
        available = {t["name"] for t in (tools or [])}
        resolver = _ToolResolver(available)

        last_user = _extract_last_user_message(messages)
        instruction = _extract_instruction(messages)

        tool_calls: list[dict[str, Any]] = []
        text = ""

        # No instruction → idle
        if not instruction:
            return {"text": "Awaiting instructions. Monitoring current state.", "tool_calls": []}

        # New instruction received → first read state
        if "new_instruction" in last_user or "WorkOrder" in last_user:
            tool_calls.append({"tool_name": "read_state", "arguments": {}})
            return {"text": "New instruction received. Checking own machine state first.", "tool_calls": tool_calls}

        has_state = "position" in last_user.lower() or "State:" in last_user
        has_tool_result = "Tool result" in last_user
        instruction_lower = instruction.lower()

        # Classify instruction
        is_move = any(kw in instruction_lower for kw in ["move", "forward", "go straight", "advance"])
        is_excavate = any(kw in instruction_lower for kw in ["excavat", "dig", "load"])
        is_haul = any(kw in instruction_lower for kw in ["haul", "transport", "dump"])

        # After state read, decide action using available tools
        if has_state and has_tool_result:
            if is_move:
                if "read_environment" not in last_user:
                    tool_calls.append({"tool_name": "read_environment", "arguments": {}})
                    text = "Move instruction received. Checking surrounding environment."
                else:
                    # Prefer semantic tools (return_to_load) over drive_to
                    move_tool = resolver.find_return_tool() or resolver.find_move_tool()
                    if move_tool:
                        tool_calls.append({
                            "tool_name": move_tool,
                            "arguments": resolver.move_args(move_tool),
                        })
                        tool_calls.append({
                            "tool_name": "report_to_site",
                            "arguments": {"report_type": "milestone", "summary": "Move started"},
                        })
                        text = "Environment check complete. Starting movement."
            elif is_excavate:
                dig_tool = resolver.find_dig_tool()
                if dig_tool:
                    tool_calls.append({"tool_name": dig_tool, "arguments": {}})
                    tool_calls.append({
                        "tool_name": "report_to_site",
                        "arguments": {"report_type": "milestone", "summary": "Excavation started"},
                    })
                    text = "Starting excavation."
            elif is_haul:
                haul_tool = resolver.find_haul_tool()
                if haul_tool:
                    tool_calls.append({"tool_name": haul_tool, "arguments": {}})
                    tool_calls.append({
                        "tool_name": "report_to_site",
                        "arguments": {"report_type": "milestone", "summary": "Haul started"},
                    })
                    text = "Starting haul."
            else:
                text = f"Interpreting instruction: {instruction}"

        # Completion signals
        if "arrived" in last_user.lower() or "completed" in last_user.lower() or "SUCCEEDED" in last_user:
            tool_calls.append({
                "tool_name": "report_to_site",
                "arguments": {"report_type": "completion", "summary": "Task completed"},
            })
            return {"text": "Reporting task completion.", "tool_calls": tool_calls, "done": True}

        if not tool_calls and not text:
            text = "Monitoring state. Waiting for in-flight action to complete."

        return {"text": text, "tool_calls": tool_calls}

    async def summarize(self, text: str) -> str:
        """Rule-based summarization: keep key lines, discard details."""
        lines = text.strip().split("\n")
        if len(lines) <= 15:
            return text

        # Keep lines with key information
        key_lines = []
        for line in lines:
            line_lower = line.lower()
            is_important = any(kw in line_lower for kw in [
                "instruction", "milestone", "error",
                "completed", "failed", "approval",
                "obstacle", "warning", "decision",
            ])
            if is_important:
                key_lines.append(line)

        if not key_lines:
            key_lines = lines[:3] + lines[-3:]

        return (
            f"[Summary of {len(lines)} lines, {len(key_lines)} key events retained]\n"
            + "\n".join(key_lines)
        )

    async def generate_state_description(  # noqa: C901 — kept flat for readability
        self,
        machine_state: dict[str, Any],
    ) -> str:
        machine_id = machine_state.get("machine_id", "unknown")
        mode = machine_state.get("mode", "unknown")
        fuel = machine_state.get("fuel_percent", 0.0)
        task = machine_state.get("active_task", "none")

        pos_x = machine_state.get("position_x", 0.0)
        pos_y = machine_state.get("position_y", 0.0)

        return (
            f"{machine_id}: mode={mode}, fuel={fuel:.0f}%, "
            f"position=({pos_x:.1f}, {pos_y:.1f}), task={task}"
        )


# ---------------------------------------------------------------------------
# Helpers for think() — tool resolution and message parsing
# ---------------------------------------------------------------------------


def _extract_last_user_message(messages: list[dict[str, str]]) -> str:
    """Extract the last user message content."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def _extract_instruction(messages: list[dict[str, str]]) -> str:
    """Extract active instruction from system prompt pinned state."""
    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            for line in content.split("\n"):
                if "active_instruction" in line:
                    return line.split(":", 1)[-1].strip()
            break
    return ""


class _ToolResolver:
    """Resolves abstract actions to actual available tool names.

    Machine types have different tools:
      Excavator: move_to_dig_point, dig, swing_to_load, load_truck, wait_for_truck
      Dump truck: drive_to, wait_for_load, haul_to_dump, dump_payload, return_to_load
      Common: read_state, read_environment, report_to_site, request_approval
    """

    # Keywords to match tool names by category
    _MOVE_KEYWORDS = ("move_to", "drive_to", "dig_point")
    _DIG_KEYWORDS = ("dig", "excavate", "start_dig")
    _HAUL_KEYWORDS = ("haul", "dump_payload")
    _LOAD_KEYWORDS = ("load_truck", "wait_for_load")
    _RETURN_KEYWORDS = ("return",)

    def __init__(self, available: set[str]) -> None:
        self._available = available

    def _find(self, keywords: tuple[str, ...]) -> str | None:
        """Find first available tool matching any keyword."""
        for tool_name in self._available:
            if any(kw in tool_name for kw in keywords):
                return tool_name
        return None

    def find_move_tool(self) -> str | None:
        return self._find(self._MOVE_KEYWORDS)

    def find_dig_tool(self) -> str | None:
        return self._find(self._DIG_KEYWORDS)

    def find_haul_tool(self) -> str | None:
        return self._find(self._HAUL_KEYWORDS)

    def find_load_tool(self) -> str | None:
        return self._find(self._LOAD_KEYWORDS)

    def find_return_tool(self) -> str | None:
        return self._find(self._RETURN_KEYWORDS)

    def move_args(self, tool_name: str) -> dict[str, Any]:
        """Generate default arguments for a move tool."""
        if "dig_point" in tool_name:
            return {"target_row": 4, "target_col": 5}
        # drive_to requires explicit coordinates from the instruction.
        # Do not provide defaults — the tool will return an error
        # guiding the agent to use semantic tools instead.
        return {}
