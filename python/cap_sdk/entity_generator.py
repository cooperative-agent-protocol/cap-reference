# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""Entity Descriptor Generator — converts machine info into EntityDescriptor using LLM.

Implements the Entity Descriptor methodology from Ochiai et al. (2304.04498):
  Step 1: Define mainObj with subObjList
  Step 2: Add skills and knowledge to subObjList
  Step 3: Set specific states for subObjList
  Step 4: Validate initial state meets conditions

The generator provides:
  - System prompt for Entity Descriptor creation (adapted for construction machinery)
  - Parser to convert LLM JSON output into EntityDescriptor proto
  - Fallback template-based generation for FakeMachineModel
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from google.protobuf.timestamp_pb2 import Timestamp

from cap.v0.core import entity_pb2

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Entity Descriptor Generation System Prompt (adapted from paper's Prompt 1, Steps 1-4)
# --------------------------------------------------------------------------- #

ENTITY_SYSTEM_PROMPT = """\
You are an AI that generates Entity Descriptors for construction machinery.
An Entity Descriptor is an object representation carrying both human-readable linguistic
descriptions and machine-readable typed properties (Ochiai et al., 2304.04498).

Generate the Entity Descriptor using the following steps:

Step 1: Define mainObj and enumerate subObjList
  - mainObj: Machine identification (ID, type, name)
  - subObjList: Machine components (appearance, performance, sensors, actuators, safety devices, etc.)

Step 2: Add skills and knowledge
  - skills: Skills this machine can execute (derived from capabilities)
  - knowledge: Domain knowledge held by this machine (operating procedures, safety rules, etc.)

Step 3: Assign concrete states to each subObj
  - Attach units and data types to numeric properties
  - Describe the initial state

Step 4: Validate that the initial state is consistent
  - Confirm there are no contradictions among properties

Based on the input machine information, output the Entity Descriptor in the JSON format below.
Output JSON only, with no additional explanation.

{
  "entity_id": "machine_id",
  "entity_type": "machine",
  "canonical_name": "human-readable display name",
  "properties": [
    {"key": "property_name", "value": "value", "unit": "unit", "dtype": "float|int|string|enum|bool"}
  ],
  "sub_objects": [
    {
      "sub_obj_id": "component_id",
      "sub_obj_type": "component_type",
      "description": "natural-language description",
      "properties": [
        {"key": "name", "value": "value", "unit": "unit", "dtype": "dtype"}
      ]
    }
  ],
  "state_description": "natural-language description of the current state",
  "manager": {
    "available_skills": ["skill_1", "skill_2"],
    "interaction_rules": ["rule_1 (natural language)", "rule_2"],
    "relations": []
  }
}
"""

ENTITY_USER_PROMPT_TEMPLATE = """\
Generate an Entity Descriptor for the following construction machine.

Machine ID: {machine_id}
Machine Type: {machine_type}
HAL Profile: {hal_profile}
Software Version: {software_version}
Skills:
{capabilities_text}
Metadata:
{metadata_text}
"""


def build_entity_user_prompt(machine_info: dict[str, Any]) -> str:
    """Build the user prompt for Entity Descriptor generation from machine info."""
    caps_lines = []
    for cap in machine_info.get("capabilities", []):
        limits_str = ", ".join(
            f"{lim['key']}={lim['value']}" for lim in cap.get("limits", [])
        )
        caps_lines.append(f"  - {cap['skill']} ({limits_str})" if limits_str else f"  - {cap['skill']}")

    meta_lines = []
    for kv in machine_info.get("metadata", []):
        meta_lines.append(f"  - {kv['key']}: {kv['value']}")

    return ENTITY_USER_PROMPT_TEMPLATE.format(
        machine_id=machine_info.get("machine_id", "unknown"),
        machine_type=machine_info.get("machine_type", "unknown"),
        hal_profile=machine_info.get("hal_profile", "unknown"),
        software_version=machine_info.get("software_version", "0.0.0"),
        capabilities_text="\n".join(caps_lines) or "  (none)",
        metadata_text="\n".join(meta_lines) or "  (none)",
    )


# --------------------------------------------------------------------------- #
# Phase 2: Dynamic Manager Update Prompt (Paper Steps 5-8)
# --------------------------------------------------------------------------- #

MANAGER_UPDATE_SYSTEM_PROMPT = """\
You are an AI that dynamically updates the manager object of a construction machine's
Entity Descriptor (Ochiai et al., 2304.04498 Steps 5-8).

Based on the machine's current state and task context, update the following:
- interaction_rules: behavioral rules appropriate for the current situation
- state_transition_rules: state transition conditions (e.g., "fuel < 20% -> request refueling")
- current_knowledge: domain knowledge derived from current observations

Output JSON only:
{
  "interaction_rules": ["rule_1", "rule_2"],
  "state_transition_rules": ["transition_rule_1", "transition_rule_2"],
  "current_knowledge": ["knowledge_1", "knowledge_2"]
}
"""

VALIDATE_STATE_SYSTEM_PROMPT = """\
You are an AI that validates the Entity Descriptor state of a construction machine (Ochiai et al., 2304.04498 Step 5).

Compare the Entity Descriptor properties against the machine's actual state and detect contradictions or anomalies.

Output JSON only:
{
  "valid": true/false,
  "anomalies": ["anomaly_1", "anomaly_2"],
  "suggestions": ["suggestion_1", "suggestion_2"]
}
"""

# --------------------------------------------------------------------------- #
# Phase 3: Entity Descriptor Interaction Prompt (Paper Steps 9-10)
# --------------------------------------------------------------------------- #

INTERACTION_SYSTEM_PROMPT = """\
You are an AI that simulates interactions between construction machine Entity Descriptors
(Ochiai et al., 2304.04498 Steps 9-10).

Inspect the properties, skills, and states of the two Entity Descriptors (machine and target),
predict the interaction outcome, and generate the execution steps (stepObjList).

Output JSON only:
{
  "interaction_type": "excavate/load/haul/dump/etc.",
  "predicted_outcome": "natural-language description of the predicted outcome",
  "expected_state_changes": [
    {"entity_id": "target Entity Descriptor ID", "property": "changed property", "from": "current value", "to": "predicted value"}
  ],
  "step_list": ["step_1", "step_2", "step_3"],
  "confidence": 0.0-1.0
}
"""


def build_manager_update_prompt(machine_state: dict, task_context: dict) -> str:
    """Build prompt for dynamic manager update."""
    return (
        f"Machine state: {json.dumps(machine_state, ensure_ascii=False)}\n"
        f"Task context: {json.dumps(task_context, ensure_ascii=False)}\n\n"
        "Generate managerObj updates appropriate for the current situation."
    )


def build_validate_state_prompt(entity_descriptor: dict, machine_state: dict) -> str:
    """Build prompt for state validation."""
    return (
        f"Entity Descriptor: {json.dumps(entity_descriptor, ensure_ascii=False)}\n"
        f"Actual machine state: {json.dumps(machine_state, ensure_ascii=False)}\n\n"
        "Verify whether there are any contradictions or anomalies between the Entity Descriptor state and the actual state."
    )


def build_interaction_prompt(self_entity: dict, target_entity: dict, task_context: dict) -> str:
    """Build prompt for Entity Descriptor interaction simulation."""
    return (
        f"Machine Entity Descriptor: {json.dumps(self_entity, ensure_ascii=False)}\n"
        f"Target Entity Descriptor: {json.dumps(target_entity, ensure_ascii=False)}\n"
        f"Task context: {json.dumps(task_context, ensure_ascii=False)}\n\n"
        "Predict the interaction this machine will execute on the target and generate the execution steps."
    )


# --------------------------------------------------------------------------- #
# Dict → Proto converter
# --------------------------------------------------------------------------- #

def _now_ts() -> Timestamp:
    ts = Timestamp()
    ts.FromDatetime(datetime.now(timezone.utc))
    return ts


def dict_to_entity_descriptor(data: dict[str, Any], owner_agent_id: str = "") -> entity_pb2.EntityDescriptor:
    """Convert a dict (from LLM JSON output) into an EntityDescriptor proto message."""
    properties = [
        entity_pb2.EntityProperty(
            key=p.get("key", ""),
            value=str(p.get("value", "")),
            unit=p.get("unit", ""),
            dtype=p.get("dtype", "string"),
        )
        for p in data.get("properties", [])
    ]

    sub_objects = [
        entity_pb2.EntitySubObject(
            sub_obj_id=so.get("sub_obj_id", ""),
            sub_obj_type=so.get("sub_obj_type", ""),
            description=so.get("description", ""),
            properties=[
                entity_pb2.EntityProperty(
                    key=sp.get("key", ""),
                    value=str(sp.get("value", "")),
                    unit=sp.get("unit", ""),
                    dtype=sp.get("dtype", "string"),
                )
                for sp in so.get("properties", [])
            ],
        )
        for so in data.get("sub_objects", [])
    ]

    manager_data = data.get("manager", {})
    manager = entity_pb2.EntityManager(
        available_skills=manager_data.get("available_skills", []),
        interaction_rules=manager_data.get("interaction_rules", []),
        relations=[
            entity_pb2.EntityRelation(
                relation_type=r.get("relation_type", ""),
                target_entity_id=r.get("target_entity_id", ""),
                description=r.get("description", ""),
            )
            for r in manager_data.get("relations", [])
        ],
    )

    return entity_pb2.EntityDescriptor(
        entity_id=data.get("entity_id", ""),
        entity_type=data.get("entity_type", "machine"),
        canonical_name=data.get("canonical_name", ""),
        properties=properties,
        sub_objects=sub_objects,
        state_description=data.get("state_description", ""),
        manager=manager,
        updated_at=_now_ts(),
        owner_agent_id=owner_agent_id or data.get("entity_id", ""),
    )


def parse_entity_json(text: str) -> dict[str, Any]:
    """Parse LLM response text into Entity Descriptor dict, handling markdown code blocks."""
    import re
    json_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if json_match:
        text = json_match.group(1)
    text = text.strip()
    return json.loads(text)


# --------------------------------------------------------------------------- #
# Template-based Entity Descriptor generation (for FakeMachineModel)
# --------------------------------------------------------------------------- #

# Machine type name mapping
_MACHINE_TYPE_NAMES: dict[str, tuple[str, str]] = {
    "MACHINE_TYPE_EXCAVATOR": ("Excavator", "excavator"),
    "MACHINE_TYPE_DUMP_TRUCK": ("Dump Truck", "dump_truck"),
    "MACHINE_TYPE_DOZER": ("Dozer", "dozer"),
    "MACHINE_TYPE_GRADER": ("Grader", "grader"),
    "MACHINE_TYPE_LOADER": ("Loader", "loader"),
    "MACHINE_TYPE_ROLLER": ("Roller", "roller"),
    "MACHINE_TYPE_CRANE": ("Crane", "crane"),
}

# Excavator-specific sub-objects template
_EXCAVATOR_SUB_OBJECTS = [
    {
        "sub_obj_id": "boom_arm_bucket",
        "sub_obj_type": "work_equipment",
        "description": "Boom, arm, and bucket work attachment; primary mechanism for excavation and loading.",
        "properties": [
            {"key": "boom_length_m", "value": "5.7", "unit": "m", "dtype": "float"},
            {"key": "arm_length_m", "value": "2.9", "unit": "m", "dtype": "float"},
            {"key": "bucket_type", "value": "standard", "unit": "", "dtype": "enum"},
        ],
    },
    {
        "sub_obj_id": "undercarriage",
        "sub_obj_type": "mobility",
        "description": "Crawler undercarriage providing rough-terrain travel and slewing support.",
        "properties": [
            {"key": "track_type", "value": "crawler", "unit": "", "dtype": "enum"},
            {"key": "max_travel_speed_kmh", "value": "5.5", "unit": "km/h", "dtype": "float"},
        ],
    },
    {
        "sub_obj_id": "cab",
        "sub_obj_type": "operator_interface",
        "description": "Operator cab providing manual, teleoperation, and autonomy mode switching controls.",
        "properties": [
            {"key": "has_ac", "value": "true", "unit": "", "dtype": "bool"},
            {"key": "rops_certified", "value": "true", "unit": "", "dtype": "bool"},
        ],
    },
]

_DUMP_SUB_OBJECTS = [
    {
        "sub_obj_id": "vessel",
        "sub_obj_type": "cargo",
        "description": "Dump vessel (bed) for carrying and discharging excavated material.",
        "properties": [
            {"key": "capacity_m3", "value": "6.0", "unit": "m³", "dtype": "float"},
            {"key": "dump_angle_deg", "value": "70", "unit": "°", "dtype": "float"},
        ],
    },
    {
        "sub_obj_id": "drivetrain",
        "sub_obj_type": "mobility",
        "description": "Drivetrain responsible for travel along haul roads.",
        "properties": [
            {"key": "drive_type", "value": "6x4", "unit": "", "dtype": "enum"},
            {"key": "max_speed_kmh", "value": "30", "unit": "km/h", "dtype": "float"},
        ],
    },
]


def generate_fake_entity(machine_info: dict[str, Any]) -> dict[str, Any]:
    """Generate Entity Descriptor using templates (no LLM). For FakeMachineModel."""
    machine_id = machine_info.get("machine_id", "unknown")
    machine_type = machine_info.get("machine_type", "MACHINE_TYPE_UNSPECIFIED")
    hal_profile = machine_info.get("hal_profile", "unknown")

    display_name, _ = _MACHINE_TYPE_NAMES.get(machine_type, ("Unknown Machine", "unknown"))
    # Append a number suffix if present in machine_id
    suffix = machine_id.split("-")[-1] if "-" in machine_id else ""
    canonical_name = f"{display_name} #{suffix}" if suffix and suffix.isdigit() else display_name

    skills = [cap["skill"] for cap in machine_info.get("capabilities", [])]

    # Build properties from capabilities limits
    properties = []
    for cap in machine_info.get("capabilities", []):
        for lim in cap.get("limits", []):
            properties.append({
                "key": lim["key"],
                "value": lim["value"],
                "unit": lim.get("unit", ""),
                "dtype": "float",
            })

    for meta in machine_info.get("metadata", []):
        properties.append({
            "key": meta["key"],
            "value": meta["value"],
            "unit": "",
            "dtype": "string",
        })

    # Add standard properties
    properties.extend([
        {"key": "hal_profile", "value": hal_profile, "unit": "", "dtype": "string"},
        {"key": "machine_type", "value": machine_type, "unit": "", "dtype": "enum"},
    ])

    # Select sub-objects based on type
    if "EXCAVATOR" in machine_type:
        sub_objects = _EXCAVATOR_SUB_OBJECTS
        interaction_rules = [
            "Excavate only within the designated zone",
            "Switch to teleoperation when underground obstacles are detected",
            "Confirm the dump truck has stopped before swinging to load",
        ]
    elif "DUMP" in machine_type:
        sub_objects = _DUMP_SUB_OBJECTS
        interaction_rules = [
            "Wait at the loading point until the excavator completes loading",
            "Decelerate or stop when obstacles are detected on the haul road",
            "Dump material only within the designated dump zone",
        ]
    else:
        sub_objects = []
        interaction_rules = []

    return {
        "entity_id": machine_id,
        "entity_type": "machine",
        "canonical_name": canonical_name,
        "properties": properties,
        "sub_objects": sub_objects,
        "state_description": f"{canonical_name}: initial state, idle",
        "manager": {
            "available_skills": skills,
            "interaction_rules": interaction_rules,
            "relations": [],
        },
    }
