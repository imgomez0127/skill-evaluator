#!/usr/bin/env python3
"""Library module for parsing antigravity outputs"""
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import enum
import json
from pathlib import Path
from typing import Any, TextIO


class ActionType(enum.Enum):
    """The category of agent action."""
    UNKNOWN = 0
    TOOL_CALL = 1
    THOUGHT = 2
    RESPONSE = 3


@dataclasses.dataclass
class AgentAction:
    """Data type to represent an Agent Action"""
    action_type: ActionType
    payload: str | Mapping[str, Any]


_AGENT_ACTION_FROM_SERIALIZED = {
    "tool_calls": ActionType.TOOL_CALL,
    "thought": ActionType.THOUGHT,
    "content": ActionType.RESPONSE,
}

_SERIALIZED_AGENT_ACTION = {
    value: key for key, value in _AGENT_ACTION_FROM_SERIALIZED.items()
}


def parse_action(action: Mapping[Any]) -> AgentAction:
    """Parse agent action for saved json.

    Args:
        action: JSON representation of the agent action.
    Returns:
        Returns `AgentAction` representation of the JSON serialized agent
        action.
    Raise
        ValueError: If the serialized `action` does not have an agent_action
            or a payload
    """
    if _AGENT_ACTION_FROM_SERIALIZED.get(action.get("agent_action")) is None:
        raise ValueError(f"Improperly encoded event: {action}")
    if action.get("payload") is None:
        raise ValueError(f"Improperly encoded action type: {action}")

    return AgentAction(
        _AGENT_ACTION_FROM_SERIALIZED.get(action.get("agent_action")),
        action.get("payload")
    )


def serialize_action(action: AgentAction) -> Mapping[Any]:
    """Serialize agent action into a JSON representation."""
    return {
        "agent_action": _SERIALIZED_AGENT_ACTION.get(action.action_type),
        "payload": action.payload
    }


def read_saved_transcript(
        saved_transcript: Sequence[Mapping[Any]],
        file_reader: Callable[..., TextIO]
) -> Sequence[AgentAction]:
    """Parses the actions from the serialized agent actions."""
    with file_reader(saved_transcript, "r") as f:
        serialized_actions = f.readlines()
    return [parse_action(action) for action in serialized_actions]


def get_conversation(agent_output: str) -> str:
    """Get conversation Id from the agent output stream."""
    conversation_id = ""
    for raw_line in agent_output.splitlines():
        line = raw_line.strip()

        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        if not conversation_id:
            conversation_id = event.get("conversation_id", "")

        if event.get("agent_action") == "result":
            result_obj = event.get("result") or {}
            if not conversation_id:
                conversation_id = result_obj.get("conversation_id")

    if not conversation_id:
        raise RuntimeError(
            "Could not find conversation_id in agy stream-json output."
        )

    return conversation_id


def format_tool_args(args: Any) -> list[str]:
    """Convert tool call arguments into a compact list of strings."""
    if isinstance(args, dict):
        formatted: list[str] = []
        for key, value in args.items():
            if isinstance(value, str):
                formatted.append(f"{key}={value}")
            else:
                compact = json.dumps(
                    value, separators=(",", ":"), ensure_ascii=False
                )
                formatted.append(f"{key}={compact}")
        return formatted
    if isinstance(args, list):
        return [
            item
            if isinstance(item, str)
            else json.dumps(item, separators=(",", ":"), ensure_ascii=False)
            for item in args
        ]
    if args is None:
        return []
    return [str(args)]


def format_agent_action(
        agent_action: Mapping[str, Any]
) -> Sequence[Mapping[str, Any]]:
    """Format antigravity agent action into file output representation."""
    formatted_agent_action = []
    if agent_action.get("type") != "PLANNER_RESPONSE":
        return formatted_agent_action
    thought = agent_action.get("thinking", "")
    tool_calls = agent_action.get("tool_calls", [])
    content = agent_action.get("content")
    if isinstance(thought, str):
        formatted_agent_action.append(
            {"agent_action": "thought", "payload": thought.strip()}
        )
    if isinstance(tool_calls, list):
        for tool_call in tool_calls:
            formatted_agent_action.append(
                {
                    "agent_action": "tool_call",
                    "payload": {
                        "tool": tool_call.get("name", ""),
                        "args": format_tool_args(tool_call.get("args"))
                    }
                }
            )
    if isinstance(content, str):
        formatted_agent_action.append(
            {"agent_action": "content", "payload": content.strip()}
        )
    return formatted_agent_action


def extract_events_from_transcript(
    transcript_path: Path,
    final_response: str = "",
) -> Sequence[Mapping[str, Any]]:
    """Extract thought, tool_call, and content events from a transcript.

    Args:
        transcript_path: Path to the conversation transcript directory.
        final_response: Pre-parsed final responsed from the agent.

    Returns:
        Output response JSONs from the agent harness.
    """
    events: list[dict[str, Any]] = []
    with transcript_path.open("r", encoding="utf-8") as f:
        agent_transcript = f.readlines()
    for line in agent_transcript:
        line = line.strip()
        agent_action = {}
        if line:
            agent_action = json.loads(line)
        agent_action = format_agent_action(agent_action)
        events.extend(agent_action)
    if final_response:
        events.append({"agent_action": "content", "payload": final_response})
    return events

