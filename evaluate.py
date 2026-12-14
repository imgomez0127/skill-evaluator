#!/usr/bin/env python3
"""Run a prompt through `agy` and export events as compact JSONL.

Exports thoughts, tool calls, and the final output prompt.
"""

import argparse
from collections.abc import Mapping, Sequence
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"


def read_prompt(prompt_arg: str | None, prompt_file: Path | None) -> str:
    """Resolve the prompt from CLI arg, file, or stdin.

    Args:
        prompt_arg: Positional argument representing the prompt
        prompt_file: File path to the prompt.

    Returns:
        Prompt that the agent will evaluate.

    Raises:
        ValueError: If no valid prompt is provided either through stdin, or
            file arguments.
    """
    if prompt_file is not None and prompt_file.is_file():
        return prompt_file.read_text(encoding="utf-8").strip()
    if prompt_arg is not None and prompt_arg != "-":
        return prompt_arg.strip()
    # Checks if stdin is an interactive terminal.
    # If not then assume that the inputs are piped through stdin.
    if not sys.stdin.isatty():
        text = sys.stdin.read().strip()
        if text:
            return text
    raise ValueError(
        "No valid prompt provided. Pass a prompt argument, --prompt-file,"
        " or pipe the prompt through stdin."
    )


def run_antigravity(
    prompt: str,
    *,
    cwd: Path | None = None,
    model: str = "",
    effort: str = "",
    print_timeout: str = "",
    sandbox: bool = False,
    skip_permissions: bool = False,
) -> str:
    """Run the prompt through antigravity to get the agent harness output."""
    cmd = [
        "agy",
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--mode",
        "auto",
    ]
    if model:
        cmd.extend(["--model", model])
    if effort:
        cmd.extend(["--effort", effort])
    if print_timeout:
        cmd.extend(["--print-timeout", print_timeout])
    if sandbox:
        cmd.append("--sandbox")
    if skip_permissions:
        cmd.append("--dangerously-skip-permissions")

    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd and cwd.is_dir() else None,
        capture_output=True,
        text=True,
        check=True
    )

    return proc.stdout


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

        if event.get("event") == "result":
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
            {"event": "thought", "payload": thought.strip()}
        )
    if isinstance(tool_calls, list):
        for tool_call in tool_calls:
            formatted_agent_action.append(
                {
                    "event": "tool_call",
                    "payload": {
                        "tool": tool_call.get("name", ""),
                        "args": format_tool_args(tool_call.get("args"))
                    }
                }
            )
    if isinstance(content, str):
        formatted_agent_action.append(
            {"event": "content", "payload": content.strip()}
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
        events.append({"event": "content", "payload": final_response})
    return events


def write_jsonl(events: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    """Write compact JSONL (no extra whitespace) to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_jsons = [
        json.dumps(record, separators=(",", ":"), ensure_ascii=False)
        for record in events
    ]

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(output_jsons) + "\n")


def parse_args() -> argparse.Namespace:
    """Parse arguments from command line."""
    parser = argparse.ArgumentParser(
        description=(
            "Pipe a prompt into `agy` and save thoughts, tool calls, and final"
            " output to compact JSONL."
        )
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help=(
            "Prompt text to send to agy (omit or pass '-' to read from stdin)."
        ),
    )
    parser.add_argument(
        "-f",
        "--prompt-file",
        type=Path,
        help=(
            "Read the prompt from a file instead of positional argument/stdin."
            " If this is set, this tool will ignore the prompt from the"
            " positional argument."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("eval_output.jsonl"),
        help="Destination JSONL file path (default: eval_output.jsonl).",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        help="Working directory for the agy subprocess.",
    )
    parser.add_argument(
        "--model",
        default="gemini-4-neon-high",
        help=(
            "Model override passed to agy --model"
            " (default: gemini-4-neon-high)."
        ),
    )
    parser.add_argument(
        "--effort",
        choices=["none", "low", "medium", "high", "xhigh", "max"],
        default="high",
        help=(
            "Optional reasoning effort passed to agy --effort (default: high)."
        ),
    )
    parser.add_argument(
        "--print-timeout",
        default="5m",
        help="Timeout passed to agy --print-timeout (default: 5m).",
    )
    parser.add_argument(
        "--sandbox",
        action="store_true",
        help="Pass --sandbox to agy.",
    )
    parser.add_argument(
        "--dangerously-skip-permissions",
        action="store_true",
        help="Pass --dangerously-skip-permissions to agy.",
    )
    parser.add_argument(
        "--brain-dir",
        type=Path,
        default=DEFAULT_BRAIN_DIR,
        help=f"Antigravity brain directory (default: {DEFAULT_BRAIN_DIR}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt = read_prompt(args.prompt, args.prompt_file)

    agent_response = run_antigravity(
        prompt,
        cwd=args.cwd,
        model=args.model,
        effort=args.effort,
        print_timeout=args.print_timeout,
        sandbox=args.sandbox,
        skip_permissions=args.dangerously_skip_permissions,
    )

    conversation_id = get_conversation(agent_response)

    transcript_path = (
        args.brain_dir
        / conversation_id
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")

    events = extract_events_from_transcript(transcript_path)
    write_jsonl(events, args.output)

    thought_count = sum(1 for e in events if e["event"] == "thought")
    tool_count = sum(1 for e in events if e["event"] == "tool_call")
    print(
        f"Conversation {conversation_id}: wrote {len(events)} events "
        f"({thought_count} thoughts, {tool_count} tool_calls) "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
