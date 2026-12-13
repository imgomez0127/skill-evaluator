#!/usr/bin/env python3
"""Run a prompt through `agy` and export events as compact JSONL.

Exports thoughts, tool calls, and the final output prompt.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"


def read_prompt(prompt_arg: str | None, prompt_file: Path | None) -> str:
    """Resolve the prompt from CLI arg, file, or stdin."""
    if prompt_file is not None and prompt_file.is_file():
        return prompt_file.read_text(encoding="utf-8").strip()
    if prompt_arg is not None and prompt_arg != "-":
        return prompt_arg.strip()
    # Checks if stdin is an interactive terminal.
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


def parse_agent_output(agent_output: str) -> tuple[str, str]:
    """Parse agent output from agent harness."""
    conversation_id = ""
    final_response = ""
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
            final_response = result_obj.get("response", "")

    if not conversation_id:
        raise RuntimeError(
            "Could not find conversation_id in agy stream-json output."
        )

    return conversation_id, final_response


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


def extract_events_from_transcript(
    transcript_path: Path,
    final_response: str = "",
) -> list[dict[str, Any]]:
    """Extract thought, tool_call, and done events from a transcript."""
    events: list[dict[str, Any]] = []
    last_content = ""

    with transcript_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            step = json.loads(line)
            if step.get("type") != "PLANNER_RESPONSE":
                continue

            thinking = (step.get("thinking") or "").strip()
            if thinking:
                events.append({"event": "thought", "payload": thinking})

            for tc in step.get("tool_calls") or []:
                events.append(
                    {
                        "event": "tool_call",
                        "payload": {
                            "tool": tc.get("name", ""),
                            "args": format_tool_args(tc.get("args")),
                        },
                    }
                )

            content = step.get("content")
            if isinstance(content, str) and content.strip():
                last_content = content

    done_text = (final_response or last_content).strip()
    events.append({"event": "done", "payload": done_text})
    return events


def write_jsonl(events: list[dict[str, Any]], output_path: Path) -> None:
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

    conversation_id, final_response = parse_agent_output(agent_response)

    transcript_path = (
        args.brain_dir
        / conversation_id
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")

    events = extract_events_from_transcript(
        transcript_path, final_response=final_response
    )
    write_jsonl(events, args.output)

    thought_count = sum(1 for e in events if e["event"] == "thought")
    tool_count = sum(1 for e in events if e["event"] == "tool_call")
    print(
        f"Conversation {conversation_id}: wrote {len(events)} events "
        f"({thought_count} thoughts, {tool_count} tool_calls, 1 done) "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
