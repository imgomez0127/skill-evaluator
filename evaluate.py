#!/usr/bin/env python3
"""Run a prompt through `agent harness` and export events as compact JSONL.

Exports thoughts, tool calls, and the final output prompt.
"""

import argparse
from collections.abc import Sequence
import json
import subprocess
from pathlib import Path
import sys

import antigravity_parser_lib

_DEFAULT_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"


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
        "agent harness",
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


def write_jsonl(
    expectation_name: str,
    output_dir: Path,
    events: Sequence[antigravity_parser_lib.AgentAction],
) -> None:
    """Serialize `AgentAction` records to `<output_dir>/<expectation>.jsonl`.

    Args:
      expectation_name: Base name for the output JSONL file (without `.jsonl`).
      output_dir: Destination directory for serialized transcript files.
      events: Sequence of `AgentAction` records to serialize.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{expectation_name}.jsonl"

    output_jsons = [
        json.dumps(
            antigravity_parser_lib.serialize_action(record),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        for record in events
    ]

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(output_jsons) + "\n")


def parse_args() -> argparse.Namespace:
    """Parse arguments from command line."""
    parser = argparse.ArgumentParser(
        description=(
            "Script for evaluating agent conversations base on user "
            "criteria, by sending it to an LLM-judge."
        )
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help=(
            "Prompt text to send to agent harness (omit or pass '-' to read "
            "from stdin)."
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
        default=Path("eval_output"),
        help=(
            "Destination directory for serialized JSONL transcripts"
            " (default: eval_output)."
        ),
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        help="Working directory for the agent harness subprocess.",
    )
    parser.add_argument(
        "--model",
        default="gemini-4-neon-high",
        help=(
            "Model override passed to agent harness --model"
            " (default: gemini-4-neon-high)."
        ),
    )
    parser.add_argument(
        "--effort",
        choices=["none", "low", "medium", "high", "xhigh", "max"],
        default="high",
        help=(
            "Optional reasoning effort passed to agent harness --effort "
            "(default: high)."
        ),
    )
    parser.add_argument(
        "--print-timeout",
        default="5m",
        help="Timeout passed to agent harness --print-timeout (default: 5m).",
    )
    parser.add_argument(
        "--sandbox",
        action="store_true",
        help="Pass --sandbox to agent harness.",
    )
    parser.add_argument(
        "--dangerously-skip-permissions",
        action="store_true",
        help="Flag to pass skipped permissions to agent harness.",
    )
    parser.add_argument(
        "--brain-dir",
        type=Path,
        default=_DEFAULT_BRAIN_DIR,
        help=f"Antigravity brain directory (default: {_DEFAULT_BRAIN_DIR}).",
    )
    parser.add_argument(
        "--saved_conversations",
        type=Path,
        default="",
        help="Path to a directory that has saved serialzied conversations.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.saved_conversations:
        conversations = antigravity_parser_lib.read_conversations(
            args.saved_conversations,
            open,
        )
    else:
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

        conversation_id = antigravity_parser_lib.get_conversation(
            agent_response
        )

        transcript_path = (
            args.brain_dir
            / conversation_id
            / ".system_generated"
            / "logs"
            / "transcript_full.jsonl"
        )
        if not transcript_path.is_file():
            raise FileNotFoundError(f"Transcript not found: {transcript_path}")

        events = antigravity_parser_lib.extract_events_from_transcript(
            transcript_path
        )

        # TODO: Replace placeholder with pulling data from expectations.
        write_jsonl("placeholder", args.output, events)

        conversations = antigravity_parser_lib.read_conversations(
            args.output,
            open,
        )


if __name__ == "__main__":
    main()
