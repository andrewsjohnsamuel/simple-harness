"""Magnitude chat harness with a small, workspace-scoped tool set."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, OpenAI, OpenAIError

DEFAULT_BASE_URL = "http://127.0.0.1:10100/inference/v1"
DEFAULT_MODEL = (
    "hf:AtomicChat/NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-GGUF/"
    "NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-AD-Q6_K/"
    "NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-AD-Q6_K-00001-of-00001.gguf"
)
SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the available tools when they help answer the user. "
    "Files are limited to the local workspace directory."
)
WORKSPACE = (Path(__file__).resolve().parent / "workspace").resolve()
MAX_TOOL_ROUNDS = 6
MAX_READ_BYTES = 100_000

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and folders in a directory under the local workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative directory path; use '.' for the workspace root.",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file under the local workspace (up to 100 KB).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative file path.",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_time",
            "description": "Get the current local machine time, including timezone offset.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def workspace_path(relative_path: str) -> Path:
    """Resolve a tool path and reject anything outside the workspace."""
    candidate = (WORKSPACE / relative_path).resolve()
    try:
        candidate.relative_to(WORKSPACE)
    except ValueError as exc:
        raise ValueError("Path must stay inside the workspace directory.") from exc
    return candidate


def list_files(path: str) -> str:
    directory = workspace_path(path)
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {path}")
    entries = sorted(directory.iterdir(), key=lambda item: (item.is_file(), item.name.casefold()))
    rows = [f"{'file' if item.is_file() else 'dir '}  {item.relative_to(WORKSPACE)}" for item in entries[:200]]
    if len(entries) > 200:
        rows.append("… (showing first 200 entries)")
    return "\n".join(rows) if rows else "(directory is empty)"


def read_file(path: str) -> str:
    file_path = workspace_path(path)
    if not file_path.is_file():
        raise ValueError(f"Not a file: {path}")
    if file_path.stat().st_size > MAX_READ_BYTES:
        raise ValueError(f"File is larger than the {MAX_READ_BYTES}-byte limit.")
    return file_path.read_text(encoding="utf-8")


def run_tool(name: str, arguments_json: str) -> str:
    """Validate and run one registered tool; return a JSON result to the model."""
    try:
        arguments = json.loads(arguments_json or "{}")
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        if name == "list_files":
            result: Any = list_files(**arguments)
        elif name == "read_file":
            result = read_file(**arguments)
        elif name == "current_time":
            if arguments:
                raise ValueError("current_time takes no arguments.")
            result = datetime.now().astimezone().isoformat(timespec="seconds")
        else:
            raise ValueError(f"Unknown tool: {name}")
        return json.dumps({"ok": True, "result": result}, ensure_ascii=False)
    except (OSError, UnicodeError, TypeError, ValueError) as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def chat(client: OpenAI, model: str, messages: list[dict[str, Any]]) -> str:
    """Run tool calls until the model returns a final text answer."""
    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )
        message = response.choices[0].message
        calls = message.tool_calls or []

        if not calls:
            answer = message.content or "(The model returned an empty response.)"
            messages.append({"role": "assistant", "content": answer})
            return answer

        # Preserve the assistant's tool-call request before returning each result.
        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in calls
                ],
            }
        )
        for call in calls:
            print(f"[tool] {call.function.name}({call.function.arguments})")
            result = run_tool(call.function.name, call.function.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    raise RuntimeError(f"Model exceeded the {MAX_TOOL_ROUNDS}-round tool-call limit.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with Magnitude using local tools.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("MAGNITUDE_BASE_URL", DEFAULT_BASE_URL),
        help="OpenAI-compatible API base URL (default: Magnitude on localhost:10100)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("MAGNITUDE_MODEL", DEFAULT_MODEL),
        help="Model identifier served by Magnitude",
    )
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=os.getenv("MAGNITUDE_API_KEY", "local"))
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    print(f"Magnitude tool chat · {args.model}")
    print(f"Workspace: {WORKSPACE}")
    print("Tools: list_files, read_file, current_time")
    print("Type /exit to quit, /reset to clear the conversation.\n")
    while True:
        try:
            user_message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_message:
            continue
        if user_message.lower() in {"/exit", "/quit"}:
            break
        if user_message.lower() == "/reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Conversation cleared.\n")
            continue

        history_length = len(messages)
        messages.append({"role": "user", "content": user_message})
        try:
            answer = chat(client, args.model, messages)
        except APIConnectionError:
            del messages[history_length:]
            print(f"Could not reach Magnitude at {args.base_url}. Check that the local service is running.\n")
            continue
        except APIStatusError as exc:
            del messages[history_length:]
            print(f"Magnitude returned HTTP {exc.status_code}: {exc.message}\n")
            continue
        except (OpenAIError, RuntimeError) as exc:
            del messages[history_length:]
            print(f"Request failed: {exc}\n")
            continue

        print(f"assistant> {answer}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
