"""Magnitude agent harness with workspace-scoped read and write tools."""

from __future__ import annotations

import argparse
import anyio
import json
import os
import re
import sys
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters
from openai import APIConnectionError, APIStatusError, OpenAI, OpenAIError

DEFAULT_BASE_URL = "http://127.0.0.1:10100/inference/v1"
DEFAULT_MODEL = (
    "hf:AtomicChat/NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-GGUF/"
    "NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-AD-Q6_K/"
    "NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-AD-Q6_K-00001-of-00001.gguf"
)
SYSTEM_PROMPT = (
    "You are a helpful assistant working in an agent loop. Use tools to inspect or change "
    "workspace files when useful, check tool results, and continue until the task is done. "
    "Only access files inside the local workspace directory. Do not claim a write succeeded "
    "unless the write tool reports success."
)
WORKSPACE = (Path(__file__).resolve().parent / "workspace").resolve()
MCP_SETTINGS = Path(__file__).resolve().parent / ".agent" / "settings.json"
MAX_TOOL_ROUNDS = 6
MAX_READ_BYTES = 100_000
MAX_WRITE_BYTES = 100_000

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
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create or update a UTF-8 text file under the local workspace. "
                "Existing files require overwrite=true."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative file path, such as 'notes/plan.md'.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete UTF-8 text to write to the file.",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Set true only when replacing an existing file is intended.",
                    },
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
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


def write_file(path: str, content: str, overwrite: bool = False) -> str:
    """Write UTF-8 text inside the workspace, refusing accidental replacement."""
    file_path = workspace_path(path)
    if not path or file_path == WORKSPACE:
        raise ValueError("A file path inside the workspace is required.")
    if not isinstance(content, str):
        raise ValueError("File content must be text.")
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be true or false.")
    if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
        raise ValueError(f"Content is larger than the {MAX_WRITE_BYTES}-byte limit.")
    if file_path.exists() and not overwrite:
        raise ValueError("File already exists. Pass overwrite=true to replace it.")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8", newline="")
    return f"Wrote {file_path.relative_to(WORKSPACE)} ({len(content.encode('utf-8'))} bytes)."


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
        elif name == "write_file":
            result = write_file(**arguments)
        else:
            raise ValueError(f"Unknown tool: {name}")
        return json.dumps({"ok": True, "result": result}, ensure_ascii=False)
    except (OSError, UnicodeError, TypeError, ValueError) as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def load_mcp_servers() -> dict[str, dict[str, Any]]:
    """Read stdio server definitions from .agent/settings.json."""
    if not MCP_SETTINGS.is_file():
        return {}
    settings = json.loads(MCP_SETTINGS.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("The settings file must contain a JSON object.")
    servers = settings.get("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError("The mcpServers setting must be a JSON object.")
    return servers


def mcp_tool_alias(server_name: str, tool_name: str) -> str:
    """Create a distinct function name for an MCP server/tool pair."""
    alias = "mcp__" + server_name + "__" + tool_name
    alias = re.sub(r"[^A-Za-z0-9_-]", "_", alias)
    if len(alias) > 64:
        raise ValueError(f"MCP tool name is too long: {server_name}.{tool_name}")
    return alias


async def connect_mcp_servers(
    stack: AsyncExitStack,
) -> tuple[dict[str, tuple[Client, str]], list[dict[str, Any]]]:
    """Launch configured stdio servers and expose their tools to the model."""
    try:
        server_configs = load_mcp_servers()
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"MCP settings error in {MCP_SETTINGS}: {exc}")
        return {}, []

    clients: dict[str, tuple[Client, str]] = {}
    schemas: list[dict[str, Any]] = []
    used_aliases: set[str] = set()

    for server_name, config in server_configs.items():
        if not isinstance(server_name, str) or not isinstance(config, dict):
            print(f"Skipping invalid MCP server entry: {server_name!r}")
            continue
        command = config.get("command")
        arguments = config.get("args", [])
        env = config.get("env")
        if not isinstance(command, str) or not command:
            print(f"Skipping MCP server {server_name}: command is missing.")
            continue
        if not isinstance(arguments, list) or not all(isinstance(item, str) for item in arguments):
            print(f"Skipping MCP server {server_name}: args must be a list of strings.")
            continue
        if env is not None and (
            not isinstance(env, dict)
            or not all(isinstance(key, str) and isinstance(value, str) for key, value in env.items())
        ):
            print(f"Skipping MCP server {server_name}: env must contain string values.")
            continue

        try:
            params = StdioServerParameters(command=command, args=arguments, env=env)
            mcp_client = await stack.enter_async_context(Client(params, read_timeout_seconds=60))
            listed = await mcp_client.list_tools()
            server_tool_count = 0
            for tool in listed.tools:
                alias = mcp_tool_alias(server_name, tool.name)
                if alias in used_aliases:
                    print(f"Skipping duplicate MCP tool name: {alias}")
                    continue
                used_aliases.add(alias)
                clients[alias] = (mcp_client, tool.name)
                schema = tool.input_schema or {"type": "object", "properties": {}}
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": alias,
                            "description": f"MCP server {server_name}: {tool.description or tool.name}",
                            "parameters": schema,
                        },
                    }
                )
                server_tool_count += 1
            print(f"Connected MCP server {server_name}: {server_tool_count} tool(s)")
        except Exception as exc:
            print(f"Could not start MCP server {server_name}: {exc}")

    return clients, schemas


def mcp_result_text(result: Any) -> str:
    """Convert standard MCP content blocks into text for the chat model."""
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        body = json.dumps(structured, ensure_ascii=False, default=str)
    else:
        parts: list[str] = []
        for block in getattr(result, "content", []):
            block_text = getattr(block, "text", None)
            if block_text is not None:
                parts.append(block_text)
            else:
                dump = getattr(block, "model_dump", None)
                parts.append(json.dumps(dump(mode="json") if dump else str(block), ensure_ascii=False))
        body = "\n".join(parts) or "(MCP server returned no content.)"
    if getattr(result, "is_error", False):
        return json.dumps({"ok": False, "error": body}, ensure_ascii=False)
    return json.dumps({"ok": True, "result": body}, ensure_ascii=False)


async def chat(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    mcp_clients: dict[str, tuple[Client, str]],
    mcp_schemas: list[dict[str, Any]],
) -> str:
    """Agent loop: ask, execute requested tools, feed back results, and repeat."""
    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS + mcp_schemas,
            tool_choice="auto",
        )
        message = response.choices[0].message
        calls = message.tool_calls or []

        if not calls:
            answer = message.content or "(The model returned an empty response.)"
            messages.append({"role": "assistant", "content": answer})
            return answer

        # Keep the action in the transcript so the model can reason from its result.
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
            if call.function.name in mcp_clients:
                mcp_client, remote_tool_name = mcp_clients[call.function.name]
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                    mcp_result = await mcp_client.call_tool(remote_tool_name, arguments)
                    result = mcp_result_text(mcp_result)
                except Exception as exc:
                    result = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
            else:
                result = run_tool(call.function.name, call.function.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    raise RuntimeError(
        f"Agent stopped after {MAX_TOOL_ROUNDS} tool rounds without a final answer. "
        "Try narrowing the request."
    )


async def run_agent(args: argparse.Namespace) -> int:
    client = OpenAI(base_url=args.base_url, api_key=os.getenv("MAGNITUDE_API_KEY", "local"))
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    async with AsyncExitStack() as stack:
        mcp_clients, mcp_schemas = await connect_mcp_servers(stack)
        print(f"Magnitude agent · {args.model}")
        print(f"Workspace: {WORKSPACE}")
        print(f"MCP settings: {MCP_SETTINGS}")
        print(f"Tools: local ({', '.join(tool['function']['name'] for tool in TOOL_SCHEMAS)}), MCP ({len(mcp_schemas)})")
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
                answer = await chat(client, args.model, messages, mcp_clients, mcp_schemas)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a Magnitude agent with local workspace tools.")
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

    return anyio.run(run_agent, args)


if __name__ == "__main__":
    sys.exit(main())
