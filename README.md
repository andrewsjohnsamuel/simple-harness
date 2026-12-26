# Simple Harness

A small Python agent harness for an OpenAI-compatible local inference server. It
keeps the agent loop visible and uses the official MCP client pattern to add
tools without depending on an agent framework.

The project demonstrates a few core pieces working together:

- Chat completions against a configurable OpenAI-compatible endpoint
- A bounded agent loop that executes function calls and returns tool results to the model
- Local tools for time and one-fact-at-a-time Markdown memory
- MCP servers launched over stdio from a local JSON settings file
- Session-local scheduled prompts delivered back into the active conversation

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI-compatible inference endpoint (local Magnitude is the default; a hosted OpenAI API can also be used)
- Node.js and npm for the example filesystem MCP server
- `uvx` for the example time and fetch MCP servers

## Quick start

```powershell
uv sync
Copy-Item .agent/settings.example.json .agent/settings.json
uv run simple-harness
```

The example settings file is configured for Windows. It starts the filesystem
server with access only to this repository's `workspace/` directory, plus the
session scheduler, time, and fetch servers. MCP packages may be downloaded the
first time the servers start.

To connect a different inference endpoint or model:

```powershell
uv run simple-harness --base-url http://127.0.0.1:10100/inference/v1 --model "your-model-id"
```

The same options can be set with `MAGNITUDE_BASE_URL` and `MAGNITUDE_MODEL`.
`MAGNITUDE_API_KEY` is optional and defaults to `local`, which works with many
local inference servers that require a non-empty compatibility value.

## Use the OpenAI API

Copy `.env.example` to `.env`, uncomment the three OpenAI settings, and enter
your API key and a model available to your OpenAI project:

```powershell
Copy-Item .env.example .env
# Edit .env and set OPENAI_API_KEY and OPENAI_MODEL
uv run --env-file .env simple-harness
```

`OPENAI_BASE_URL` defaults to `https://api.openai.com/v1` when an OpenAI key is
set without another endpoint. You can also set it explicitly in `.env`, or pass
`--base-url` and `--model` on the command line. The key stays in the ignored
`.env` file and is passed to the OpenAI client through the environment. If both
local Magnitude settings and OpenAI settings are present, explicitly pass the
endpoint you want with `--base-url`.

## How it works

```text
User input
    |
    v
Configured chat completion <---- tool results
    |                              ^
    | function calls               |
    v                              |
Local tool registry / MCP clients -+
    |
    +-- local Python tools
    +-- MCP stdio servers from .agent/settings.json
```

The CLI sends the conversation and tool schemas to the model. If the response
contains tool calls, the harness runs them, adds the results to the transcript,
and asks the model again. The loop allows up to 100 tool-call rounds and ends
when the model returns a normal response without tool calls.

The maintained application is in `src/simple_harness/`. `agent.py` contains the
CLI and agent loop; `scheduler_mcp.py` provides the in-memory scheduler; and
`schedule_utils.py` parses and matches five-field cron expressions.

## Walk through the examples

The root-level scripts show how the harness grew in small steps:

1. `v0.py` sends a basic conversation to the inference endpoint.
2. `v1.py` adds workspace tools and repeats model calls when it requests tools.
3. `v3.py` adds MCP server discovery and write support.
4. `src/simple_harness/` is the packaged CLI with memory, MCP, and session schedules.

`v4.py` is a small compatibility launcher for the packaged CLI. New changes
belong in `src/simple_harness/` so there is one maintained implementation.

## Commands

| Command | Description |
| --- | --- |
| `/help` | Show available commands |
| `/models` | List models reported by the configured endpoint |
| `/tools` | List local and connected MCP tools |
| `/memory` | Show saved memory from `memory.md` |
| `/reset` | Clear the conversation and reload memory |
| `/quit` | Close the CLI and its MCP sessions cleanly |

## MCP servers

The CLI reads `.agent/settings.json`. Start with
`.agent/settings.example.json`, then add or remove servers in its `mcpServers`
object. Each server entry supports `command`, `args`, and optional `env`. The
special command `{python}` resolves to the Python interpreter running the CLI.
Arguments can use `${PROJECT_ROOT}` to refer to this checkout, which is useful
for paths that should work after cloning the project elsewhere.

MCP server tools are exposed to the model under names such as
`mcp__filesystem__read_file`. The CLI discovers tool schemas at startup and
keeps each server connection open until the session exits.

## Session schedules

The `agent-scheduler` MCP server stores schedules in memory for the active CLI
process. The model can create, list, and cancel tasks when asked. It supports:

- `delay_seconds` for a one-time prompt, from 1 to 86,400 seconds
- A five-field local-time cron expression for recurring prompts
- `max_runs` to cap a recurring task; it defaults to `1`

When a schedule is due, its prompt is added to the active transcript as a new
user message and handled by the same agent loop. The poller checks twice per
second; cron expressions have minute-level resolution. Schedules are not
persistent and disappear when the CLI exits.

## Memory and local data

The `save_memory` and `remove_memory` tools manage one fact per Markdown bullet
in the root `memory.md`. Removal matches the exact fact text. Memory is loaded
into the system context as data, and the harness limits the file to 40 KB.

`memory.md`, `.agent/settings.json`, and files placed under `workspace/` are
ignored by Git. This keeps local facts, machine paths, and workspace contents
out of commits. The settings template grants the filesystem MCP server access
only to `workspace/`; review any additional roots before adding them.

## Project layout

```text
.
├── .agent/
│   └── settings.example.json
├── .env.example
├── src/
│   └── simple_harness/
│       ├── agent.py
│       ├── schedule_utils.py
│       └── scheduler_mcp.py
├── v0.py                 # Basic chat
├── v1.py                 # Local tools and agent loop
├── v3.py                 # MCP and file writes
├── v4.py                 # Packaged CLI launcher
├── workspace/             # Local files; contents are ignored by Git
├── .gitignore
├── pyproject.toml
└── uv.lock
```

## Development

Install the locked dependencies and run the CLI:

```powershell
uv sync
uv run simple-harness --help
uv run simple-harness
```

The package can also be started as a module:

```powershell
uv run python -m simple_harness
```
