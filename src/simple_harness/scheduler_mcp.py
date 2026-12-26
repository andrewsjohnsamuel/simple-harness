"""Session-local MCP tools for delivering scheduled prompts into the live chat."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

from mcp.server import MCPServer

from .schedule_utils import cron_matches, parse_cron

server = MCPServer(
    "simple-harness-session-scheduler",
    instructions=(
        "Schedules exist only for the lifetime of the connected Simple Harness session. "
        "A due task is delivered into that conversation as a new user message."
    ),
)
SESSION_TASKS: dict[str, dict[str, Any]] = {}


@server.tool()
def create_agent_task(
    name: str,
    prompt: str,
    cron: str | None = None,
    delay_seconds: int | None = None,
    max_runs: int = 1,
) -> dict[str, str]:
    """Schedule a prompt for the active chat session.

    Use a five-field local-time cron expression for recurring schedules, such as
    `*/15 * * * *` or `0 9 * * 1-5`. Use delay_seconds for a one-time short delay.
    Jobs are held in memory and disappear when this CLI session closes.
    """
    clean_name = " ".join(name.split())
    clean_prompt = prompt.strip()
    if not clean_name or len(clean_name) > 80:
        raise ValueError("name must contain 1 to 80 characters.")
    if not clean_prompt or len(clean_prompt) > 8_000:
        raise ValueError("prompt must contain 1 to 8,000 characters.")
    if (cron is None) == (delay_seconds is None):
        raise ValueError("Provide exactly one of cron or delay_seconds.")
    if isinstance(max_runs, bool) or not isinstance(max_runs, int) or not 1 <= max_runs <= 100_000:
        raise ValueError("max_runs must be an integer from 1 to 100000.")

    now = datetime.now().astimezone()
    if cron is not None:
        parse_cron(cron)
        schedule_label = cron
        due_at = ""
    else:
        if isinstance(delay_seconds, bool) or not isinstance(delay_seconds, int) or not 1 <= delay_seconds <= 86_400:
            raise ValueError("delay_seconds must be an integer from 1 to 86400.")
        if max_runs != 1:
            raise ValueError("A delay_seconds schedule runs once; max_runs must be 1.")
        due_at = (now + timedelta(seconds=delay_seconds)).isoformat(timespec="seconds")
        schedule_label = f"once in {delay_seconds} second(s)"

    task_id = uuid.uuid4().hex[:12]
    SESSION_TASKS[task_id] = {
        "id": task_id,
        "name": clean_name,
        "prompt": clean_prompt,
        "cron": cron or "",
        "due_at": due_at,
        "max_runs": max_runs,
        "run_count": 0,
        "status": "scheduled",
        "last_occurrence": "",
        "created_at": now.isoformat(timespec="seconds"),
    }
    return {
        "id": task_id,
        "name": clean_name,
        "schedule": schedule_label,
        "max_runs": str(max_runs),
        "message": "Scheduled for this active chat session only.",
    }


@server.tool()
def list_agent_tasks() -> list[dict[str, str]]:
    """List schedules currently held in the active chat session."""
    return [
        {
            "id": str(task["id"]),
            "name": str(task["name"]),
            "schedule": str(task["cron"] or task["due_at"]),
            "max_runs": str(task["max_runs"]),
            "run_count": str(task["run_count"]),
            "status": str(task["status"]),
        }
        for task in SESSION_TASKS.values()
    ]


@server.tool()
def cancel_agent_task(task_id: str) -> dict[str, str]:
    """Cancel one session-local schedule by ID."""
    task = SESSION_TASKS.get(task_id)
    if task is None:
        raise ValueError(f"Scheduled task {task_id} was not found in this session.")
    task["status"] = "cancelled"
    return {"id": task_id, "name": str(task["name"]), "status": "cancelled"}


@server.tool()
def take_due_agent_messages() -> list[dict[str, str]]:
    """Internal poll used by the host to deliver due prompts into the conversation."""
    now = datetime.now().astimezone()
    minute_key = now.strftime("%Y-%m-%dT%H:%M")
    due_messages: list[dict[str, str]] = []
    for task in SESSION_TASKS.values():
        if task["status"] != "scheduled":
            continue

        is_due = False
        if task["cron"]:
            occurrence_key = f"cron:{minute_key}"
            if task["last_occurrence"] != occurrence_key and cron_matches(str(task["cron"]), now):
                is_due = True
        else:
            occurrence_key = "delay"
            try:
                is_due = now >= datetime.fromisoformat(str(task["due_at"]))
            except ValueError:
                task["status"] = "failed"
                continue

        if not is_due:
            continue
        task["run_count"] += 1
        task["last_occurrence"] = occurrence_key
        if int(task["run_count"]) >= int(task["max_runs"]):
            task["status"] = "completed"
        due_messages.append(
            {
                "id": str(task["id"]),
                "name": str(task["name"]),
                "prompt": str(task["prompt"]),
                "run_count": str(task["run_count"]),
                "max_runs": str(task["max_runs"]),
            }
        )
    return due_messages


if __name__ == "__main__":
    server.run(transport="stdio")
