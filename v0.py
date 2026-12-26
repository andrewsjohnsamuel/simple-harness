"""A small interactive chat harness for the local Magnitude inference API."""

from __future__ import annotations

import argparse
import os
import sys

from openai import APIConnectionError, APIStatusError, OpenAI, OpenAIError

DEFAULT_BASE_URL = "http://127.0.0.1:10100/inference/v1"
DEFAULT_MODEL = (
    "hf:AtomicChat/NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-GGUF/"
    "NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-AD-Q6_K/"
    "NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-AD-Q6_K-00001-of-00001.gguf"
)
SYSTEM_PROMPT = "You are a helpful assistant. Be clear, practical, and honest about uncertainty."


def chat(client: OpenAI, model: str, messages: list[dict[str, str]]) -> str:
    """Send the conversation to the configured OpenAI-compatible endpoint."""
    response = client.chat.completions.create(model=model, messages=messages)
    content = response.choices[0].message.content
    return content if content else "(The model returned an empty response.)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with a local Magnitude model.")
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

    # The local endpoint accepts requests without a remote API credential. The
    # SDK requires a non-empty key, so use a local placeholder by default.
    client = OpenAI(base_url=args.base_url, api_key=os.getenv("MAGNITUDE_API_KEY", "local"))
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    print(f"Magnitude chat · {args.model}")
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

        messages.append({"role": "user", "content": user_message})
        try:
            answer = chat(client, args.model, messages)
        except APIConnectionError:
            messages.pop()
            print(f"Could not reach Magnitude at {args.base_url}. Check that the local service is running.\n")
            continue
        except APIStatusError as exc:
            messages.pop()
            print(f"Magnitude returned HTTP {exc.status_code}: {exc.message}\n")
            continue
        except OpenAIError as exc:
            messages.pop()
            print(f"Request failed: {exc}\n")
            continue

        messages.append({"role": "assistant", "content": answer})
        print(f"assistant> {answer}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
