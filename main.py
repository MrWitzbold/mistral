#!/usr/bin/env python3

import os
import json
from dotenv import load_dotenv
from mistralai import Mistral
from pathlib import Path

# =========================================================
# Setup
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv()

MODEL = "mistral-large-latest"

MEMORY_FILE = BASE_DIR / "memory.txt"
PERSONA_FILE = BASE_DIR / "persona.txt"

MAX_MESSAGES = 200        # rolling recent memory
MAX_CHARS = 60_000       # safe context size before summarizing

PINK = "\033[95m"
RESET = "\033[0m"


# =========================================================
# Persona
# =========================================================

def load_persona():
    with open(PERSONA_FILE, "r", encoding="utf-8") as f:
        return f.read()


# =========================================================
# Memory I/O
# =========================================================

def load_memory():
    if not MEMORY_FILE.exists():
        return []

    messages = []
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        for line in f:
            messages.append(json.loads(line))
    return messages


def save_memory(messages):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        for msg in messages:
            f.write(json.dumps(msg) + "\n")


# =========================================================
# Memory size helpers
# =========================================================

def memory_char_count(messages):
    return sum(len(m["content"]) for m in messages)


# =========================================================
# Smart summarization (long-term memory compression)
# =========================================================

def summarize_memory(mistral, messages):
    print("\n[compressing long-term memory...]\n")

    history_text = "\n".join(
        f"{m['role']}: {m['content']}"
        for m in messages
        if m["role"] != "system"
    )

    prompt = f"""
Summarize this conversation history.

Keep only:
- important events
- emotional or personal revelations
- recurring interests (math, coding, etc.)
- facts about the user
- relationship dynamics

Write a concise narrative memory like:

"The user and the assistant previously discussed X. The user shared Y. They bonded over Z."

Conversation:
{history_text}
"""

    res = mistral.chat.complete(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    summary = res.choices[0].message.content.strip()

    return [{
        "role": "assistant",
        "content": "[Long-term memory summary]\n" + summary
    }]


def maybe_compress_memory(mistral, messages):
    # summarize if too large
    if memory_char_count(messages) > MAX_CHARS:
        messages = summarize_memory(mistral, messages)

    # still keep rolling window
    return messages[-MAX_MESSAGES:]


# =========================================================
# Main loop (same behavior as before)
# =========================================================

def main():
    api_key = os.getenv("MISTRAL_API_KEY")

    if not api_key:
        raise RuntimeError("MISTRAL_API_KEY not set")

    with Mistral(api_key=api_key) as mistral:
        messages = load_memory()

        system_prompt = load_persona()

        messages.insert(0, {
            "role": "system",
            "content": system_prompt
        })

        print("Terminal Mistral Chat (type 'exit' to quit)\n")

        while True:
            user = input("send: ")

            if user.lower() == "exit":
                break

            messages.append({"role": "user", "content": user})

            res = mistral.chat.complete(
                model=MODEL,
                messages=messages
            )

            reply = res.choices[0].message.content

            print(f"\n\n{PINK}> {reply}{RESET}")

            messages.append({"role": "assistant", "content": reply})

            messages = maybe_compress_memory(mistral, messages)
            save_memory(messages)


if __name__ == "__main__":
    main()

