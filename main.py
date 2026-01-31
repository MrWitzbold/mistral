# chat.py
import os
import json
from dotenv import load_dotenv
from mistralai import Mistral
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

load_dotenv()
MODEL = "mistral-large-latest"
MEMORY_FILE = BASE_DIR / "memory.txt"

MAX_MESSAGES = 20   # how many messages to keep (rolling window)

def load_persona():
    with open(BASE_DIR / "persona.txt", "r", encoding="utf-8") as f:
        return f.read()

def load_memory():
    if not os.path.exists(MEMORY_FILE):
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


def trim_memory(messages):
    return messages[-MAX_MESSAGES:]


def main():
    api_key = os.getenv("MISTRAL_API_KEY")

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

            print("\n\n> ", reply)

            messages.append({"role": "assistant", "content": reply})

            messages = trim_memory(messages)
            save_memory(messages)


if __name__ == "__main__":
    main()

