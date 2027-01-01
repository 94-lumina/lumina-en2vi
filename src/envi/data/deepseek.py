"""Chat with the DeepSeek API and keep count of what it costs.

The key is read from a local notes file that git ignores; it is never printed or saved.
"""

import json
import re
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path

BASE_URL = "https://api.deepseek.com"
MAX_TOKENS = 2000
THINKING_MAX_TOKENS = 16000
# Higher for writing scenes, zero for translating them.
WRITE_TEMPERATURE = 1.0

# USD per million tokens, off-peak, from the official pricing page (checked December 2026).
# Peak hours (weekdays 01:00-04:00 and 06:00-10:00 UTC) cost twice as much.
PRICES = {
    "deepseek-flash": {"hit": 0.003, "miss": 0.15, "output": 0.6},
    "deepseek-v4-pro": {"hit": 0.022, "miss": 0.66, "output": 1.98},
}

# send(path, key, body) -> parsed reply; a body of None means GET
Send = Callable[[str, str, dict | None], dict]


def load_key(notes: Path) -> str:
    found = re.search(r"^DEEPSEEK_API_KEY=(\S+)", notes.read_text(encoding="utf-8"), re.MULTILINE)
    if not found:
        raise ValueError(f"no DEEPSEEK_API_KEY line in {notes.name}")
    return found.group(1)


def send_https(path: str, key: str, body: dict | None) -> dict:
    request = urllib.request.Request(
        BASE_URL + path,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as reply:
        return json.load(reply)


def cost(usage: dict, model: str, peak: bool) -> float:
    price = PRICES[model]
    off_peak = sum(usage[kind] * price[kind] for kind in ("hit", "miss", "output")) / 1_000_000
    return off_peak * 2 if peak else off_peak


class Client:
    """Usable as a chat(messages, sample) function."""

    def __init__(self, key: str, model: str, send: Send = send_https, thinking: bool = False):
        self._key = key
        self._send = send
        self.model = model
        self.thinking = thinking
        self.usage = {"calls": 0, "hit": 0, "miss": 0, "output": 0}
        # Bulk generation calls one client from many threads.
        self._lock = threading.Lock()

    def __call__(self, messages: list[dict[str, str]], sample: bool) -> str:
        body = {"model": self.model, "messages": messages}
        if self.thinking:
            # Thinking mode ignores temperature.
            body |= {"thinking": {"type": "enabled"}, "max_tokens": THINKING_MAX_TOKENS}
        else:
            body |= {"thinking": {"type": "disabled"}, "max_tokens": MAX_TOKENS,
                     "temperature": WRITE_TEMPERATURE if sample else 0}
        reply = self._send("/chat/completions", self._key, body)
        used = reply["usage"]
        with self._lock:
            self.usage["calls"] += 1
            self.usage["hit"] += used.get("prompt_cache_hit_tokens", 0)
            self.usage["miss"] += used.get("prompt_cache_miss_tokens", 0)
            self.usage["output"] += used.get("completion_tokens", 0)
        return reply["choices"][0]["message"]["content"]

    def balance(self) -> dict[str, str]:
        reply = self._send("/user/balance", self._key, None)
        return {info["currency"]: info["total_balance"] for info in reply["balance_infos"]}
