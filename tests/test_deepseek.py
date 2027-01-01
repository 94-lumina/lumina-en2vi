"""Tests for the DeepSeek client, with the network replaced by a fake."""

from envi.data import deepseek


def test_key_is_read_from_the_local_notes(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("# x\n\nDEEPSEEK_API_KEY=sk-abc123\n", encoding="utf-8")

    assert deepseek.load_key(notes) == "sk-abc123"


def test_chat_sends_the_request_and_adds_up_usage():
    sent = []

    def send(path, key, body):
        sent.append((path, key, body))
        usage = {"prompt_cache_hit_tokens": 10, "prompt_cache_miss_tokens": 90, "completion_tokens": 50}
        return {"choices": [{"message": {"content": "hello"}}], "usage": usage}

    chat = deepseek.Client("k", "deepseek-flash", send)
    messages = [{"role": "user", "content": "hi"}]

    assert chat(messages, True) == "hello"
    chat(messages, False)

    path, key, body = sent[0]
    assert (path, key, body["model"], body["messages"]) == ("/chat/completions", "k", "deepseek-flash", messages)
    assert body["thinking"] == {"type": "disabled"}
    assert body["temperature"] > sent[1][2]["temperature"] == 0
    assert chat.usage == {"calls": 2, "hit": 20, "miss": 180, "output": 100}


def test_cost_uses_the_price_of_each_token_kind():
    usage = {"calls": 1, "hit": 1_000_000, "miss": 1_000_000, "output": 1_000_000}

    assert deepseek.cost(usage, "deepseek-flash", peak=False) == 0.003 + 0.15 + 0.6
    assert deepseek.cost(usage, "deepseek-v4-pro", peak=True) == 0.044 + 1.32 + 3.96


def test_balance_is_read_per_currency():
    def send(path, key, body):
        assert path == "/user/balance" and body is None
        return {"balance_infos": [{"currency": "USD", "total_balance": "4.99"}]}

    assert deepseek.Client("k", "deepseek-flash", send).balance() == {"USD": "4.99"}


def test_thinking_mode_is_requested_without_temperature():
    sent = []

    def send(path, key, body):
        sent.append(body)
        return {"choices": [{"message": {"content": "x"}}], "usage": {}}

    deepseek.Client("k", "deepseek-flash", send, thinking=True)([{"role": "user", "content": "hi"}], False)

    assert sent[0]["thinking"] == {"type": "enabled"} and "temperature" not in sent[0]
    # Reasoning counts towards the limit, so it needs much more room than the answer.
    assert sent[0]["max_tokens"] == deepseek.THINKING_MAX_TOKENS > deepseek.MAX_TOKENS
