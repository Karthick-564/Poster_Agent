import asyncio
from pathlib import Path

import httpx
from PIL import Image

from poster_agent.freehand import TOOLS
from poster_agent.llm import TokenHarborLLM
from poster_agent.llm.ollama_agent import ToolResult


def test_tokenharbor_sends_openai_compatible_request(monkeypatch):
    calls = []

    def fake_post(url, *, headers, json, timeout):
        calls.append((url, headers, json, timeout))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"format": "story"}'}}]})

    monkeypatch.setenv("TOKENHARBOR_API_KEY", "thk_live_test")
    monkeypatch.setattr("poster_agent.llm.tokenharbor.httpx.post", fake_post)

    out = TokenHarborLLM(model="deepseek-v4.1-flash:free").generate_json("SYS", "USR")
    assert out == {"format": "story"}
    url, headers, body, _ = calls[0]
    assert url == "https://tokenharbor.ai/v1/chat/completions"
    assert headers["Authorization"] == "Bearer thk_live_test"
    assert body["model"] == "deepseek-v4.1-flash:free"
    assert body["response_format"] == {"type": "json_object"}


def test_tokenharbor_tool_loop_handles_tool_calls_and_attaches_preview_image(tmp_path, monkeypatch):
    png = tmp_path / "preview.png"
    Image.new("RGB", (60, 100), (20, 30, 50)).save(png)
    requests: list[dict] = []
    replies = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "thinking that stays out of history",
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "check_and_preview", "arguments": "{}"}}
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"role": "assistant", "content": "Done and passed."}}]},
    ]

    class FakeResp:
        is_success = True
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    class FakeAsyncClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, headers=None, json=None):
            requests.append(json)
            return FakeResp(replies.pop(0))

    monkeypatch.setenv("TOKENHARBOR_API_KEY", "thk_live_test")
    monkeypatch.setattr("poster_agent.llm.tokenharbor.httpx.AsyncClient", FakeAsyncClient)

    llm = TokenHarborLLM(model="deepseek-v4.1-flash:free")

    async def handler(name: str, args: dict) -> ToolResult:
        return ToolResult('{"passed": true}', images=[png])

    text, counts = asyncio.run(
        llm.tool_loop("SYS", "USER", TOOLS, handler, max_turns=4, log_path=tmp_path / "agent.log")
    )
    assert text == "Done and passed."
    assert counts == {"check_and_preview": 1}
    second_msgs = requests[1]["messages"]
    assert "reasoning_content" not in second_msgs[2]
    assert second_msgs[3]["role"] == "tool" and second_msgs[3]["tool_call_id"] == "call_1"
    assert second_msgs[4]["role"] == "user" and second_msgs[4]["content"][1]["type"] == "image_url"
