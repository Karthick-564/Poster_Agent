"""Token Harbor adapter (OpenAI-compatible chat API) supporting JSON generation, vision inputs, and multi-turn tool loops."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from .base import LLMError, env_value, optional_env, parse_json_object, retry_delay
from .openai_vlm import _data_url

API = "https://tokenharbor.ai/v1/chat/completions"
DEFAULT_MODEL = "deepseek-v4.1-flash:free"
RETRY_STATUS = {429, 500, 502, 503, 504}


class TokenHarborLLM:
    def __init__(
        self,
        model: str | None = None,
        timeout: float = 120.0,
        retries: int = 3,
        *,
        api_url: str = API,
        api_key_env: str = "TOKENHARBOR_API_KEY",
        provider_name: str = "tokenharbor",
        default_model: str = DEFAULT_MODEL,
        model_env: str = "TOKENHARBOR_MODEL",
        reasoning_effort: str | None = None,
    ):
        chosen = model or optional_env(model_env, default_model)
        self.model = chosen
        self.timeout = timeout
        self.retries = retries
        self.api_url = api_url
        self.api_key_env = api_key_env
        self.provider_name = provider_name
        self.reasoning_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else (optional_env("TOKENHARBOR_REASONING", "low") if provider_name == "tokenharbor" else None)
        )
        self.name = f"{provider_name}:{chosen}"

    def available(self) -> bool:
        return bool(optional_env(self.api_key_env))

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {env_value(self.api_key_env)}"}

    def generate_json(self, system: str, user: str, *, images: list[Path] | None = None,
                      temperature: float = 0.2) -> dict:
        user_content: Any = user
        if images:
            user_content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": _data_url(p)}} for p in images
            ]
        body = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_content}],
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        last = ""
        for attempt in range(self.retries):
            try:
                r = httpx.post(self.api_url, headers=self._headers(), json=body, timeout=self.timeout)
            except httpx.HTTPError as e:
                last = f"network error: {type(e).__name__}"
            else:
                if r.is_success:
                    return parse_json_object(r.json()["choices"][0]["message"]["content"] or "")
                last = f"HTTP {r.status_code}: {r.text[:700]}"
                if r.status_code not in RETRY_STATUS:
                    break
            time.sleep(retry_delay(last) or 2 ** attempt * 2)
        raise LLMError(f"{self.name} failed: {last}")

    async def tool_loop(
        self,
        system: str,
        user: str,
        tools: list[dict[str, Any]],
        handler: Callable[[str, dict[str, Any]], Awaitable[Any]],
        *,
        images: list[Path] | None = None,
        max_turns: int = 18,
        temperature: float = 0.2,
        log_path: Path | None = None,
    ) -> tuple[str, dict[str, int]]:
        """Run a multi-turn OpenAI-compatible multimodal tool-calling loop."""
        first_content: Any = user
        if images:
            first_content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": _data_url(p)}} for p in images
            ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": first_content},
        ]
        counts: dict[str, int] = {}
        final_text = ""

        def log(event: dict[str, Any]) -> None:
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")

        if log_path is not None and log_path.exists():
            log_path.unlink()

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for turn in range(1, max_turns + 1):
                body = {
                    "model": self.model,
                    "temperature": temperature,
                    "messages": messages,
                    "tools": tools,
                }
                if self.reasoning_effort:
                    body["reasoning"] = {"effort": self.reasoning_effort}
                data = None
                last = ""
                for attempt in range(self.retries + 1):
                    try:
                        r = await client.post(self.api_url, headers=self._headers(), json=body)
                    except httpx.HTTPError as e:
                        last = f"network error: {type(e).__name__}: {str(e)[:140]}"
                    else:
                        if r.is_success:
                            data = r.json()
                            break
                        last = f"HTTP {r.status_code}: {r.text[:400]}"
                        if r.status_code not in RETRY_STATUS:
                            break
                    await asyncio.sleep(retry_delay(last) or 2 ** attempt * 2)
                if data is None:
                    raise LLMError(f"{self.name} failed on turn {turn}: {last}")

                msg = (data.get("choices") or [{}])[0].get("message") or {}
                text = (msg.get("content") or "").strip()
                tcalls = msg.get("tool_calls") or []
                saved: dict[str, Any] = {"role": "assistant", "content": text}
                if tcalls:
                    saved["tool_calls"] = tcalls
                if msg.get("extra_content"):
                    saved["extra_content"] = msg["extra_content"]
                messages.append(saved)
                log({
                    "turn": turn,
                    "assistant": text[:500],
                    "thinking": (msg.get("reasoning_content") or "")[:600],
                    "tool_calls": [tc.get("function", {}).get("name") for tc in tcalls],
                })

                if not tcalls:
                    if not text and turn < max_turns:
                        messages.append({"role": "user", "content": "Call a tool (e.g. vc_batch, fit_text, or check_and_preview) now."})
                        continue
                    final_text = text
                    break

                pending_images: list[Path] = []
                for idx, tc in enumerate(tcalls):
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    call_id = str(tc.get("id") or f"call_{turn}_{idx}")
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    counts[name] = counts.get(name, 0) + 1
                    try:
                        res = await handler(name, args)
                    except Exception as e:
                        from .ollama_agent import ToolResult
                        res = ToolResult(json.dumps({"error": f"{type(e).__name__}: {str(e)[:400]}"}))
                    log({"turn": turn, "tool": name, "args": args, "result": res.text[:800],
                         "images": [str(p) for p in res.images]})
                    messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": res.text})
                    pending_images.extend(res.images)

                if pending_images:
                    # Keep only the latest preview image in active visual history to keep turns fast.
                    for old in messages[2:]:
                        if old.get("role") == "user" and isinstance(old.get("content"), list):
                            old["content"] = [p for p in old["content"] if p.get("type") == "text"]
                    messages.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Here is the current rendered poster PNG. Inspect it visually against the check results "
                                        "(hierarchy, logo clear space, margins, contrast, overlap, QR/cutouts, balance) and fix "
                                        "any visual or check issues before finishing.",
                            },
                            {"type": "image_url", "image_url": {"url": _data_url(pending_images[-1])}},
                        ],
                    })

                if len(messages) > 28:
                    cut = len(messages) - 14
                    # Never split an assistant tool_calls turn from its tool results (required by Gemini).
                    while cut > 2 and messages[cut].get("role") != "assistant":
                        cut -= 1
                    if cut > 2:
                        old_calls = [
                            f"{m.get('name') or 'tool'}: {m.get('content', '')[:120]}"
                            for m in messages[2:cut] if m.get("role") == "tool"
                        ]
                        summary = {"role": "user", "content": "EARLIER ACTIONS SUMMARY (already in document — do NOT recreate):\n" + "\n".join(old_calls[-12:])}
                        messages = messages[:2] + [summary] + messages[cut:]
            else:
                final_text = "Reached max turns."
        return final_text, counts
