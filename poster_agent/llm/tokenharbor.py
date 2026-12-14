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
        self.call_count = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.last_usage: dict[str, Any] = {}
        self.turn_logs: list[dict[str, Any]] = []
        self.time_cap_hit = False

    def available(self) -> bool:
        return bool(optional_env(self.api_key_env))

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {env_value(self.api_key_env)}"}

    def generate_json(self, system: str, user: str, *, images: list[Path] | None = None,
                      temperature: float = 0.2, reasoning_effort: str | None = None) -> dict:
        user_content: Any = user
        if images:
            user_content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": _data_url(p)}} for p in images
            ]
        eff = reasoning_effort if reasoning_effort is not None else self.reasoning_effort
        body = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_content}],
        }
        if eff:
            if eff.lower() in ("none", "off", "disabled"):
                body["thinking"] = {"type": "disabled"}
                if self.provider_name != "nvidia":
                    body["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                body["reasoning"] = {"effort": eff}
        t0 = time.monotonic()
        last = ""
        for attempt in range(self.retries):
            try:
                r = httpx.post(self.api_url, headers=self._headers(), json=body, timeout=self.timeout)
            except httpx.HTTPError as e:
                last = f"network error: {type(e).__name__}"
            else:
                if r.is_success:
                    payload = r.json()
                    usage = payload.get("usage") or {}
                    ptok = int(usage.get("prompt_tokens") or 0)
                    ctok = int(usage.get("completion_tokens") or 0)
                    self.call_count += 1
                    self.total_prompt_tokens += ptok
                    self.total_completion_tokens += ctok
                    self.last_usage = {
                        "wall_s": round(time.monotonic() - t0, 3),
                        "prompt_tokens": ptok,
                        "completion_tokens": ctok,
                        "reasoning_effort": eff,
                    }
                    return parse_json_object(payload["choices"][0]["message"]["content"] or "")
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
        reasoning_effort: str | None = None,
        stop_on_pass: bool = False,
        deadline_monotonic: float | None = None,
        soft_deadline_monotonic: float | None = None,
        mutating_tools: set[str] | None = None,
        forced_checkpoint_tool: str | None = None,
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
        self.turn_logs = []
        self.time_cap_hit = False
        soft_deadline_sent = False
        eff = reasoning_effort if reasoning_effort is not None else self.reasoning_effort

        def log(event: dict[str, Any]) -> None:
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")

        if log_path is not None and log_path.exists():
            log_path.unlink()

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for turn in range(1, max_turns + 1):
                if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                    self.time_cap_hit = True
                    final_text = "Time cap reached."
                    break
                turn_t0 = time.monotonic()
                body = {
                    "model": self.model,
                    "temperature": temperature,
                    "messages": messages,
                    "tools": tools,
                }
                if eff:
                    if eff.lower() in ("none", "off", "disabled"):
                        body["thinking"] = {"type": "disabled"}
                        if self.provider_name != "nvidia":
                            body["chat_template_kwargs"] = {"enable_thinking": False}
                    else:
                        body["reasoning"] = {"effort": eff}
                data = None
                last = ""
                for attempt in range(self.retries + 1):
                    try:
                        r = await client.post(self.api_url, headers=self._headers(), json=body)
                        if r.is_success:
                            data = r.json()
                            break
                        last = f"HTTP {r.status_code}: {r.text[:400]}"
                        if r.status_code not in RETRY_STATUS:
                            break
                    except (httpx.HTTPError, ValueError, json.JSONDecodeError) as e:
                        last = f"network/json error: {type(e).__name__}: {str(e)[:140]}"
                    await asyncio.sleep(retry_delay(last) or 2 ** attempt * 2)
                if data is None:
                    raise LLMError(f"{self.name} failed on turn {turn}: {last}")

                usage = data.get("usage") or {}
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                self.call_count += 1
                self.total_prompt_tokens += ptok
                self.total_completion_tokens += ctok

                msg = (data.get("choices") or [{}])[0].get("message") or {}
                text = (msg.get("content") or "").strip()
                reasoning_text = msg.get("reasoning_content") or ""
                tcalls = msg.get("tool_calls") or []
                tool_arg_chars = sum(
                    len(raw) if isinstance(raw, str) else len(json.dumps(raw, ensure_ascii=False))
                    for raw in ((tc.get("function") or {}).get("arguments") or "" for tc in tcalls)
                )
                saved: dict[str, Any] = {"role": "assistant", "content": text}
                if tcalls:
                    saved["tool_calls"] = tcalls
                if msg.get("extra_content"):
                    saved["extra_content"] = msg["extra_content"]
                messages.append(saved)
                log({
                    "turn": turn,
                    "assistant": text[:500],
                    "thinking": reasoning_text[:600],
                    "tool_calls": [tc.get("function", {}).get("name") for tc in tcalls],
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                    "reasoning_tokens": rtok,
                    "reasoning_chars": len(reasoning_text),
                    "visible_chars": len(text),
                    "tool_arg_chars": tool_arg_chars,
                })

                if not tcalls:
                    self.turn_logs.append({
                        "turn": turn,
                        "wall_s": round(time.monotonic() - turn_t0, 3),
                        "prompt_tokens": ptok,
                        "completion_tokens": ctok,
                        "reasoning_tokens": rtok,
                        "reasoning_chars": len(reasoning_text),
                        "visible_chars": len(text),
                        "tool_arg_chars": tool_arg_chars,
                        "tool_calls": [],
                        "check_errors": [],
                        "forced_checkpoint": False,
                    })
                    if not text and turn < max_turns:
                        messages.append({"role": "user", "content": "Call a tool (e.g. vc_batch, fit_text, or check_and_preview) now."})
                        continue
                    final_text = text
                    break

                pending_images: list[Path] = []
                turn_tool_names: list[str] = []
                turn_check_errors: list[str] = []
                turn_passed = False
                forced_checkpoint = False
                forced_text = ""
                for idx, tc in enumerate(tcalls):
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    turn_tool_names.append(name)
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
                    if name == (forced_checkpoint_tool or "check_and_preview"):
                        try:
                            chk = json.loads(res.text)
                            turn_check_errors = list(chk.get("errors") or [])
                            turn_passed = bool(chk.get("passed"))
                        except Exception:
                            pass
                    log({"turn": turn, "tool": name, "args": args, "result": res.text[:800],
                         "images": [str(p) for p in res.images]})
                    messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": res.text})
                    pending_images.extend(res.images)

                chk_name = forced_checkpoint_tool or "check_and_preview"
                if (
                    forced_checkpoint_tool
                    and mutating_tools
                    and any(n in mutating_tools for n in turn_tool_names)
                    and chk_name not in turn_tool_names
                ):
                    forced_checkpoint = True
                    counts[chk_name] = counts.get(chk_name, 0) + 1
                    try:
                        fres = await handler(chk_name, {})
                    except Exception as e:
                        from .ollama_agent import ToolResult
                        fres = ToolResult(json.dumps({"error": f"{type(e).__name__}: {str(e)[:400]}"}))
                    forced_text = fres.text
                    try:
                        chk = json.loads(fres.text)
                        turn_check_errors = list(chk.get("errors") or [])
                        turn_passed = bool(chk.get("passed"))
                    except Exception:
                        pass
                    log({"turn": turn, "tool": chk_name, "args": {}, "forced": True, "result": fres.text[:800],
                         "images": [str(p) for p in fres.images]})
                    pending_images.extend(fres.images)

                self.turn_logs.append({
                    "turn": turn,
                    "wall_s": round(time.monotonic() - turn_t0, 3),
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                    "reasoning_tokens": rtok,
                    "reasoning_chars": len(reasoning_text),
                    "visible_chars": len(text),
                    "tool_arg_chars": tool_arg_chars,
                    "tool_calls": turn_tool_names,
                    "check_errors": turn_check_errors,
                    "forced_checkpoint": forced_checkpoint,
                })
                if stop_on_pass and turn_passed:
                    final_text = text or "Stopped on passing check_and_preview."
                    break

                soft_note = ""
                if (
                    soft_deadline_monotonic is not None
                    and not soft_deadline_sent
                    and time.monotonic() >= soft_deadline_monotonic
                ):
                    soft_deadline_sent = True
                    rem_s = max(1, int((deadline_monotonic - time.monotonic()) if deadline_monotonic else 60))
                    soft_note = f"\n\nTIME BUDGET NOTICE: {rem_s}s remaining — fix only the listed errors, then stop."

                if pending_images:
                    # Keep only the latest preview image in active visual history to keep turns fast.
                    for old in messages[2:]:
                        if old.get("role") == "user" and isinstance(old.get("content"), list):
                            old["content"] = [p for p in old["content"] if p.get("type") == "text"]
                    prompt_msg = (
                        "Here is the current rendered poster PNG. Inspect it visually against the check results "
                        "(hierarchy, logo clear space, margins, contrast, overlap, QR/cutouts, balance) and fix "
                        "any visual or check issues before finishing."
                    )
                    if forced_checkpoint and forced_text:
                        prompt_msg = f"Harness ran check_and_preview() automatically after your edits:\n{forced_text}\n\n" + prompt_msg
                    if soft_note:
                        prompt_msg += soft_note
                    messages.append({
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_msg},
                            {"type": "image_url", "image_url": {"url": _data_url(pending_images[-1])}},
                        ],
                    })
                elif soft_note:
                    messages.append({"role": "user", "content": soft_note.strip()})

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
