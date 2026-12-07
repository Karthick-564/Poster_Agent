"""Ollama native /api/chat client for multimodal JSON calls and multi-turn tool loops (e.g. Qwen3-VL-32B)."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from PIL import Image

from .base import LLMError, parse_json_object
from .openai_vlm import _env, free_comfy_gpu, resolve_url

DEFAULT_MODEL = "qwen3-vl:32b-instruct-q4_K_M"
RETRY_STATUS = {429, 500, 502, 503, 504}


def _ollama_root(base_url: str | None = None) -> str:
    url = (base_url or resolve_url() or "").rstrip("/")
    if not url:
        raise LLMError("no Ollama endpoint: set VLM_URL (or COMFYUI_URL) in .env")
    return url[:-3] if url.endswith("/v1") else url


def _encode_image(path: Path, max_side: int = 1280) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class ToolResult:
    text: str
    images: list[Path] = field(default_factory=list)


ToolHandler = Callable[[str, dict[str, Any]], Awaitable[ToolResult]]


class OllamaVisionLLM:
    """Local Ollama VLM adapter implementing `generate_json`, `unload`, and async multimodal `tool_loop`."""

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 300.0,
                 retries: int = 2, num_ctx: int = 8192, num_predict: int = 4096):
        self.root = _ollama_root(base_url)
        self.model = model or _env("VLM_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self.retries = retries
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.name = f"ollama:{self.model}"

    def _post_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        last = ""
        for attempt in range(self.retries + 1):
            try:
                r = httpx.post(f"{self.root}/api/chat", json=body, timeout=self.timeout)
            except httpx.HTTPError as e:
                last = f"network error: {type(e).__name__}: {str(e)[:140]}"
            else:
                if r.is_success:
                    return r.json()
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in RETRY_STATUS:
                    break
            time.sleep(2 ** attempt)
        raise LLMError(f"{self.name} failed: {last}")

    def unload(self) -> None:
        """Ask Ollama to unload this model immediately so ComfyUI gets the full GPU VRAM."""
        try:
            httpx.post(f"{self.root}/api/chat", json={"model": self.model, "keep_alive": 0, "messages": []}, timeout=15.0)
        except httpx.HTTPError:
            pass

    def generate_json(self, system: str, user: str, *, images: list[Path] | None = None,
                      temperature: float = 0.2) -> dict[str, Any]:
        free_comfy_gpu()
        msg: dict[str, Any] = {"role": "user", "content": user}
        if images:
            msg["images"] = [_encode_image(p) for p in images]
        body = {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {"temperature": temperature, "num_ctx": self.num_ctx, "num_predict": self.num_predict},
            "messages": [{"role": "system", "content": system + "\n\nKeep reasoning under 100 words and reply with only one JSON object."}, msg],
        }
        data = self._post_chat(body)
        content = (data.get("message") or {}).get("content") or ""
        return parse_json_object(content)

    async def tool_loop(self, system: str, user: str, tools: list[dict[str, Any]], handler: ToolHandler, *,
                        images: list[Path] | None = None, max_turns: int = 20, temperature: float = 0.2,
                        log_path: Path | None = None) -> tuple[str, dict[str, int]]:
        """Run a multi-turn tool-calling session on Ollama `/api/chat`. Returns (final_text, tool_call_counts)."""
        free_comfy_gpu()
        first_msg: dict[str, Any] = {"role": "user", "content": user}
        if images:
            first_msg["images"] = [_encode_image(p) for p in images]
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}, first_msg]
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
                    "stream": False,
                    "think": False,
                    "keep_alive": "10m",
                    "options": {"temperature": temperature, "num_ctx": self.num_ctx, "num_predict": self.num_predict},
                    "messages": messages,
                    "tools": tools,
                }
                data = None
                last = ""
                for attempt in range(self.retries + 1):
                    try:
                        r = await client.post(f"{self.root}/api/chat", json=body)
                    except httpx.HTTPError as e:
                        last = f"network error: {type(e).__name__}: {str(e)[:140]}"
                    else:
                        if r.is_success:
                            data = r.json()
                            break
                        last = f"HTTP {r.status_code}: {r.text[:300]}"
                        if r.status_code not in RETRY_STATUS:
                            break
                    await asyncio.sleep(2 ** attempt)
                if data is None:
                    raise LLMError(f"{self.name} failed on turn {turn}: {last}")

                msg = data.get("message") or {}
                text = (msg.get("content") or "").strip()
                tcalls = msg.get("tool_calls") or []
                # Keep assistant history compact (omit verbose reasoning traces so context stays within num_ctx).
                saved: dict[str, Any] = {"role": "assistant", "content": text}
                if tcalls:
                    saved["tool_calls"] = tcalls
                messages.append(saved)
                log({"turn": turn, "assistant": text[:500], "thinking": (msg.get("thinking") or "")[:600],
                     "tool_calls": [tc.get("function", {}).get("name") for tc in tcalls]})

                if not tcalls:
                    if not text and turn < max_turns:
                        messages.append({"role": "user", "content": "Keep your thinking under 150 words and immediately call a tool (e.g. vc_batch or fit_text) now."})
                        continue
                    final_text = text
                    break

                pending_images: list[Path] = []
                for tc in tcalls:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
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
                        res = ToolResult(json.dumps({"error": f"{type(e).__name__}: {str(e)[:400]}"}))
                    log({"turn": turn, "tool": name, "args": args, "result": res.text[:800],
                         "images": [str(p) for p in res.images]})
                    messages.append({"role": "tool", "tool_name": name, "content": res.text})
                    pending_images.extend(res.images)

                if pending_images:
                    # Keep only the latest preview image in active visual history to avoid filling context with old PNGs.
                    for old in messages[2:-2]:
                        old.pop("images", None)
                    messages.append({
                        "role": "user",
                        "content": "Here is the current rendered poster PNG from your document. Inspect it visually against the "
                                   "check results above (hierarchy, margins, contrast, overlap, dead space, logo) and either fix "
                                   "remaining issues or finish if everything looks good and passes.",
                        "images": [_encode_image(pending_images[-1])],
                    })
                # Keep history compact only when long, preserving a summary of trimmed tool calls so the model remembers created IDs.
                if len(messages) > 24:
                    old_calls = [
                        f"{m.get('tool_name')}: {m.get('content', '')[:120]}"
                        for m in messages[2:-12] if m.get("role") == "tool"
                    ]
                    summary = {"role": "user", "content": "EARLIER ACTIONS SUMMARY (already in document — do NOT recreate them):\n" + "\n".join(old_calls[-12:])}
                    messages = messages[:2] + [summary] + messages[-12:]
            else:
                final_text = "Reached max turns."
        return final_text, counts
