"""Tests for Option 2 freehand designer (Ollama tool loop + VectorCraft check helper) without network or GPU."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from PIL import Image

from poster_agent.freehand import (
    TOOLS,
    _available_fonts_summary,
    _brief_urls,
    _evaluate_render,
    _sample_creative_directions,
    _suggested_icons,
)
from poster_agent.ingest import Brief, scan_assets
from poster_agent.llm.ollama_agent import OllamaVisionLLM, ToolResult
from poster_agent.spec import AssetKind, CanvasSpec
from poster_agent.spec.brand import load_brand


def test_brief_urls_extracts_unique_urls():
    b = Brief(
        brand="kct",
        event_title="QUANTUM DAY",
        cta="Register at https://kct.ac.in/q)",
        contact_lines=["www.kct.ac.in/q", "https://kct.ac.in/q"],
    )
    assert _brief_urls(b) == ["https://kct.ac.in/q", "www.kct.ac.in/q"]


def test_ollama_tool_loop_handles_tool_calls_and_attaches_preview_image(tmp_path, monkeypatch):
    png = tmp_path / "preview.png"
    Image.new("RGB", (60, 100), (20, 30, 50)).save(png)
    requests: list[dict] = []
    replies = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "thinking": "long internal thought that should not bloat history",
                "tool_calls": [{"function": {"name": "check_and_preview", "arguments": {}}}],
            }
        },
        {"message": {"role": "assistant", "content": "Poster looks balanced and all checks pass."}},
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

        async def post(self, url, json=None):
            requests.append(json)
            return FakeResp(replies.pop(0))

    monkeypatch.setattr("poster_agent.llm.ollama_agent.free_comfy_gpu", lambda: True)
    monkeypatch.setattr("poster_agent.llm.ollama_agent.httpx.AsyncClient", FakeAsyncClient)

    llm = OllamaVisionLLM(base_url="http://localhost:11434/v1", model="qwen3-vl:32b-instruct-q4_K_M")

    async def handler(name: str, args: dict) -> ToolResult:
        return ToolResult('{"passed": true}', images=[png])

    text, counts = asyncio.run(
        llm.tool_loop("SYS", "USER", TOOLS, handler, max_turns=4, log_path=tmp_path / "agent.log")
    )
    assert text == "Poster looks balanced and all checks pass."
    assert counts == {"check_and_preview": 1}
    assert len(requests) == 2
    second_msgs = requests[1]["messages"]
    assert "thinking" not in second_msgs[2]
    assert second_msgs[3]["role"] == "tool" and second_msgs[3]["tool_name"] == "check_and_preview"
    assert second_msgs[4]["role"] == "user" and second_msgs[4]["images"]
    assert (tmp_path / "agent.log").exists()


def test_evaluate_render_reports_missing_logo_and_non_verbatim_text(tmp_path):
    brand = load_brand("_example")
    canvas = CanvasSpec.from_format("story", brand.safe_margin_pct)
    png = tmp_path / "poster.png"
    Image.new("RGB", (round(canvas.width * canvas.export_scale), round(canvas.height * canvas.export_scale)), (255, 255, 255)).save(png)
    svg = tmp_path / "poster.svg"
    svg.write_text('<svg><text>INVENTED TAGLINE</text></svg>', encoding="utf-8")
    brief = Brief(brand="_example", event_title="REAL EVENT 2026")
    info = {
        "layers": [
            {
                "children": [
                    {
                        "id": 1,
                        "kind": "Type",
                        "name": "title",
                        "fill": "#ffffff",
                        "size": 72,
                        "bounds": {"x": 60, "y": 100, "width": 500, "height": 90},
                    }
                ]
            }
        ]
    }
    res = _evaluate_render(png, svg, brief, brand, canvas, info, has_bg_art=True)
    assert not res["passed"]
    assert any("non-verbatim" in e for e in res["errors"])
    assert any("missing from SVG" in e for e in res["errors"])
    assert any("low contrast" in e for e in res["errors"])
    assert any("logo is missing" in e for e in res["errors"])


def test_evaluate_render_unescapes_svg_html_entities(tmp_path):
    brand = load_brand("_example")
    canvas = CanvasSpec.from_format("story", brand.safe_margin_pct)
    png = tmp_path / "poster.png"
    Image.new("RGB", (round(canvas.width * canvas.export_scale), round(canvas.height * canvas.export_scale)), (20, 30, 60)).save(png)
    svg = tmp_path / "poster.svg"
    svg.write_text('<svg><text>Physics &amp; CS</text><text>SCAN TO REGISTER</text></svg>', encoding="utf-8")
    brief = Brief(brand="_example", event_title="Physics & CS")
    info = {
        "layers": [
            {
                "children": [
                    {"id": 0, "kind": "Image", "name": "bg_art", "bounds": {"x": 0, "y": 0, "width": 1080, "height": 1920}},
                    {"id": 1, "kind": "Image", "name": "logo", "bounds": {"x": 40, "y": 40, "width": 160, "height": 120}},
                    {"id": 2, "kind": "Type", "name": "title", "fill": "#ffffff", "size": 64,
                     "bounds": {"x": 60, "y": 240, "width": 800, "height": 90}},
                ]
            }
        ]
    }
    res = _evaluate_render(png, svg, brief, brand, canvas, info, has_bg_art=True)
    assert res["passed"], res["errors"]


def test_scan_assets_recognizes_bg_prefix(tmp_path):
    bg = tmp_path / "bg__track_sunset.png"
    Image.new("RGB", (800, 1200), (15, 25, 45)).save(bg)
    cutout = tmp_path / "cutout__robot_arm.png"
    Image.new("RGBA", (600, 600), (0, 0, 0, 0)).save(cutout)
    hero = tmp_path / "hero__lamp.png"
    Image.new("RGBA", (600, 600), (0, 0, 0, 0)).save(hero)
    inv = scan_assets(tmp_path)
    assert inv["bg_track_sunset"].kind == AssetKind.background
    assert inv["bg_track_sunset"].warnings == []
    assert inv["cutout_robot_arm"].kind == AssetKind.generated_hero
    assert inv["cutout_robot_arm"].warnings == []
    assert inv["hero_lamp"].kind == AssetKind.generated_hero


def test_creative_directions_fonts_and_suggested_icons():
    seed1, opts1 = _sample_creative_directions(seed=42)
    seed2, opts2 = _sample_creative_directions(seed=42)
    assert seed1 == seed2 == 42
    assert opts1 == opts2 and len(opts1) == 3
    assert len({o["archetype"]["id"] for o in opts1}) == 3
    assert len({o["hero_motif"]["id"] for o in opts1}) == 3
    assert len({o["typography_voice"]["id"] for o in opts1}) == 3

    fonts = _available_fonts_summary()
    assert "Montserrat" in fonts and "ExtraBold" in fonts["Montserrat"]
    assert "Georgia" in fonts and "Bold" in fonts["Georgia"]

    b = Brief(brand="kct", event_title="SPORTS MEET", extra_lines=["ATHLETICS", "FOOTBALL"])
    icons = _suggested_icons(b)
    assert Path(icons["ATHLETICS"]).name == "timer.svg"
    assert Path(icons["FOOTBALL"]).name == "goal.svg"
    assert Path(icons["date"]).exists()
