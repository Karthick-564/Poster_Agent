"""Tests for Option 2 freehand designer (Ollama tool loop + VectorCraft check helper) without network or GPU."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from PIL import Image, ImageDraw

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
    im = Image.new("RGB", (round(canvas.width * canvas.export_scale), round(canvas.height * canvas.export_scale)), (20, 30, 60))
    draw = ImageDraw.Draw(im)
    for y in range(360, im.height, 80):
        draw.rectangle([80, y, im.width - 80, y + 32], fill=(55, 85, 130))
    im.save(png)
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

    # Too-small body/label text (<18pt) on a 1920pt story canvas should be rejected
    info_small = {
        "layers": [
            {
                "children": [
                    {"id": 0, "kind": "Image", "name": "bg_art", "bounds": {"x": 0, "y": 0, "width": 1080, "height": 1920}},
                    {"id": 1, "kind": "Image", "name": "logo", "bounds": {"x": 40, "y": 40, "width": 160, "height": 120}},
                    {"id": 2, "kind": "Type", "name": "title", "fill": "#ffffff", "size": 64,
                     "bounds": {"x": 60, "y": 240, "width": 800, "height": 90}},
                    {"id": 3, "kind": "Type", "name": "tiny_label", "fill": "#ffffff", "size": 14, "text": "SCAN TO REGISTER",
                     "bounds": {"x": 60, "y": 350, "width": 300, "height": 20}},
                ]
            }
        ]
    }
    res_small = _evaluate_render(png, svg, brief, brand, canvas, info_small, has_bg_art=True)
    assert not res_small["passed"]
    assert any("too small" in e for e in res_small["errors"])

    # Bottom-crammed layout (logo + all text compressed below y=950) should be rejected
    info_crammed = {
        "layers": [
            {
                "children": [
                    {"id": 0, "kind": "Image", "name": "bg_art", "bounds": {"x": 0, "y": 0, "width": 1080, "height": 1920}},
                    {"id": 1, "kind": "Image", "name": "logo", "bounds": {"x": 60, "y": 960, "width": 160, "height": 120}},
                    {"id": 2, "kind": "Type", "name": "t1", "fill": "#ffffff", "size": 64, "bounds": {"x": 60, "y": 1120, "width": 800, "height": 80}},
                    {"id": 3, "kind": "Type", "name": "t2", "fill": "#ffffff", "size": 28, "bounds": {"x": 60, "y": 1220, "width": 400, "height": 34}},
                    {"id": 4, "kind": "Type", "name": "t3", "fill": "#ffffff", "size": 28, "bounds": {"x": 60, "y": 1270, "width": 400, "height": 34}},
                    {"id": 5, "kind": "Type", "name": "t4", "fill": "#ffffff", "size": 28, "bounds": {"x": 60, "y": 1320, "width": 400, "height": 34}},
                ]
            }
        ]
    }
    res_crammed = _evaluate_render(png, svg, brief, brand, canvas, info_crammed, has_bg_art=True)
    assert not res_crammed["passed"]
    assert any("sits too low" in e for e in res_crammed["errors"])
    assert any("crammed into one zone" in e for e in res_crammed["errors"])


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


def test_parse_json_object_with_stray_braces_and_hex_rgb():
    import pytest
    from poster_agent.checks.pixels import hex_rgb
    from poster_agent.llm.base import parse_json_object

    parsed = parse_json_object('Note {ignore me} here: {"ok": true, "n": 2} trailing {junk}')
    assert parsed == {"ok": True, "n": 2}
    assert hex_rgb("#1e2842") == (30, 40, 66)
    with pytest.raises(ValueError):
        hex_rgb("Linear gradient")


def test_tokenharbor_stop_on_pass_and_turn_logging(tmp_path, monkeypatch):
    from poster_agent.llm.tokenharbor import TokenHarborLLM

    png = tmp_path / "p.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(png)
    calls = 0

    class FakeResp:
        is_success = True
        status_code = 200

        def json(self):
            return {
                "usage": {"prompt_tokens": 111, "completion_tokens": 22},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "c1", "function": {"name": "check_and_preview", "arguments": "{}"}}],
                        }
                    }
                ],
            }

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, headers=None, json=None):
            nonlocal calls
            calls += 1
            return FakeResp()

    monkeypatch.setenv("TOKENHARBOR_API_KEY", "test-key")
    monkeypatch.setattr("poster_agent.llm.tokenharbor.httpx.AsyncClient", FakeClient)
    llm = TokenHarborLLM(model="deepseek-v4.1-flash:free")

    async def handler(name: str, args: dict) -> ToolResult:
        return ToolResult(json.dumps({"passed": True, "errors": []}), images=[png])

    text, counts = asyncio.run(
        llm.tool_loop("SYS", "USER", TOOLS, handler, max_turns=5, stop_on_pass=True, log_path=tmp_path / "agent.log")
    )
    assert calls == 1
    assert counts == {"check_and_preview": 1}
    assert llm.total_prompt_tokens == 111
    assert llm.total_completion_tokens == 22
    assert len(llm.turn_logs) == 1 and llm.turn_logs[0]["check_errors"] == []


def test_freehand_writes_report_on_llm_error(tmp_path, monkeypatch):
    from poster_agent.freehand import make_poster_freehand_async
    from poster_agent.llm.base import LLMError

    class FailingLLM:
        name = "tokenharbor:deepseek-v4.1-flash:free"
        call_count = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        turn_logs = []
        time_cap_hit = False

        def generate_json(self, *a, **kw):
            return {}

        async def tool_loop(self, *a, **kw):
            raise LLMError("injected 429 error")

    class DummyVC:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def command(self, *a, **kw):
            return {}

    monkeypatch.setattr("poster_agent.freehand._pick_freehand_llm", lambda *a, **kw: FailingLLM())
    monkeypatch.setattr("poster_agent.freehand.VectorCraftSession", DummyVC)
    brand = load_brand("kct")
    brief = Brief(brand="kct", event_title="ROBOTICS DAY")
    res = asyncio.run(make_poster_freehand_async(brief, brand, {}, tmp_path, comfy=None, max_turns=4))
    assert not res.ok and not res.passed
    rep_path = tmp_path / "report.json"
    assert rep_path.exists()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert "LLMError: injected 429 error" in (rep.get("error") or "")
    assert "total_s" in rep["phase_times"]


def test_freehand_restores_best_snapshot_on_max_turns(tmp_path, monkeypatch):
    from poster_agent.freehand import make_poster_freehand_async

    opened_paths: list[str] = []

    class FakeLLM:
        name = "tokenharbor:deepseek-v4.1-flash:free"
        call_count = 2
        total_prompt_tokens = 200
        total_completion_tokens = 50
        turn_logs = [{"turn": 1, "wall_s": 0.5, "prompt_tokens": 100, "completion_tokens": 25, "tool_calls": ["check_and_preview"], "check_errors": ["err1"]}]
        time_cap_hit = False

        def generate_json(self, *a, **kw):
            return {}

        async def tool_loop(self, system, user, tools, handler, **kw):
            await handler("check_and_preview", {})
            await handler("check_and_preview", {})
            return "Reached max turns.", {"check_and_preview": 2}

    class FakeVC:
        def __init__(self, *a, **kw):
            self.active_round = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def command(self, cmd, **params):
            if cmd == "file.open":
                opened_paths.append(params["path"])
            return {}

        async def inspect(self):
            return {"layers": [{"children": []}]}

        async def export(self, path, **opts):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            if str(path).endswith(".png"):
                Image.new("RGB", (2160, 3840), (255, 255, 255)).save(path)
            else:
                Path(path).write_text("stub", encoding="utf-8")
            return {}

    eval_calls = 0

    def fake_eval(*a, **kw):
        nonlocal eval_calls
        eval_calls += 1
        if eval_calls == 1:
            return {"passed": False, "errors": ["only one error"], "warnings": [], "design_score": 0}
        return {"passed": False, "errors": ["err A", "err B", "err C"], "warnings": [], "design_score": 2}

    monkeypatch.setattr("poster_agent.freehand._pick_freehand_llm", lambda *a, **kw: FakeLLM())
    monkeypatch.setattr("poster_agent.freehand.VectorCraftSession", FakeVC)
    monkeypatch.setattr("poster_agent.freehand._evaluate_render", fake_eval)

    brand = load_brand("kct")
    brief = Brief(brand="kct", event_title="CULTURAL FEST")
    res = asyncio.run(make_poster_freehand_async(brief, brand, {}, tmp_path, comfy=None, max_turns=2))
    assert res.best_round == 1
    assert len(opened_paths) == 1 and opened_paths[0].endswith("snap_01.vectorcraft")


def test_tokenharbor_forced_checkpoint_after_mutating_turn(tmp_path, monkeypatch):
    from poster_agent.llm.tokenharbor import TokenHarborLLM

    png = tmp_path / "p.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(png)
    replies = [
        {
            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "placing items",
                    "tool_calls": [{"id": "c1", "function": {"name": "vc_batch", "arguments": '{"steps": []}'}}],
                }
            }],
        },
        {
            "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            "choices": [{"message": {"role": "assistant", "content": "Done."}}],
        },
    ]

    class FakeResp:
        is_success = True
        status_code = 200

        def __init__(self, payload):
            self._p = payload

        def json(self):
            return self._p

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, headers=None, json=None):
            return FakeResp(replies.pop(0))

    monkeypatch.setenv("TOKENHARBOR_API_KEY", "test-key")
    monkeypatch.setattr("poster_agent.llm.tokenharbor.httpx.AsyncClient", FakeClient)
    llm = TokenHarborLLM(model="deepseek-v4.1-flash:free")
    called: list[str] = []

    async def handler(name: str, args: dict) -> ToolResult:
        called.append(name)
        if name == "check_and_preview":
            return ToolResult(json.dumps({"passed": False, "errors": ["err x"]}), images=[png])
        return ToolResult('{"ok": true}')

    text, counts = asyncio.run(
        llm.tool_loop(
            "SYS", "USER", TOOLS, handler, max_turns=4,
            mutating_tools={"vc_batch"}, forced_checkpoint_tool="check_and_preview",
            log_path=tmp_path / "agent.log",
        )
    )
    assert called == ["vc_batch", "check_and_preview"]
    assert counts["check_and_preview"] == 1
    assert llm.turn_logs[0]["forced_checkpoint"] is True
    assert llm.turn_logs[0]["reasoning_chars"] == len("placing items")
    assert llm.turn_logs[0]["tool_arg_chars"] == len('{"steps": []}')


def test_freehand_v2_validation_keyed_logo_and_locked_ids(tmp_path):
    from poster_agent.freehand_v2 import (
        _keyed_white_logo,
        _locked_ids_in_call,
        _validate_concept,
        _validate_layout_plan,
    )

    brand = load_brand("kct")
    canvas = CanvasSpec.from_format("story", brand.safe_margin_pct)
    b = Brief(brand="kct", event_title="AARAMBH", meaning_hint="New beginnings in Sanskrit")
    assert all(k != "meaning_hint" for k, _ in b.required_fields())

    bad_concept = {
        "genre": "cultural_fest",
        "ground_tone": "dark",
        "palette_hexes": ["#1e2842", "#ffffff"],
        "background_art": {"description": "bright stage with letters AARAMBH", "subject": "lamp"},
    }
    c, errs = _validate_concept(bad_concept, brand, has_supplied_bg=False)
    assert c is None and any("forbidden" in e for e in errs)

    bad_lp = {"alignment_axis": "left", "title_to_body_ratio": 2.0, "zones": {"title": {"x": 5, "y": 5, "w": 90, "h": 20}}}
    lp, lerrs = _validate_layout_plan(bad_lp, canvas, None)
    assert lp is None and any("3.0" in e for e in lerrs)

    assert _locked_ids_in_call("vc_command", {"command": "edit.clear", "params": {"ids": [2]}}, {1, 2, 3}) == [2]
    assert _locked_ids_in_call("vc_batch", {"steps": [{"id": "object.move", "params": {"ids": [3]}}]}, {1, 2, 3}) == [3]

    rect_logo = Path("brands/kct/logos/rectangle.png")
    keyed = _keyed_white_logo(rect_logo, "#1e2942")
    assert keyed.exists()
    with Image.open(keyed) as kim:
        assert kim.mode == "RGBA"
        assert kim.getpixel((0, 0))[3] == 0  # corner plate keyed out to transparent
    assert Path("data/cache/logos/kct_white_keyed_preview.png").exists()


def test_premeasure_for_layout_and_stale_detection():
    from poster_agent.freehand_v2 import _check_stale_measurements, _fallback_layout_plan, _premeasure_for_layout

    brand = load_brand("kct")
    canvas = CanvasSpec.from_format("story", brand.safe_margin_pct)
    brief = Brief(brand="kct", event_title="VASANTOTSAV 2027", date="Saturday, 20 March 2027", cta="Register at www.kct.ac.in/v")
    lp = _fallback_layout_plan(canvas)
    fonts = _available_fonts_summary()
    pm = _premeasure_for_layout(brief, canvas, lp, {"type_voice": "Georgia Bold + Barlow Regular"}, fonts)
    assert pm["implied_sizes"]["body_pt"] >= 28.0
    assert pm["implied_sizes"]["label_min_pt"] >= 20.0
    assert any(it["field"] == "event_title" for it in pm["items"])

    # Simulate stale rendered size/width
    stale_info = {
        "layers": [{
            "children": [{
                "id": 10, "kind": "Type", "visible": True, "text": "VASANTOTSAV 2027",
                "font": "Georgia", "size": 90.0, "bounds": {"x": 60, "y": 300, "width": 500.0, "height": 110},
            }]
        }]
    }
    notes = _check_stale_measurements(stale_info, pm)
    assert len(notes) == 1 and "stale measurement" in notes[0]


def test_extract_person_from_group_and_content_roles():
    from PIL import Image
    from poster_agent.assets.person import extract_person_from_group
    from poster_agent.content_roles import build_list_with_markers_steps, classify_content_roles
    from poster_agent.ingest import Brief
    from poster_agent.spec import CanvasSpec

    class _MockVL:
        def generate_json(self, system, prompt, images=None, **kwargs):
            assert images and len(images) == 1
            return {"found": True, "bbox_norm": [250, 100, 500, 900], "reason": "second person from left"}

    im = Image.new("RGB", (1000, 800), (220, 220, 220))
    cropped, info = extract_person_from_group(im, _MockVL(), "second person from left")
    assert info["found"] is True
    assert info["bbox_norm"] == [250.0, 100.0, 500.0, 900.0]
    assert 250 <= cropped.width <= 320 and 640 <= cropped.height <= 740

    brief = Brief(
        brand="kct",
        event_title="Animal Welfare Forum",
        organizer="OSA",
        tagline="Love and care",
        subtitle="A long student-led initiative dedicated to protecting animals on campus and beyond.",
        theme_lines=["Rescue and care for stray animals", "Organize adoption drives & vaccination camps", "Volunteer with shelters & NGOs"],
        contact_lines=["Call: 93636 32214", "Teams: Animal Welfare Forum"],
    )
    cr = classify_content_roles(brief, CanvasSpec.from_format("story"))
    assert len(cr["groups"]) <= 3 and cr["footer"] is not None
    steps = build_list_with_markers_steps(x=60, y=1200, width=800, items=brief.theme_lines, item_gap=20.0)
    ys = [s["params"]["y"] for s in steps if s["id"] == "text.create"]
    assert len(ys) == 3 and ys[1] - ys[0] >= 48.0 and ys[2] - ys[1] >= 48.0


def test_speaker_photo_pipeline_and_typography_macros(tmp_path):
    from PIL import Image
    from poster_agent.assets.person import _parse_ordinal, detect_all_faces_sorted, process_speaker_photo
    from poster_agent.content_roles import (
        build_date_strip_steps,
        build_eyebrow_steps,
        build_speaker_card_steps,
        build_title_two_tone_steps,
        evaluate_content_role_checks,
    )

    assert _parse_ordinal("second from left", 3) == 2
    assert _parse_ordinal("4th from left", 5) == 4
    assert _parse_ordinal("last", 3) == 3

    # Mock VL that returns 3 faces unsorted, verify left-to-right sort + ordinal + resolution gate -> circle
    class _MockFaceVL:
        def generate_json(self, system, prompt, images=None, **kwargs):
            if "face box" in prompt.lower():
                return {"faces_norm": [[700, 100, 760, 170], [100, 100, 160, 170], [400, 100, 460, 170]]}
            return {"person": 2, "reason": "middle"}

    src = tmp_path / "group.png"
    im = Image.new("RGB", (500, 333), (200, 210, 220))
    im.save(src)
    faces, method = detect_all_faces_sorted(im, llm=_MockFaceVL())
    assert len(faces) == 3
    assert faces[0].x < faces[1].x < faces[2].x

    res = process_speaker_photo(
        src, tmp_path / "out", "grp",
        llm=_MockFaceVL(),
        selection={"method": "ordinal", "value": "second from left"},
        requested_treatment="cutout_bleed",
        run_dir=tmp_path / "run_ord",
    )
    assert res["chosen_person"] == 2
    assert res["photo_selection"] == "ordinal"
    assert res["upscale_ratio"] > 2.0
    assert res["treatment"] == "circle"
    assert Path(res["crop_preview"]).exists()
    assert Path(res["matte_preview"]).exists()
    assert (tmp_path / "run_ord" / "crop.png").exists()
    assert (tmp_path / "run_ord" / "matte.png").exists()
    assert (tmp_path / "run_ord" / "selection.json").exists()

    # Ambiguous multi-face with no selection -> guessed largest/most central face
    res_amb = process_speaker_photo(src, tmp_path / "out", "grp_amb", llm=_MockFaceVL(), run_dir=tmp_path / "run_amb")
    assert res_amb["photo_selection"] == "guessed"
    assert res_amb["chosen_person"] == 2
    assert json.loads((tmp_path / "run_amb" / "selection.json").read_text())["photo_selection"] == "guessed"

    # Override --person 3
    res_ovr = process_speaker_photo(src, tmp_path / "out", "grp_ovr", llm=_MockFaceVL(), person_override=3)
    assert res_ovr["chosen_person"] == 3
    assert res_ovr["photo_selection"] == "flag"
    assert "override" in res_ovr["reason"]

    # stack_text macro
    from poster_agent.content_roles import build_stack_text_steps
    st_steps = build_stack_text_steps(
        x=60, y=500, width=500,
        items=[{"text": "21 DEC 2024", "size": 44, "style": "Bold"}, {"text": "AV HALL", "size": 28, "style": "Regular"}],
    )
    st_ys = [s["params"]["y"] for s in st_steps if s["id"] == "text.create"]
    assert len(st_ys) == 2 and st_ys[1] - st_ys[0] >= 55.0

    # New 4 macros
    sc = build_speaker_card_steps(x=60, y=900, width=420, name="Dr. A. Rao", role="Keynote Speaker")
    assert any(s["id"] == "text.create" and s["params"]["size"] == 44.0 for s in sc)
    assert any(s["id"] == "draw_shape" and s["params"]["name"] == "rule_speaker" for s in sc)

    ds = build_date_strip_steps(x=60, y=700, width=600, date_text="21 DEC 2024", time_text="10:30 AM", venue_text="AV HALL")
    assert any(s["id"] == "draw_shape" and s["params"]["name"] == "bar_date_sep" for s in ds)

    eb = build_eyebrow_steps(x=60, y=240, width=600, text="Guest Lecture")
    assert eb[1]["params"]["tracking"] == 240

    tt = build_title_two_tone_steps(x=60, y=300, width=800, lines=["AI in", "Agriculture"])
    assert len([s for s in tt if s["id"] == "text.create"]) == 2

    # 5 new checks in evaluate_content_role_checks
    brief = Brief(brand="kct", event_title="AI in Agriculture", speakers=[{"name": "Dr. A. Rao", "role": "Keynote"}])
    canvas = CanvasSpec.from_format("story")
    bad_info = {
        "layers": [{
            "children": [
                {"id": 1, "kind": "Image", "name": "speaker_photo", "bounds": {"x": 650, "y": 900, "width": 350, "height": 400}},
                {"id": 2, "kind": "Type", "text": "AI in Agriculture", "font": "Barlow", "style": "Regular", "size": 32, "fill": "#1e2842", "bounds": {"x": 80, "y": 250, "width": 500, "height": 50}},
                {"id": 3, "kind": "Type", "text": "Dr. A. Rao", "font": "Barlow", "style": "Regular", "size": 32, "fill": "#1e2842", "bounds": {"x": 80, "y": 320, "width": 300, "height": 40}},
                {"id": 4, "kind": "Type", "text": "21 DEC 2024", "font": "Barlow", "style": "Regular", "size": 32, "fill": "#1e2842", "bounds": {"x": 660, "y": 920, "width": 300, "height": 40}},
                {"id": 5, "kind": "Shape", "name": "divider", "bounds": {"x": 80, "y": 364, "width": 300, "height": 3}},
            ]
        }]
    }
    chk = evaluate_content_role_checks(
        bad_info, brief, canvas,
        photo_preps=[{"asset": "speaker_photo", "upscale_ratio": 3.0, "matte_messy": False, "treatment": "cutout_bleed"}],
        matte_boxes=[{"x": 650, "y": 900, "w": 350, "h": 400, "name": "speaker_photo"}],
    )
    assert not chk["passed"]
    assert chk["checks"]["style_variety"]["passed"] is False
    assert chk["checks"]["speaker_adjacency"]["passed"] is False
    assert chk["checks"]["photo_quality_gate"]["passed"] is False
    assert chk["checks"]["no_text_over_matte"]["passed"] is False
    assert chk["checks"]["divider_clearance"]["passed"] is False


def test_zone_solver_spike_atomic_and_fallback(tmp_path):
    from poster_agent.zone_solver import render_wireframe, search_arrangements

    canvas = CanvasSpec.from_format("story")
    b = Brief(
        brand="kct",
        event_title="AI in Agriculture",
        organizer="Kumaraguru Institute of Agriculture",
        speakers=[{"name": "Ms G Preethi", "lines": ["Assistant Professor, AI & DS"]}],
        date="21 DEC 2024",
        venue="AV HALL",
    )
    feasible, infeasible = search_arrangements(b, canvas, has_art=False)
    assert len(feasible) >= 3
    top = feasible[0]
    # Zero zone overlaps
    for i, a in enumerate(top.zones):
        for c in top.zones[i + 1:]:
            assert a.rect.intersection_area(c.rect) == 0.0
    # Speaker name+role bundled in speaker_card zone
    sp_zones = [z for z in top.zones if z.kind == "speaker_card"]
    assert len(sp_zones) == 1 and "speaker_1_name" in sp_zones[0].fields and "speaker_1_role" in sp_zones[0].fields

    png = render_wireframe(top, canvas, tmp_path / "wf.png", title="Test")
    assert png.exists()

    # Deliberately long brief triggers fallback / infeasibility
    long_b = Brief(
        brand="kct",
        event_title="ULTRA LONG SYMPOSIUM ON DISTRIBUTED SYSTEMS AND GENERATIVE AI ARCHITECTURES",
        subtitle=" ".join(["Detailed engineering curriculum covering distributed consensus, fault tolerance, transformers, and systems design."] * 8),
        theme_lines=[" ".join(["Long module description"] * 6) for _ in range(8)],
        date="21 DEC 2024",
        venue="AUDITORIUM",
    )
    lf, li = search_arrangements(long_b, canvas, has_art=True)
    assert any(r.fallback_steps for r in (lf + li))
    assert any(r.infeasible_reason and "text too long" in r.infeasible_reason for r in li)
