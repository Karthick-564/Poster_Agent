import asyncio
import json
import sys

import pytest
from PIL import Image

from poster_agent.freehand_v3 import planner
from poster_agent.freehand_v3.design import Design, layout
from poster_agent.freehand_v3.render import render, steps_for
from poster_agent.ingest.brief import Brief


@pytest.fixture
def brief():
    return Brief(brand="_example", event_title="Form and Light", format="square", date="7 June")


@pytest.fixture
def raw():
    return dict(concept="Light", logo="center", base="#101629", opacity=90,
                fades=[["top", .5, .8, "#080808"]], rules=[[52, 465, 940, 2, "#FFFFFF"]],
                lines=[["event_title", 55, 210, 960, 80, "sans", "#FFFFFF", "l", 1],
                       ["event_title", 55, 321, 960, 80, "sans", "#FFFFFF", "l", 0],
                       ["date", 54, 540, 950, 54, "mono", "#FAFAFA", "r", 0]])


@pytest.fixture
def logo(tmp_path):
    path = tmp_path/"mark.png"
    Image.new("RGB", (200, 50), "white").save(path)
    return path


def test_words_and_layer_order(raw, brief, logo):
    design = Design(**raw)
    lines = layout(brief, design)
    assert [r["params"]["text"] for r in lines] == ["Form", "and Light", "7 June"]
    steps = steps_for(design, 1080, lines, logo)
    ids = [step["id"] for step in steps]
    assert ids.index("paint.setFill") < ids.index("file.place") < ids.index("text.create")
    assert steps[ids.index("file.place")]["params"]["rect"][1] == 30


@pytest.mark.parametrize("i,value", [(0, "made_up"), (1, 1), (2, 30), (2, 315),
                                     (3, 1), (4, 5), (5, "unknown"), (6, "red"),
                                     (7, "center"), (8, 100), (8, 0)])
def test_invalid_lines(raw, brief, i, value):
    raw["lines"][0][i] = value
    with pytest.raises(ValueError):
        layout(brief, Design(**raw))


def test_no_omissions_or_arbitrary_commands(raw, brief):
    raw["lines"].pop()
    with pytest.raises(ValueError, match="Unplaced"):
        layout(brief, Design(**raw))
    with pytest.raises(ValueError):
        Design(**raw, command="file.open")


def test_rule_collisions_and_subject_size(raw, brief, logo):
    raw["rules"][0][1] = 225
    with pytest.raises(ValueError, match="overlaps"):
        layout(brief, Design(**raw))
    with pytest.raises(ValueError, match="Subject"):
        steps_for(Design(**raw, subject=[900, 500]), 1080, [], logo, subject=logo)


def test_panorama_preserves_width_and_fades_only_the_edges(raw, logo):
    design = Design(**raw, panorama=[220, 40])
    steps = steps_for(design, 1080, [], logo, art=logo)
    assert steps[1]["params"]["rect"] == [0, 220, 1080, 270]
    gradient = next(s["params"]["gradient"] for s in steps if s["id"] == "paint.setFill")
    assert [s["opacity"] for s in gradient["stops"]] == [1, 0, 0, 1]
    with pytest.raises(ValueError, match="Panorama"):
        steps_for(design, 1080, [], logo)
    with pytest.raises(ValueError, match="Panorama"):
        steps_for(Design(**raw, panorama=[90, 25]), 1080, [], logo, art=logo)


@pytest.mark.parametrize("status,slots", [(429, 2), (500, 1), (401, 1)])
def test_key_order(monkeypatch, brief, status, slots):
    seen = []

    def fake(self, *args, **kwargs):
        seen.append(self.api_key_env)
        raise planner.LLMError(f"provider failed: HTTP {status}: unavailable")

    monkeypatch.setattr(planner.TokenHarborLLM, "generate_json", fake)
    with pytest.raises(planner.LLMError):
        planner.deepseek(brief, [])
    assert seen == ["TOKENHARBOR_API_KEY", "TOKENHARBOR_API_KEY2"][:slots]


def test_automatic_repair(tmp_path, monkeypatch, brief, raw, logo):
    from poster_agent.freehand_v3 import __main__ as cli
    calls = []
    source = tmp_path/"brief.json"
    source.write_text(brief.model_dump_json())

    def fake(brief, images, feedback=None, director=False):
        calls.append((images, feedback))
        if director:
            return {"prompt": "crystal"}, {}
        if len(calls) == 2:
            return dict(raw, lines=raw["lines"][:-1]), {}
        return raw, {}

    async def finish(brief, design, out, logo, art, subject):
        assert art.exists() and not subject
        return out

    monkeypatch.setattr(cli, "deepseek", fake)
    monkeypatch.setattr(cli, "generate", lambda *args: args[-1].write_bytes(logo.read_bytes()))
    monkeypatch.setattr(cli, "render", finish)
    monkeypatch.setattr(sys, "argv", ["v3", str(source), str(tmp_path/"draft"),
                                     "--deepseek", "--logo", str(logo), "--generate-at", "test",
                                     "--repairs", "1"])
    cli.main()
    assert calls[0] == ([], None)
    assert calls[1][0] == [tmp_path/"draft.art.png"]
    assert "Unplaced" in calls[2][1]["feedback"]
    assert json.loads((tmp_path/"draft.attempt-1.json").read_bytes())["plan"] == raw


def test_run_poster_contract_from_folder(tmp_path, monkeypatch, brief, logo, capsys):
    import run_poster

    (tmp_path / "brief.yaml").write_text(brief.model_dump_json(), encoding="utf8")
    out = tmp_path / "draft"
    monkeypatch.setattr(sys, "argv", ["run_poster.py", "--freehand-v3", str(tmp_path),
                                     str(out), "--contract", "--logo", str(logo)])
    run_poster.main()
    output = capsys.readouterr().out
    assert output.startswith(planner.PROMPT)
    assert json.loads(output[len(planner.PROMPT):]) == planner.request(brief)
    assert not out.exists()


@pytest.mark.slow
def test_editable_round_trip(tmp_path, brief, raw, logo):
    path = asyncio.run(render(brief, Design(**raw), tmp_path/"draft", logo))
    assert path.exists() and path.with_suffix(".vectorcraft").exists()


def test_disconnect_reuses_key_and_normalizes_image(monkeypatch, brief, tmp_path, raw):
    seen = []
    photo = tmp_path/"source.jpg"
    Image.new("RGB", (900, 1800), "blue").save(photo)

    def fake(self, system, user, *, images, temperature):
        seen.append(self.api_key_env)
        with Image.open(images[0]) as preview:
            assert preview.format == "PNG" and max(preview.size) == 675
        if len(seen) == 1:
            raise planner.LLMError("provider failed: network error: RemoteProtocolError")
        return raw

    monkeypatch.setattr(planner.TokenHarborLLM, "generate_json", fake)
    result, stats = planner.deepseek(brief, [photo])
    assert seen == ["TOKENHARBOR_API_KEY"] * 2
    assert result == raw and stats["network_retries"] == 1

@pytest.mark.parametrize("creative", [False, True])
def test_direct_yaml_generation(tmp_path, monkeypatch, brief, logo, creative):
    import yaml
    from poster_agent.freehand_v3 import direct
    from poster_agent.freehand_v3.__main__ import main

    (tmp_path / "brief.yaml").write_text(yaml.safe_dump(brief.model_dump(mode="json")))
    out = tmp_path / "draft"
    calls = []

    class Planner:
        def generate_json(self, instruction, user, **kwargs):
            data = json.loads(user)
            assert data["canvas"] == [1080, 1080]
            calls.append(instruction)
            if len(calls) == 1:
                if creative:
                    assert "exactly three" in instruction
                    return dict(concepts=[dict(direction=x, prompt=x) for x in
                                          ("pond", "sunlit campus", "library")],
                                selected=1, reason="Fits the audience")
                return {"prompt": "sunlit campus"}
            assert "matte print colors" in instruction
            assert "Independently choose" in instruction
            assert "Optional styling" in instruction
            assert "condensedBold" in instruction
            assert "phone" not in instruction
            assert Image.open(kwargs["images"][0]).size == (675, 675)
            if creative:
                assert "foreground_z" in instruction
                assert data["art_palette"]["anchor"] == "#000000"
                if len(calls) == 3:
                    assert "placement" in data
                    assert len(kwargs["images"]) == 1
            return dict(base="#111111", subjects=[], opacity=100, logo=[30, 30, 300], lines=[
                [key, 0, 30, 250 + i*80, 900, 40, "sans", "#FFFFFF", "left"]
                for i, key in enumerate(data["fields"])
            ])

    def generate(prompt, seed, height, server, path):
        assert prompt == "sunlit campus"
        Image.new("RGB", (height, height)).save(path)

    class Session:
        def __init__(self, paths):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def command(self, *args, **kwargs):
            pass

        async def batch(self, steps):
            self.has_text = any(step["id"] == "text.create" for step in steps)

        async def export(self, path):
            if path.suffix == ".png":
                Image.new("RGB", (1080, 1080), "white" if self.has_text else "black").save(path)
            else:
                path.touch()

    monkeypatch.setattr(direct, "with_deepseek", lambda submit: (submit(Planner()), {}))
    monkeypatch.setattr(direct, "generate", generate)
    monkeypatch.setattr(direct, "VectorCraftSession", Session)
    main([str(tmp_path), str(out), "--direct", "--logo", str(logo),
          "--deepseek", "--generate-at", "mock", *(["--creative"] if creative else [])])
    assert len(calls) == (3 if creative else 2)
    if creative:
        assert json.loads((out / "selection.json").read_bytes())["selected"] == "first"
        for name in ("first", "revision"):
            assert (out / name / "poster.vectorcraft").exists()
    assert (out / "poster.vectorcraft").exists()
    assert all(row["contrast_p05"] == 21 for row in json.loads((out / "typography.json").read_bytes()))


def test_direct_styled_layers_keep_copy_order(logo):
    from argparse import Namespace
    from poster_agent.freehand_v3.direct import commands

    args = Namespace(logo=logo, logo_aspect=None, art=logo, photo=[logo], qr=None, subject=None)
    pivot = [170, 100]
    plan = dict(
        base="#FFFFFF", opacity=0, logo=[10, 20, 100],
        photos=[dict(source=1, box=[0, 400, 500, 200], radius=20)],
        rectangles=[[40, 60, 260, 80, "#123456",
                     dict(radius=40, z=40, angle=5, pivot=pivot, shadow=[0, 4, 5, 40, "#111111"])]],
        lines=[
            ["title", 1, 50, 70, 240, 48, "bold", "#FFFFFF", "center",
             dict(z=41, tracking=150, angle=5, pivot=pivot)],
            ["title", 0, 20, 155, 420, 60, "bold", "#102030", "left"],
        ],
    )
    steps, rows = commands(args, (500, 600), {"title": "Team recruitment"}, plan)
    assert [r["text"] for r in rows] == ["Team", "recruitment"]
    assert [s["params"]["text"] for s in steps if s["id"] == "text.create"] == ["recruitment", "Team"]
    assert [s["params"]["origin"] for s in steps if s["id"] == "object.rotate"] == [pivot, pivot]
    assert any(s["id"] == "object.clippingMask.make" for s in steps)
    assert any(s["id"] == "effect.apply" for s in steps)
    assert any(s["params"].get("tracking") == 150 for s in steps)
    plan["photos"][0]["source"] = 2
    with pytest.raises(ValueError, match="photo source"):
        commands(args, (500, 600), {"title": "Team recruitment"}, plan)


def test_readability_uses_fitted_size_and_local_background(tmp_path):
    from poster_agent.freehand_v3.typography import audit

    base = Image.new("RGB", (720, 80), "white")
    base.paste("#777777", (360, 0, 720, 80))
    base.save(tmp_path / "background.png")
    base.paste("black", (10, 10, 60, 30))
    base.paste("#888888", (400, 10, 460, 30))
    base.save(tmp_path / "poster.png")
    rows = [
        dict(field="small", size=16, requested=36, ink=[10, 10, 60, 30]),
        dict(field="faint", size=32, requested=32, ink=[400, 10, 460, 30]),
        dict(field="hidden", size=32, requested=32, ink=[200, 10, 300, 30]),
    ]
    plan = {"lines": [[None]*7+[color] for color in ("#000000", "#888888", "#FFFFFF")]}
    report = audit(plan, rows, tmp_path / "background.png", tmp_path / "poster.png")
    assert report[0]["phone_px"] == 8
    assert report[0]["contrast_p05"] == 21
    assert [r["issues"] for r in report] == [
        ["too small"], ["low contrast"], ["no visible ink detected"]
    ]


@pytest.mark.parametrize("fields, expected", [
    ({"event": "Faculty-development program", "body": "Applications"}, "workshop/talk"),
    ({"title": "ONAM", "cta": "Registration deadline"}, "festival/wishes"),
    ({"event": "INAUGURATION OF", "title": "QUORUM"}, "launch/inauguration"),
    ({"title": "Trace"}, "event"),
])
def test_local_category(fields, expected):
    from poster_agent.freehand_v3.knowledge import category
    assert category({"fields": fields}) == expected


def test_direct_local_knowledge(tmp_path, logo, capsys):
    from poster_agent.freehand_v3.__main__ import main
    from poster_agent.freehand_v3.direct import ART, LAYOUT
    from poster_agent.freehand_v3.knowledge import guide
    data = {"canvas": [1080, 1920], "fields": {"title": "Onam"}}
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(data))
    args = [str(path), str(tmp_path / "draft"), "--direct", "--logo", str(logo), "--contract"]
    layout = LAYOUT.replace("ASSETS", "")
    main(args)
    assert capsys.readouterr().out == f"{ART} {layout} {json.dumps(data, indent=2)}\n"
    main(args + ["--knowledge"])
    art, plan = guide(data, ART, layout)
    result = capsys.readouterr().out
    assert result == f"{art} {plan} {json.dumps(data, indent=2)}\n"
    assert result.count("festival/wishes") == 2
    assert ".jpg" not in result and "workshop/talk" not in result


def test_spatial_measurements():
    from poster_agent.freehand_v3.spatial import measurements
    rows = [dict(field="title", ink=[20, 20, 400, 120]),
            dict(field="sub", ink=[20, 260, 400, 300]),
            dict(field="body", ink=[20, 290, 400, 350])]
    plan = dict(subjects=[[450, 400, 800, 600]], rectangles=[[20, 360, 500, 120, "#ffffff"]])
    report = measurements(plan, rows, (1080, 1920))
    assert report["review"] == ["rectangle 0 within 16px of or covering subject 0",
                                "lines 1 and 2 overlap", "140px below title before next text group"]
    assert measurements(dict(subjects=[]), rows[:1], (1080, 1920))["review"] == []


def test_spatial_calls(tmp_path, logo, monkeypatch):
    from poster_agent.freehand_v3 import direct
    from poster_agent.freehand_v3.__main__ import main
    from poster_agent.freehand_v3.spatial import FIRST, SECOND

    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps(dict(canvas=[1080, 1920], fields={"title": "Example"})))
    copy = tmp_path / "copy.json"
    copy.write_text(json.dumps({"title": "Private copy"}))
    calls = []

    class StopBeforeRender(Exception):
        pass

    def submit(llm, instruction, data, images):
        calls.append(instruction)
        assert images == [logo]
        if len(calls) == 2:
            assert "Private copy" not in json.dumps(data)
            assert len(data["placement"]["ink"]) == 1
            raise StopBeforeRender
        return dict(subjects=[], lines=[["title", 0, 0, 20, 900, 48, "sans", "#ffffff", "left"]]), {}

    monkeypatch.setattr(direct, "with_deepseek", lambda fn: fn(None))
    monkeypatch.setattr(direct, "visual_request", submit)
    with pytest.raises(StopBeforeRender):
        main([str(brief), str(tmp_path / "out"), "--logo", str(logo), "--direct",
              "--spatial", "--copy", str(copy), "--deepseek", "--art", str(logo)])
    assert calls[0].endswith(FIRST) and calls[1] == calls[0] + SECOND
