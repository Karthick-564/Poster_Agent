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
