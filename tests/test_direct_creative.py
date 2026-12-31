"""Local fixtures for optional creative rendering."""
import json

import pytest
from PIL import Image, ImageDraw

from poster_agent.freehand_v3 import creative
from poster_agent.freehand_v3.__main__ import main
from poster_agent.freehand_v3.direct import typeset


def test_score_prioritizes_readable_copy():
    clean = {"review": []}
    assert creative.score([], {"review": ["gap"]}) < creative.score([{"issues": ["too small"]}], clean)
    assert creative.score([{"issues": ["too small"]}], clean) < creative.score([], {"review": ["lines 1 and 2 overlap"]})


def test_runs_fit_and_exhaust_line():
    line = ["title", 0, 0, 0, 250, 120, "ui", "#FFFFFF", "left",
            {"runs": [[1, "book", "#FFFFFF"], [1, "sans", "#FF0000"]], "outline": [2, "#000000"]}]
    layers = []
    rows = typeset([line], {"title": "Test words"}, None, layers)
    assert len(layers) == 2
    assert rows[0]["ink"][2] <= 250 and rows[0]["size"] < 120
    with pytest.raises(ValueError, match="Run counts"):
        typeset([line], {"title": "Only"}, None, [])


def test_foreground_registration(tmp_path):
    art = tmp_path / "art.png"
    source = Image.new("RGB", (400, 300), "green")
    ImageDraw.Draw(source).ellipse((200, 100, 300, 200), fill="red")
    source.save(art)
    cutout = tmp_path / "cutout.png"
    creative.foreground(art, (800, 600), [[360, 160, 640, 440]], cutout)
    with Image.open(cutout) as image:
        assert image.size == source.size
        assert image.getpixel((250, 150)) == (255, 0, 0, 255)
        assert image.getpixel((190, 90))[3] == 0
    with pytest.raises(ValueError):
        creative.foreground(art, (400, 300), [], cutout)


@pytest.mark.slow
def test_creative_vectorcraft(tmp_path):
    out = tmp_path / "output"
    logo, alternate, art = [tmp_path / name for name in ("logo.png", "alternate.png", "art.png")]
    Image.new("RGB", (100, 20), "black").save(logo)
    Image.new("RGB", (100, 50), "yellow").save(alternate)
    scene = Image.new("RGB", (600, 600), "green")
    ImageDraw.Draw(scene).ellipse((300, 200, 500, 400), fill="red")
    scene.save(art)
    brief = dict(canvas=[600, 600], fields={"title": "Alpha Beta"})
    draft = dict(base="#ffffff", opacity=100,
                 graphics=[dict(box=[30,450,100,100], path="M0 0 L100 0 L100 100 L0 100 Z",
                                color="#ff0000", fill=True)],
                 subjects=[[270, 170, 530, 430]],
                 logo=[20, 20, 100], logo_variant="light", foreground_z=25,
                 rectangles=[[100, 270, 400, 60, "#0000ff"]],
                 lines=[["title", 0, 40, 90, 500, 62, "ui", "#ffffff", "left",
                         {"runs": [[1, "book", "#FFFFFF"], [1, "sans", "#FFFF00"]],
                          "outline": [2, "#000000"]}]])
    for key, value in (("brief", brief), ("plan", draft), ("bad", dict(draft, lines=[]))):
        (tmp_path / key).with_suffix(".json").write_text(json.dumps(value))
    main([str(tmp_path / "brief.json"), str(out), "--direct", "--creative", "--logo", str(logo),
          "--logo-variant", "light", str(alternate), "--art", str(art),
          "--plan", str(tmp_path / "plan.json"), "--compare-plan", str(tmp_path / "bad.json")])
    assert (out / "revision/error.json").exists()
    assert (out / "poster.vectorcraft").is_file()
    with Image.open(out / "poster.png") as im:
        assert im.getpixel((80, 500))[:3] == (255, 0, 0)
        assert im.getpixel((50, 60))[:3] == (255, 255, 0)
        assert im.getpixel((400, 300))[:3] == (255, 0, 0)
        assert im.getpixel((200, 300))[:3] == (0, 0, 255)


def test_logo_contrast_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(creative, "KCT", tmp_path)
    Image.new("RGBA", (100, 50), "navy").save(tmp_path / "horizontal_navy.png")
    path = tmp_path / "surface.png"
    surface = Image.new("RGB", (200, 50), "white")
    surface.paste("black", (100, 0, 200, 50))
    surface.save(path)
    for x, expected in [(0, "navy"), (100, "white"), (50, None)]:
        assert creative.integrated_mark(path, [x, 0, 100, 50])[0] == expected


def test_type_guidance_and_shrink():
    from poster_agent.freehand_v3.typography import guidance, regressions
    rows = [dict(field=f"theme_lines[{i}]", ink=[40,y,340,y+20], size=size)
            for i,(y,size) in enumerate([(40,40),(80,30),(160,30)])]
    info = guidance(rows, {"lines": [[0]*6+["sans"]]*3}, 1080)
    assert info["undersized"][0]["estimated_width"] == 360
    assert len(info["consistency"]) == 2
    assert regressions([dict(field="a", phone_px=11)], [dict(field="a", phone_px=9)]) == ["a"]


def test_move_logo(tmp_path, monkeypatch):
    monkeypatch.setattr(creative, "KCT", tmp_path)
    Image.new("RGBA", (100, 50), "navy").save(tmp_path / "horizontal_navy.png")
    surface = Image.new("RGB", (500, 800), "white")
    surface.paste("black", (0, 0, 80, 150))
    surface.save(tmp_path / "surface.png")
    choice, _, box = creative.locate_mark(tmp_path / "surface.png", {"logo": [25,20,100]},
                                          [{"ink":[180,0,330,130]}], (500,800))
    assert choice == "navy" and box[0] == 375


def test_graphic_validation(tmp_path):
    from poster_agent.freehand_v3.graphics import prepare
    graphic = dict(box=[0,0,100,100], color="#123456", path="M0 0 Q10 40 90 80")
    assert prepare(dict(graphics=[graphic]), {}, tmp_path)[0][1].exists()
    with pytest.raises(ValueError):
        prepare(dict(graphics=[dict(graphic, path='<script>')]), {}, tmp_path)



def test_context_icon(tmp_path, monkeypatch):
    from poster_agent.freehand_v3 import graphics
    library = tmp_path / "library"
    library.mkdir()
    for name in ("cpu", "camera"):
        (library / f"{name}.svg").write_text(f'<svg id="{name}" stroke="#000000"/>')
    monkeypatch.setattr(graphics, "ICONS", library)
    graphic = dict(field="title", icon="cpu", box=[30,40,50,50], color="#123456")
    _, file, _ = graphics.prepare({"graphics": [graphic]}, {"title":"Photography"}, tmp_path)[0]
    assert file.read_text() == '<svg id="camera" stroke="#123456"/>'



def test_palette_relationships(tmp_path):
    from poster_agent.freehand_v3.palette import palette
    path = tmp_path / "art.png"
    im = Image.new("RGB", (100, 100), "#cc6600")
    im.paste("#0066cc", (0,0,25,100))
    im.save(path)
    result = palette(path)
    assert result["anchor"] == "#CC6600"
    assert result["samples"][1]["relation"] == "opposite"
    assert result["suggested_pair"]["flat_contrast"] > 4.5
    assert result == palette(path)
    Image.new("L", (5, 5), 123).save(path)
    assert palette(path)["samples"][0]["relation"] == "neutral"


def test_first_pass_contract(tmp_path, capsys):
    logo = tmp_path / "logo.png"
    Image.new("RGB", (20, 10)).save(logo)
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps(dict(canvas=[1080, 1350], fields={"title": "Test"})))
    main([str(brief), str(tmp_path/"draft"), "--direct", "--creative-first",
          "--logo", str(logo), "--contract"])
    result = capsys.readouterr().out
    assert "three distinct" in result and "foreground_z" in result
    assert "art_palette" not in result and "after fitting" not in result
    assert creative.score([], {"review":["Subject locations missing"]}, advisory=True) == (0,0,1)


def test_balanced_asset_priority(tmp_path):
    from argparse import Namespace
    from poster_agent.freehand_v3.balanced import asset_issues, score
    logo = tmp_path / "mark.png"
    Image.new("RGB", (100, 40)).save(logo)
    args = Namespace(variants={"original": logo}, qr=None, subject=None, photo=[logo], logo_aspect=None)
    plan = dict(logo=[10,10,100], rectangles=[[0,0,600,100,"#FFFFFF"]],
                photos=[dict(source=1, box=[480,10,100,40])])
    issues = asset_issues(args, plan, (600,800))
    assert issues == ["photo 1 covered by rectangle"]
    wash = dict(kind="gradient", box=[0,0,600,100], z=9, color="#ffffff", end="#333333")
    layered = dict(plan, rectangles=[], surfaces=[wash])
    assert asset_issues(args, layered, (600,800)) == ["photo 1 covered by gradient"]
    wash["opacity"] = 20
    assert not asset_issues(args, layered, (600,800))
    plan["photos"][0]["z"] = 20
    assert not asset_issues(args, plan, (600,800))
    plan["photos"] = []
    assert asset_issues(args, plan, (600,800)) == ["Missing photo 1"]
    placement = {"review": ["line 2 near subject", "88px below title"]}
    assert score([], placement, []) == (0,0,0,0)
    assert score([], placement, issues) > score([{"issues":["too small"]}], placement, [])


def test_balanced_contract(tmp_path, capsys):
    logo = tmp_path / "logo.png"
    Image.new("RGB", (100, 40)).save(logo)
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(dict(canvas=[1080,1920], fields={"title":"Example"})))
    args = [str(path), str(tmp_path/"out"), "--direct", "--logo", str(logo), "--balanced", "--contract"]
    main(args)
    prompt = capsys.readouterr().out
    assert "36px" in prompt and "foreground_z" in prompt and "three distinct" in prompt
    with pytest.raises(SystemExit):
        main(args + ["--creative-first"])


def test_art_selection_handoff():
    concepts = [dict(medium=m, idea=m+" idea", title_interaction="follow "+m,
                     direction="layout "+m, prompt="art "+m)
                for m in ["photo", "print", "collage"]]
    choice = creative.ArtSelection(concepts=concepts, selected=2, reason="subject")
    assert choice.handoff() == dict(design_concept="layout collage", medium="collage",
                                    visual_idea="collage idea", title_interaction="follow collage")
    for key in ["idea", "prompt"]:
        duplicate = dict(concepts[1], **{key: concepts[0][key].upper()})
        with pytest.raises(ValueError, match="distinct"):
            creative.ArtSelection(concepts=[concepts[0], duplicate, concepts[2]],
                                  selected=0, reason="test")

def test_balanced_subject_wash_and_overlap():
    from poster_agent.freehand_v3.balanced import visibility, score
    plan = dict(subjects=[[0,0,100,100]], opacity=100,
                fades=[[0,100,0,200,"#000000",.5]]*2)
    estimate, = visibility(plan, (100,100), [[0,0,50,100]])
    assert estimate["estimated_wash"] == .75
    assert estimate["line_box_fraction"] == .5
    art = Image.new("RGB", (100,100), "white")
    back = Image.new("RGB", art.size, "#808080")
    poster = back.copy()
    ImageDraw.Draw(poster).rectangle((0,0,29,99), fill="black")
    measured = visibility(plan, art.size, (), (art, back, poster))
    assert measured[0]["letter_fraction"] == pytest.approx(.3, abs=.01)
    assert measured[0]["relative_change"] == pytest.approx(.5, abs=.01)
    clean = dict(review=[])
    edge = [dict(relative_change=.15, letter_fraction=.02)]
    assert score([], clean, [], edge) == score([], clean, [])
    assert score([], clean, [], edge) < score([], clean, [], measured)
    assert score([], clean, [], measured) < score([{"issues":["too small"]}], clean, [])
    assert visibility({"subjects":[]}, art.size, ()) == []

def test_balanced_bounds_opposite_fades(tmp_path):
    from types import SimpleNamespace
    from poster_agent.freehand_v3.direct import commands
    logo = tmp_path/"logo.png"
    Image.new("RGB", (30,10)).save(logo)
    args = SimpleNamespace(logo=logo, logo_aspect=None, art=logo, balanced=True,
                           subject=None, qr=None)
    plan = dict(base="#000000", opacity=100, logo=[0,0,30],
                fades=[[50,10,50,30,"#000000",.6], [50,90,50,70,"#000000",.6]])
    steps, _ = commands(args, (100,100), {}, plan, include_text=False)
    boxes = [s["params"] for s in steps if s["id"] == "shape.rectangle"]
    assert [(p["y"],p["height"]) for p in boxes] == [(0,30),(70,30)]


def test_review_blocks_local_copy(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["brief.json", str(tmp_path), "--logo", "logo.png", "--direct", "--balanced",
              "--deepseek", "--visual-review", "--copy", "private.json"])
    assert "--copy stays local" in capsys.readouterr().err


@pytest.mark.parametrize("visual", [False, True])
def test_review_image_order_and_reuse(tmp_path, monkeypatch, visual):
    from poster_agent.freehand_v3 import direct
    out = tmp_path/"output"
    art, logo = tmp_path/"art.png", tmp_path/"logo.png"
    Image.new("RGB", (600,600), "green").save(art)
    Image.new("RGB", (100,20), "white").save(logo)
    brief = tmp_path/"brief.json"
    brief.write_text(json.dumps(dict(canvas=[600,600], fields={"title":"Alpha"})))
    plan = dict(logo=[20,20,100], opacity=100, subjects=[],
                lines=[["title",0,40,90,500,62,"ui","#ffffff","left"]])
    calls, renders = [], []

    class Model:
        def generate_json(self, system, user, images, **kwargs):
            calls.append([Image.open(p).getpixel((0,0)) for p in images])
            if len(calls) == 2:
                assert ("rendered" in json.loads(user)) == visual
                raise RuntimeError("provider unavailable")
            return plan

    async def render(args, data, fields, candidate, folder, *extra):
        renders.append(folder.name)
        Image.new("RGB", (600,600), "red").save(folder/"poster.png")
        for key in ("assets", "typography", "visibility"):
            direct.save(folder/f"{key}.json", [])
        return (0,0,0,0), []

    monkeypatch.setattr(direct, "render_candidate", render)
    monkeypatch.setattr(direct, "with_deepseek", lambda submit: (submit(Model()), {}))
    main([str(brief), str(out), "--logo", str(logo), "--art", str(art),
          "--direct", "--balanced", "--deepseek"] + (["--visual-review"] if visual else []))
    assert calls == [[(0,128,0)], [(0,128,0)] + ([(255,0,0)] if visual else [])]
    assert renders == ["first"]
    assert (out/"poster.png").exists() and (out/"revision_error.json").exists()


def test_nearby_contrast_suggestions(tmp_path):
    from poster_agent.freehand_v3.balanced import alternatives
    Image.new("RGB", (200,200), "black").save(tmp_path/"backdrop.png")
    plan = dict(lines=[["date",0,40,50,120,36,"ui","#222222","left"]])
    options = alternatives(tmp_path, plan, [[40,50,140,86]], [{"issues":["low contrast"], "phone_px":14}])
    assert (options[0]["x"], options[0]["y"], options[0]["color"]) == (40,50,"#FFFFFF")
    assert plan["lines"][0][7] == "#222222"


def test_phone_logo_visibility(tmp_path):
    mark = tmp_path/"mark.png"
    logo = Image.new("RGBA", (150,40))
    ImageDraw.Draw(logo).rectangle((5,5,144,34), fill="white")
    logo.save(mark)
    bg = tmp_path/"surface.png"
    poster = tmp_path/"poster.png"
    for color, expected in (("black", True), ("#dddddd", False)):
        surface = Image.new("RGB", (360,640), color)
        surface.save(bg)
        surface.paste(logo, (10,10), logo)
        surface.save(poster)
        result = creative.phone_mark(poster, bg, mark, [10,10,150])
        assert (not result["issues"]) == expected
    assert "Logo too small at phone size" in creative.phone_mark(poster, bg, mark, [10,10,90])["issues"]


def test_prominent_logo_expands_only_when_clear(tmp_path):
    surface = tmp_path/"surface.png"
    Image.new("RGB", (1080,1920), "white").save(surface)
    plan = {"logo":[400,60,280]}
    choice, _, box = creative.locate_mark(surface, plan, [], (1080,1920), prominent=True)
    assert choice == "navy" and box == [324,60,432]
    _, _, box = creative.locate_mark(surface, plan, [{"ink":[0,140,1080,380]}],
                                     (1080,1920), prominent=True)
    assert box == plan["logo"]


@pytest.fixture
def kct_marks(tmp_path, monkeypatch):
    monkeypatch.setattr(creative, "KCT", tmp_path)
    Image.new("RGB", (100, 100), "navy").save(tmp_path/"quadrangle.png")
    for tone in ("navy", "white"):
        Image.new("RGBA", (400, 100), tone).save(tmp_path/f"horizontal_{tone}.png")
    return tmp_path/"quadrangle.png"


def test_square_signature_contract(kct_marks, tmp_path, capsys):
    brief = tmp_path/"brief.json"
    brief.write_text(json.dumps(dict(canvas=[1080,1920], fields={"title":"Test"})))
    run = [str(brief), str(tmp_path/"out"), "--direct", "--balanced", "--contract", "--logo"]
    main(run + [str(kct_marks)])
    prompt = capsys.readouterr().out
    assert "Logo aspects {'original': 4.0}" in prompt and "transparent KCT" in prompt
    other = tmp_path/"other"/"quadrangle.png"
    other.parent.mkdir()
    other.write_bytes(kct_marks.read_bytes())
    for flags in ([str(kct_marks), "--keep-logo"], [str(other)],
                  [str(kct_marks), "--logo-variant", "partner", str(other)]):
        main(run + flags)
        prompt = capsys.readouterr().out
        assert "Logo aspects {'original': 1.0" in prompt and "transparent KCT" not in prompt


@pytest.mark.parametrize("field,tone", [("white","navy"), ("black","white")])
def test_square_signature_uses_clear_header(kct_marks, tmp_path, field, tone):
    path = tmp_path/"surface.png"
    Image.new("RGB", (1080,1920), field).save(path)
    plan = {"logo":[459,36,162]}
    choice, _, box = creative.from_square(path, plan, [{"ink":[360,245,720,279]}], (1080,1920))
    assert choice == tone and box == [238,38,605]
    # Full-width adjacent content must force a narrower signature.
    choice, _, box = creative.from_square(path, plan, [{"ink":[0,155,1080,300]}], (1080,1920))
    assert choice == tone and box[2] == 432
    plan["subjects"] = [[0,0,1080,350]]
    assert creative.from_square(path, plan, [], (1080,1920)) == (None, {}, plan["logo"])


def test_balanced_detects_cramped_details_and_preserves_tables():
    from poster_agent.freehand_v3.balanced import reading_space, score
    plan = {"lines": [[name] for name in ("title", "date", "time", "venue", "contact")]}
    canvas = [1080,1920]
    cramped = [[50,70,800,220]] + [[850,1100+i*140,1056,1150+i*140] for i in range(4)]
    warnings = reading_space(plan, cramped, canvas)
    assert len(warnings) == 2 and "right edge" in warnings[0]
    assert score([], {"review":[], "reading_space":warnings}, []) > score([], {"review":[]}, [])
    wide = [cramped[0]] + [[80,t,980,b] for _,t,_,b in cramped[1:]]
    assert not reading_space(plan, wide, canvas)
    table = [cramped[0]] + [[820,t,1000,b] for _,t,_,b in cramped[1:]]
    table[-1] = [60,1100,650,1150]
    assert not reading_space(plan, table, canvas)
    assert not reading_space({"lines":[["title"]]*5}, cramped, canvas)


def test_reframed_visibility_uses_crop_before_wash():
    from poster_agent.freehand_v3.balanced import visibility
    plan = dict(opacity=0, subjects=[[5,30,90,80]], photos=[dict(source=0, box=[0,20,100,100])])
    assert visibility(plan, (100,100), [])[0]["estimated_wash"] == 0
    plan["photos"][0]["z"] = 9
    assert visibility(plan, (100,100), [])[0]["estimated_wash"] == 0
    plan["photos"][0]["box"] = [0, 85, 100, 15]
    assert visibility(plan, (100,100), [])[0]["estimated_wash"] == 1


def test_edge_review_respects_deliberate_layouts():
    from poster_agent.freehand_v3.balanced import edge_review
    bars = [[0,0,1080,178,"#FBF2E4"], [0,1542,1080,378,"#131A30"]]
    assert edge_review({"rectangles":bars}, (1080,1920))
    assert not edge_review({"rectangles":bars[:1]}, (1080,1920))
    bars[1].append({"angle":3})
    assert not edge_review({"rectangles":bars}, (1080,1920))


def test_edge_validation(tmp_path):
    from poster_agent.freehand_v3.graphics import prepare_edges
    for depths in ([0,0], [-1,10], [20,30,50], [20,610], [float("nan"),10]):
        with pytest.raises(ValueError):
            prepare_edges({"edges":[dict(side="top", color="#FF0000", depths=depths)]},
                          (600,600), tmp_path)


@pytest.mark.slow
def test_vectorcraft_edge_pixels(tmp_path):
    art, logo = tmp_path/"art.png", tmp_path/"logo.png"
    Image.new("RGB",(600,600),"white").save(art)
    mark = Image.new("RGB",(150,60),"black")
    ImageDraw.Draw(mark).rectangle((15,20,135,40),fill="white")
    mark.save(logo)
    brief = dict(canvas=[600,600], fields={"title":"Test"})
    draft = dict(base="#FFFFFF", opacity=100, logo=[225,20,150], subjects=[],
                 lines=[["title",0,50,240,500,64,"ui","#000000","center"]],
                 edges=[dict(side="top", depths=[50,180], color="#FF0000", opacity=50),
                        dict(side="bottom", depths=[60,220,220,60], color="#0000FF")])
    for name, value in (("brief",brief),("plan",draft)):
        (tmp_path/f"{name}.json").write_text(json.dumps(value))
    out = tmp_path/"out"
    main([str(tmp_path/"brief.json"),str(out),"--direct","--balanced","--logo",str(logo),
          "--art",str(art),"--plan",str(tmp_path/"plan.json")])
    with Image.open(out/"poster.png") as poster:
        rgb = poster.convert("RGB")
        assert rgb.getpixel((40,120)) == (255,255,255)
        red, green, blue = rgb.getpixel((560,120))
        assert red == 255 and 120 <= green <= 135 and blue == green
        assert rgb.getpixel((300,450)) == (0,0,255)
        assert rgb.getpixel((300,395)) == (255,255,255)
        assert rgb.getpixel((30,450)) == (255,255,255)
        assert rgb.getpixel((30,580)) == (0,0,255)


def test_display_capitals_measured_before_fitting():
    fields = {"title":"Wide ideas", "contact":"caseSensitive@example.com"}
    line = ["title",0,10,20,260,110,"bold","#101010","left"]
    other = ["contact",0,10,200,600,38,"ui","#101010","left"]
    rows = typeset([line + [{"uppercase":True}],other],fields,None,[])
    expected = typeset([line,other],dict(fields,title="WIDE IDEAS"),None,[])
    assert rows == expected
    assert rows[1]["text"] == fields["contact"] and fields["title"] == "Wide ideas"


def test_balanced_canvas_preview_and_audit(tmp_path):
    from poster_agent.freehand_v3.balanced import canvas_preview, image_audit
    source = tmp_path/"source.png"
    art = Image.new("RGB", (120,60), "white")
    ImageDraw.Draw(art).rectangle((0,20,119,39),fill="black")
    art.save(source)
    assert canvas_preview(source,[120,60],tmp_path) == (source,"")
    path, note = canvas_preview(source,[120,200],tmp_path)
    with Image.open(path) as preview:
        assert "y=70" in note and preview.size == (120,200)
        assert preview.getpixel((60,100)) == (0,0,0)
        preview.save(tmp_path/"poster.png")
        preview.save(tmp_path/"backdrop.png")
    stats = image_audit(dict(base="#ffffff",subjects=[[0,40,120,160]]),[120,200],source,tmp_path)
    assert stats[0]["relative_change"] == 0

def test_budget_and_reflow():
    from poster_agent.freehand_v3.balanced import copy_budget
    from poster_agent.freehand_v3.typography import guidance
    canvas = (1080, 1920)
    assert copy_budget({"title":"Open day"}, canvas)["density"] == "light"
    budget = copy_budget({str(i):"a detailed account of engineering design " * 3 for i in range(12)}, canvas)
    assert budget["density"] == "dense" and budget["body_px"] == 36
    plan = {"lines":[["title",0,0,0,500,100,"ui","#ffffff","left"]]}
    row = dict(field="title", ink=[0,0,500,40], size=50)
    result = guidance([row], plan, 1080)
    assert result["recompose"][0]["width_needed"] == 800
    assert not guidance([dict(row,size=80)], plan, 1080)["recompose"]


@pytest.mark.parametrize("automatic", [True, False])
def test_balanced_without_generated_image(tmp_path, monkeypatch, automatic):
    from poster_agent.freehand_v3 import direct
    out, brief, logo = tmp_path/"output", tmp_path/"brief.json", tmp_path/"logo.png"
    Image.new("RGB", (100,20), "white").save(logo)
    brief.write_text(json.dumps(dict(canvas=[600,600], fields={"title":"Alpha"})))
    calls = []
    class Model:
        def generate_json(self, system, user, images=None, **kwargs):
            data = json.loads(user)
            assert data["copy_budget"]["density"] == "light"
            if "Propose three" in system:
                assert automatic and "information" in system
                return dict(selected=0, reason="type", concepts=[
                    dict(direction="headline", medium="print", idea=str(i), prompt=str(i),
                         title_interaction="large", lead="typography", artwork="none") for i in range(3)])
            assert "No source image" in system and not images
            if automatic:
                assert data["lead"] == "typography"
            calls.append(system)
            if len(calls)==2:
                assert data["typography"]["recompose"] and "width_needed" in system
            return dict(base="#000000", logo=[20,20,100], opacity=0, subjects=[],
                        lines=[["title",0,40,90,500,10 if len(calls)==1 else 62,"ui","#ffffff","left"]])

    async def render(args, data, fields, candidate, folder, *extra):
        steps, rows = direct.commands(args, data["canvas"], fields, candidate)
        assert sum(s["id"]=="file.place" for s in steps)==1
        Image.new("RGB",(600,600),"black").save(folder/"poster.png")
        direct.save(folder/"assets.json", [])
        direct.save(folder/"type_fit.json",direct.guidance(rows,candidate,600))
        return (0,int(folder.name=="first"),0,0), []

    monkeypatch.setattr(direct,"render_candidate",render)
    monkeypatch.setattr(direct,"generate",lambda *a:pytest.fail("unexpected image generation"))
    monkeypatch.setattr(direct,"with_deepseek",lambda submit:(submit(Model()),{}))
    main([str(brief),str(out),"--logo",str(logo),"--direct","--balanced","--deepseek"] +
         (["--generate-at","http://unused"] if automatic else ["--no-art"]))
    assert len(calls)==2 and json.loads((out/"selection.json").read_bytes())["selected"]=="revision"


def _contrast_mark(path):
    mark = Image.new("RGB", (120,30), "black")
    ImageDraw.Draw(mark).rectangle((12,6,108,24), fill="white")
    mark.save(path)


@pytest.mark.slow
def test_moved_photo_uses_each_drafts_own_reference(tmp_path):
    logo, art = tmp_path/"logo.png", tmp_path/"art.png"
    _contrast_mark(logo)
    Image.new("RGB", (600,600), "navy").save(art)
    (tmp_path/"brief.json").write_text(json.dumps(dict(canvas=[600,600],fields={"title":"Open"})))
    for name,y in [("first",180),("revision",390)]:
        plan = dict(base="#FFFFFF", opacity=0, logo=[30,20,230],
                    subjects=[[140,y+20,450,y+120]],
                    photos=[dict(source=0,box=[50,y,500,150],z=5)],
                    lines=[["title",0,30,95,500,46,"ui","#111111","left"]])
        (tmp_path/f"{name}.json").write_text(json.dumps(plan))
    out = tmp_path/"out"
    main([str(tmp_path/"brief.json"),str(out),"--direct","--balanced","--logo",str(logo),
          "--art",str(art),"--plan",str(tmp_path/"first.json"),
          "--compare-plan",str(tmp_path/"revision.json")])
    for name,y in [("first",180),("revision",390)]:
        audit = json.loads((out/name/"visibility.json").read_bytes())[0]
        assert audit["box"][1] == y+20
        assert audit["relative_change"] < .02
        with Image.open(out/name/"reframed.png") as reference:
            assert reference.convert("RGB").getpixel((300,y+60)) == (0,0,128)


@pytest.mark.slow
def test_vectorcraft_type_only(tmp_path):
    logo = tmp_path/"logo.png"
    _contrast_mark(logo)
    (tmp_path/"brief.json").write_text(json.dumps(dict(canvas=[600,600],fields={"title":"Open"})))
    plan = dict(base="#FFFFFF", opacity=0, logo=[30,20,230], subjects=[],
                rectangles=[[0,350,600,250,"#FF0000"]],
                lines=[["title",0,30,95,500,46,"ui","#111111","left"]])
    (tmp_path/"plan.json").write_text(json.dumps(plan))
    out = tmp_path/"out"
    main([str(tmp_path/"brief.json"),str(out),"--direct","--balanced","--logo",str(logo),
          "--no-art","--plan",str(tmp_path/"plan.json")])
    assert not (out/"background.png").exists()
    with Image.open(out/"poster.png") as poster:
        assert poster.convert("RGB").getpixel((300,460)) == (255,0,0)


def test_background_surface_validation(tmp_path):
    from poster_agent.freehand_v3.graphics import prepare_surfaces
    base = dict(kind="grid",box=[0,0,100,100],color="#123456")
    for invalid in (dict(count=1000), dict(color="red"), dict(kind="gradient"),
                    dict(box=[50,0,100,100]),dict(opacity=120),dict(z=30)):
        with pytest.raises(ValueError):
            prepare_surfaces({"surfaces":[dict(base,**invalid)]},[100,100],tmp_path)
    with pytest.raises(ValueError):
        prepare_surfaces({"surfaces":[base]*9},[100,100],tmp_path)
    import xml.etree.ElementTree as ET
    for kind in ("waves","grid","stripes","rays"):
        [(style,path)] = prepare_surfaces({"surfaces":[dict(base,kind=kind)]},[100,100],tmp_path)
        assert ET.parse(path).getroot()[0].attrib["d"].startswith("M")


@pytest.mark.slow
def test_gradient_and_motif_in_production_render(tmp_path):
    logo = tmp_path/"logo.png"
    _contrast_mark(logo)
    (tmp_path/"brief.json").write_text(json.dumps(dict(canvas=[600,600],fields={"title":"Open"})))
    plan = dict(base="#FFFFFF", opacity=0, logo=[30,20,230], subjects=[],
                surfaces=[dict(kind="gradient",box=[100,200,400,160],color="#FF0000",end="#0000FF",axis="x"),
                          dict(kind="grid",box=[100,400,400,150],color="#000000",count=5,weight=6,opacity=40)],
                lines=[["title",0,30,95,500,46,"ui","#111111","left"]])
    (tmp_path/"plan.json").write_text(json.dumps(plan))
    out = tmp_path/"out"
    main([str(tmp_path/"brief.json"),str(out),"--direct","--balanced","--logo",str(logo),
          "--no-art","--plan",str(tmp_path/"plan.json")])
    with Image.open(out/"poster.png") as poster:
        rgb = poster.convert("RGB")
        assert rgb.getpixel((50,260)) == (255,255,255)
        assert rgb.getpixel((120,260))[0] > 200
        assert rgb.getpixel((480,260))[2] > 200
        assert 120 < rgb.getpixel((300,425))[0] < 190
        assert rgb.getpixel((350,425)) == (255,255,255)


def test_depth_layers_and_background_audit(tmp_path):
    from poster_agent.freehand_v3 import balanced, graphics
    import numpy as np
    def tile(kind, **options):
        spec = dict(kind=kind, box=[0,0,120,120], color="#FFCC44", **options)
        [(_,path)] = graphics.prepare_surfaces(dict(surfaces=[spec]), (120,120), tmp_path)
        with Image.open(path) as img:
            return np.array(img.getchannel("A"))
    alpha = tile("radial", radius=.45)
    assert alpha[60,60] > 250 and alpha[5,5] == 0
    assert np.array_equal(tile("grain"),tile("grain"))
    assert tile("grain").std() > 1
    for kind in ["rings","grid","waves","stripes","rays","watermark"]:
        extra = {"points":[[0,50],[100,50]]} if kind=="watermark" else {}
        mask = tile(kind,fade="left",**extra)
        assert mask[:,:5].max() <= 11 and mask[:,60:].max() > 100
    with pytest.raises(ValueError):
        tile("watermark",points=[[0,0],[101,5]])
    with pytest.raises(ValueError):
        tile("radial",center=[1.5,.5])
    path = tmp_path/"bg.png"
    Image.new("RGB",(120,120),"navy").save(path)
    assert balanced.background_review(path)["quiet_vertical_ranges_pct"] == [[0,100]]
    Image.fromarray(np.tile(np.arange(120,dtype=np.uint8),(120,1))).save(path)
    assert not balanced.background_review(path)["quiet_vertical_ranges_pct"]


def test_art_director_hands_off_background_plan():
    ideas = [dict(medium="print",idea=str(i),direction="stack",prompt=str(i),
                  title_interaction="large", background_plan="fade at margin "+str(i)) for i in range(3)]
    choice = creative.ArtSelection(concepts=ideas,selected=1,reason="test")
    assert choice.handoff()["background_plan"] == "fade at margin 1"


@pytest.mark.slow
def test_masked_radial_vectorcraft(tmp_path):
    _contrast_mark(tmp_path/"logo.png")
    plan = dict(base="#FFFFFF",opacity=0,subjects=[],logo=[30,20,230],
                lines=[["title",0,30,95,500,46,"ui","#111111","left"]],
                surfaces=[dict(kind="radial",box=[100,200,400,400],radius=.4,
                               color="#102030",opacity=80)])
    for name, data in [("brief",dict(canvas=[600,600],fields={"title":"Open"})),("plan",plan)]:
        (tmp_path/f"{name}.json").write_text(json.dumps(data))
    out = tmp_path/"out"
    main([str(tmp_path/"brief.json"),str(out),"--direct","--balanced","--logo",str(tmp_path/"logo.png"),
          "--no-art","--plan",str(tmp_path/"plan.json")])
    with Image.open(out/"poster.png") as im:
        assert 45 < im.getpixel((300,400))[0] < 100
        assert im.getpixel((120,220))[0] > 250


def test_reading_field_anchors_and_contrast():
    from poster_agent.freehand_v3.balanced import reading_field
    keys = ["title","role","details","contact"]
    rows = [dict(field=k,ink=[10,i*100+20,200,i*100+60]) for i,k in enumerate(keys)]
    spec = dict(first="role",last="details",color="#fff4e6",end="#f1deca",
                headings=["role"],ink="#101D2E",accent="#883b17")
    plan = dict(reading_field=spec, lines=[[k,0,10,20,200,30,"ui","#ffffff","left"] for k in keys])
    plan["lines"][2].append(dict(runs=[[1,"ui","#ffffff"],[1,"ui","#185441"]]))
    result = reading_field(plan,rows,[400,400])
    assert result["surfaces"][0]["box"] == [0,90,400,200]
    assert [a[7] for a in result["lines"]] == ["#ffffff","#883b17","#101D2E","#ffffff"]
    assert [a[2] for a in result["lines"][2][9]["runs"]] == ["#101D2E","#185441"]
    assert "surfaces" not in plan and "reading_field" not in result
    with pytest.raises(ValueError,match="subject"):
        reading_field(dict(plan,subjects=[[20,140,200,220]]),rows,[400,400])
    with pytest.raises(ValueError,match="contrast"):
        reading_field(dict(plan,reading_field=dict(spec,end="#101D2E")),rows,[400,400])


def test_near_edge_logo_finds_clear_strip_before_photo(tmp_path):
    surface = tmp_path/"strip.png"
    Image.new("RGB", (1080,1920), "#F2F3EF").save(surface)
    plan = {"logo":[325,6,430], "subjects":[[0,165,1080,920]]}
    tone, scores, pos = creative.locate_mark(surface, plan, [], (1080,1920), prominent=True)
    assert tone == "navy" and scores[tone] >= 7
    assert pos == [324,16,432]
