import pytest
from PIL import Image
from poster_agent.freehand_v3.background_designer import Proposal, protection, render


def test_protected_pixels():
    surface = Image.new("RGB", (100, 100))
    poster = surface.copy()
    poster.putpixel((10, 10), (0, 1, 0))
    mask = protection(poster, surface, [[40, 40, 60, 60]])
    assert mask.getpixel((10, 10)) == mask.getpixel((60, 60)) == 255
    assert mask.getpixel((99, 99)) == 0


def test_reject_foreground_edits():
    with pytest.raises(ValueError):
        Proposal(reason="test", surfaces=[], logo=[0, 0, 100])


def test_render(tmp_path):
    src = tmp_path / "original"
    src.mkdir()
    (src / "plan.json").write_text('{"lines":[],"subjects":[[40,40,60,60]]}')
    (src / "lines.json").write_text("[]")
    for name in ("poster", "surface", "backdrop"):
        Image.new("RGB", (100, 100)).save(src / (name + ".png"))
    assert not render(src, tmp_path, dict(reason="keep", surfaces=[]))
    layer = dict(kind="radial", box=[0, 0, 100, 100], opacity=40, color="#ffffff")
    assert render(src, tmp_path, dict(reason="test", surfaces=[layer]))
    with Image.open(tmp_path / "poster.png") as image:
        assert image.getpixel((50, 50)) == (0, 0, 0)
        assert image.getpixel((20, 20))[0] > 0
    with pytest.raises(ValueError):
        render(src, tmp_path, dict(reason="test", surfaces=[dict(layer, box=[0,0,101,100])]))

def test_gradient_polygon(tmp_path):
    from poster_agent.freehand_v3.background_designer import Layer
    layer = Layer(kind="polygon", box=[0,0,100,100], points=[[0,0],[100,0],[0,100]],
                  opacity=30, color="#000000", end="#ffffff", axis="x", fade="left")
    layer.raster(tmp_path / "shape.png")
    with Image.open(tmp_path / "shape.png") as im:
        assert im.getpixel((80,80))[3] == 0
        assert im.getpixel((70,10))[0] > im.getpixel((20,10))[0]
        assert im.getpixel((70,10))[3] > im.getpixel((20,10))[3]
    with pytest.raises(ValueError):
        layer.model_copy(update={"points": []}).raster(tmp_path / "bad.png")
    with pytest.raises(ValueError):
        layer.model_copy(update={"kind":"gradient","end":None}).raster(tmp_path / "bad.png")


@pytest.mark.parametrize("route,area,severity,expected", [
    ("accept","background","low",False),
    ("minor","contrast","high",False),
    ("major","imagery","high",False),
    ("regenerate","background","high",False),
    ("minor","background","medium",True),
    ("major","background","high",True),
])
def test_conditional_repair(route, area, severity, expected):
    from poster_agent.freehand_v3.background_designer import repair_issues
    issue = dict(area=area, severity=severity)
    assert repair_issues({"issues":[issue]}, route) == ([issue] if expected else [])
    assert repair_issues(None, route) == []


@pytest.mark.parametrize("mode", ["generate", "supplied", "graphics"])
def test_early_background(tmp_path, mode):
    from poster_agent.freehand_v3.background_designer import prepare, compose
    import json
    folder = tmp_path / "design"
    art = tmp_path / "art.png"
    Image.new("RGB", (80,80), "white").save(art)

    class Client:
        def generate_json(self, system, user, images, **kwargs):
            assert json.loads(user)["source_mode"] == mode
            assert bool(images) == (mode == "supplied")
            return dict(identity="Folded paper", reading_space="Quiet bottom third",
                        prompt="unlettered paper" if mode == "generate" else "",
                        reason="fixture", base="#ffffff", surfaces=[
                            dict(kind="gradient", color="#000000", end="#ffffff",
                                 box=[0,0,80,80], opacity=40)])
    spec = prepare({"canvas":[80,80]}, folder, lambda f:(f(Client()), {}),
                   source=art if mode == "supplied" else None,
                   prompt="paper" if mode == "generate" else None)
    with Image.open(compose(spec, folder, None if mode == "graphics" else art)) as image:
        assert image.getpixel((30,0))[0] < image.getpixel((30,79))[0]
    with Image.open(art) as original:
        assert original.getpixel((30,0)) == (255,255,255)


def test_early_curve_can_replace_art_but_repair_cannot(tmp_path):
    from poster_agent.freehand_v3.background_designer import Blueprint, paint
    shape = dict(kind="polygon", box=[0,0,120,100], curve=[15,20,80,85],
                 color="#24728C", opacity=100)
    spec = Blueprint(reason="transition", base="#FFFFFF", identity="River arc",
                     reading_space="Bottom left", surfaces=[shape])
    overlay = paint(spec, (120,100), tmp_path)
    assert overlay.getpixel((5,50))[3] == 255
    assert overlay.getpixel((115,50))[3] == 0
    with pytest.raises(ValueError):
        Proposal(reason="late", surfaces=[shape])
