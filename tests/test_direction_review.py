import json

import pytest
from PIL import Image, ImageDraw

from poster_agent.freehand_v3 import balanced, critic, direction_review as stage


def test_dark_field_with_edge_details(tmp_path):
    path = tmp_path / "surface.png"
    art = Image.new("RGB", (480,600), "#172536")
    draw = ImageDraw.Draw(art)
    draw.rectangle((0,0,479,599), outline="white", width=8)
    draw.rectangle((0,0,479,230), fill="orange")
    art.save(path)
    report = balanced.background_review(path)
    assert report["flat_dark"] and report["dark_regions_pct"]
    draw.rectangle((0,231,479,599), fill="ivory")
    art.save(path)
    assert not balanced.background_review(path)["flat_dark"]


def test_route_rejects_weak_premise_despite_good_metrics():
    bad = dict(route="minor", issues=[dict(area="concept", severity="high")])
    assert critic.route(bad, (0,0,0,0), True) == "regenerate"
    assert critic.route(bad, (0,0,0,0), False) == "major"
    result = critic.require_variation(dict(route="accept", issues=[]))
    assert result["route"] == "minor" and result["issues"][0]["area"] == "background"
    assert critic.decision("revision", [{"preferred":"first"},{"preferred":"revision"}],
                           dict(first=(0,3,0,0), revision=(0,0,0,0)), [])[0] == "revision"


@pytest.mark.parametrize("reject", ["semantic","dark"])
def test_redesign_repeats_all_stages_and_can_change_choice(tmp_path, reject):
    pitches, checks, jobs = [], [], []
    class Planner:
        def generate_json(self, system, user, **kwargs):
            data = json.loads(user)
            if system.startswith("Design the visual"):
                assert len(data["alternatives"]) == 3 and data["recommended"] == 1
                return dict(concept_index=2, identity="Relief map", reading_space="clear sky",
                            prompt="map", reason="recognisable", surfaces=[], base="#123456")
            pitches.append(data)
            return dict(objective="Celebrate a local record", selected=0, reason="secret",
                        concepts=[dict(idea=k, prompt=k, direction=k, medium=k,
                                       title_interaction=k) for k in ("diploma","score","map")])
    class Judge:
        def generate_json(self, system, user, images, **kwargs):
            packet = json.loads(user)
            if not images:
                assert "selected" not in packet and "secret" not in user
                return dict(selected=1, reason="uses proof")
            checks.append(packet)
            return dict(fits=reject=="dark" or len(checks)>1, evidence="visible terrain")
    def generate(prompt, seed, height, url, target):
        jobs.append((prompt,seed))
        color = "#101520" if reject=="dark" and len(jobs)==1 else "ivory"
        Image.new("RGB",(80,100),color).save(target)
    canvas,data = stage.build(dict(fields={"title":"test"},canvas=[80,100]), "brief",
                              tmp_path/"trial",lambda f:(f(Planner()), {}), Judge(),generate,"url",7)
    assert canvas.exists() and data["visual_idea"] == "map"
    assert len(pitches)==len(checks)==2 and "rethink" in pitches[1]
    assert "background_identity" not in pitches[1]
    assert jobs == [("map",7),("map",8)]
