from pathlib import Path
import json
import pytest
from PIL import Image
from poster_agent.freehand_v3 import critic, direct
from poster_agent.freehand_v3.__main__ import main


ASSESSMENT = dict(alternative="A shorter line improves grouping but costs space", typography="Title competes with date", composition="Margins separate groups",
                  identity="Mark anchors the invitation")


def test_empty_acceptance_rejected():
    with pytest.raises(ValueError, match="assessment"):
        critic.Critique(route="accept", issues=[])


def test_safe_routes():
    assert critic.route({"route":"accept"},(0,0,0,0),False)=="accept"
    assert critic.route({"route":"accept"},(0,1,0,0),False)=="minor"
    assert critic.route({"route":"regenerate"},(0,0,0,0),True)=="regenerate"
    assert critic.route({"route":"regenerate"},(0,0,0,0),False)=="major"
    with pytest.raises(ValueError):
        critic.Critique(assessment=ASSESSMENT,route="major",preserve="title",issues=[])
    with pytest.raises(ValueError):
        critic.client("paid")


def test_compare_guards():
    scores=dict(first=(0,0,0,0),revision=(0,0,0,1))
    rev={"preferred":"revision"}
    first={"preferred":"first"}
    assert critic.choose("first",[rev,rev],scores,[])=="revision"
    assert critic.choose("first",[rev,rev],scores,["title"])=="first"
    assert critic.choose("first",[rev,first],scores,[])=="first"
    assert critic.choose("first",[rev],scores,[])=="first"
    scores["revision"]=(0,1,0,0)
    assert critic.choose("first",[rev,rev],scores,[])=="first"


@pytest.mark.parametrize("route",["major","minor","accept","outage"])
def test_pipeline(monkeypatch,tmp_path,route):
    art=tmp_path/"art.png"
    Image.new("RGB",(600,600),"blue").save(art)
    out=tmp_path/"result"
    brief=tmp_path/"brief.json"
    brief.write_text(json.dumps(dict(canvas=[600,600],fields={"title":"Example"})))
    plan=dict(logo=[100,20,200],opacity=100,subjects=[],
              lines=[["title",0,40,160,500,50,"ui","#ffffff","left"]])
    source=tmp_path/"plan.json"
    source.write_text(json.dumps(plan))
    calls=[]
    class Reviewer:
        model="test"
        last_usage={}
        def generate_json(self,system,user,images,**kwargs):
            assert set(json.loads(user))=={"fields","canvas"}
            calls.append([Image.open(p).getpixel((0,0)) for p in images])
            if route=="outage":
                raise RuntimeError("HTTP 429: secret")
            if len(images)==2:
                return dict(winner="A" if calls[-1][0][0] else "B",reason="clearer title")
            issues=[] if route=="accept" else [dict(area="spacing",severity="medium",
                     observation="crowding",impact="hard to scan",desired_outcome="separate groups")]
            return dict(assessment=ASSESSMENT,route=route,preserve="logo",issues=issues)
    class Planner:
        def generate_json(self,system,user,images,**kwargs):
            if route!="outage":
                assert json.loads(user)["independent_review"]["route"]==route
            return plan
    async def render(args,data,fields,candidate,folder,*rest):
        Image.new("RGB",(600,600),"red" if folder.name=="revision" else "black").save(folder/"poster.png")
        for name in ["typography","assets","visibility"]:
            direct.save(folder/(name+".json"),[])
        return (0,0,0,0),[]
    monkeypatch.setattr(critic,"client",lambda m:Reviewer())
    monkeypatch.setattr(direct,"render_candidate",render)
    monkeypatch.setattr(direct,"with_deepseek",lambda submit:(submit(Planner()),{}))
    main([str(brief),str(out),"--logo",str(art),"--art",str(art),"--deepseek","--direct",
          "--balanced","--visual-review","--critic","--start-plan",str(source)])
    selection=json.loads((out/"selection.json").read_bytes())
    assert selection["selected"]==("revision" if route in ("major","minor") else "first")
    if route=="accept":
        assert len(calls)==1
    elif route=="outage":
        assert "secret" not in (out/"critique.json").read_text()
    else:
        assert calls[1]==calls[2][::-1]


def test_critic_context_and_optional_polish(tmp_path):
    poster = tmp_path / "poster.png"
    Image.new("RGB", (1080, 1920)).save(poster)
    brief = {"fields": {"title": "Example"}, "viewing_context": "printed noticeboard"}
    issue = dict(area="typography", severity="low", observation="Date wraps",
                 impact="Slower scanning", desired_outcome="One date group")

    class Reviewer:
        def generate_json(self, system, user, images, **kwargs):
            assert json.loads(user) == brief
            assert "phone size" not in system.lower()
            assert "Artwork is fixed" in system
            with Image.open(images[0]) as preview:
                assert preview.size == (759, 1350)
            return dict(assessment=ASSESSMENT, route="accept", issues=[issue])

    result = critic.review(Reviewer(), brief, poster)
    assert result["issues"][0]["suggestion"] is None
    assert critic.route(result, (0, 0, 0, 0), False) == "accept"
    with pytest.raises(ValueError):
        critic.Critique(assessment=ASSESSMENT,route="accept", issues=[dict(issue, severity="high")])



def test_improvement_routing():
    issue = dict(area="composition", severity="medium", observation="Crowded footer",
                 impact="Venue is lost", desired_outcome="Readable venue")
    critique = critic.Critique(route="major", assessment={**ASSESSMENT, "alternative":"word " * 150},
                               issues=[dict(issue, severity="low"), issue])
    task = critic.revision_brief(critique.model_dump(), "major")
    assert task["issues"][0]["severity"] == "medium"
    assert "assessment" not in task and len(task["focus"]) == 1
    assert "improve this existing" in critic.REVIEW
    assert "improve this existing" not in critic.COMPARE


def test_revision_must_earn_selection():
    scores = dict(first=(0,0,0,2), revision=(0,0,0,0))
    rev = {"preferred":"revision"}
    assert critic.choose("revision",[rev,{"preferred":None}],scores,[]) == "first"
    assert critic.choose("revision",[rev,{"preferred":"first"}],scores,[]) == "first"
    assert critic.choose("revision",[rev],scores,[]) == "revision"
    scores["revision"] = (0,0,1,0)
    assert critic.choose("revision",[rev,rev],scores,[]) == "first"
    scores["first"] = (1,0,0,2)
    assert critic.choose("revision",[rev,rev],scores,["title"]) == "revision"
