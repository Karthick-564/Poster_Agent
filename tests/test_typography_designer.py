import pytest
from poster_agent.freehand_v3.typography_designer import revise

PLAN = {"logo": [1, 2, 3], "lines": [["title", 0, 10, 30, 500, 100, "sans", "#FFFFFF", "left"]]}


def test_type_patch():
    result = revise(PLAN, dict(reason="spacing", edits=[dict(index=0, tracking=20, dy=10, size=80)]), 1000)
    assert result["lines"][0] == ["title", 0, 10, 40, 500, 80, "sans", "#FFFFFF", "left", {"tracking":20}]
    assert result["logo"] == PLAN["logo"]
    assert PLAN["lines"][0][3] == 30


@pytest.mark.parametrize("patch", [dict(index=-1), dict(index=0, x=3), dict(index=0, dy=41),
    dict(index=0, tracking=501), dict(index=0, size=False), dict(index=0, font="unknown")])
def test_reject_invalid_patch(patch):
    with pytest.raises(ValueError):
        revise(PLAN, dict(reason="", edits=[patch]), 1000)
