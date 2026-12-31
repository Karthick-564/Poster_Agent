"""Typography specialist for an existing balanced composition."""
import argparse
from pathlib import Path

from .background_designer import read, save, render
from .direct import FONTS
from .planner import visual_request, with_deepseek

SYSTEM = """You are the typography designer. Inspect the supplied poster as a whole.
Preserve its identity. Balance type with the subject and intended reading order.
Sparse copy does not need to fill available space. Judge whether scale is earned,
whether letter spacing breaks words apart, and how related lines sit together.
Prefer distinctive but readable typography. Keep the original line breaks,
alignment and horizontal slots. You can tune vertical rhythm within each group.
No changes to content, imagery, decoration or branding. Return JSON only:
{reason:string, edits:[{index:0,size:80,tracking:0,font:"montBold",color:"#FFFFFF",dy:0}]}.
Only index required. Use zero-based line indices, integer pixel sizes,
tracking in thousandths of an em (-100..500), integer dy relative to original
top in pixels (at most 4% of canvas height either direction). Ink is [l,t,r,b].
Keep lines in their original regions and clear of adjacent lines. Use only
listed font keys. Leave edits empty if the hierarchy already works."""


def request(src, preview, llm):
    from PIL import Image
    with Image.open(preview) as im:
        canvas = im.size
    plan = read(src, "plan")
    lines = []
    for i, (row, line) in enumerate(zip(read(src, "lines"), plan["lines"], strict=True)):
        lines.append(dict(row, index=i, width=line[4], font=line[6], color=line[7],
                          align=line[8], style=line[9] if len(line)>9 else {}))
    return visual_request(llm, SYSTEM, dict(canvas=canvas, fonts=FONTS, lines=lines),
                          [preview], max_edge=960)


def revise(plan, raw, height):
    from copy import deepcopy
    import re
    if set(raw) != {"reason", "edits"} or not isinstance(raw["edits"], list):
        raise ValueError("Expected typography proposal")
    result = deepcopy(plan)
    lines = result["lines"]
    seen = set()
    for edit in raw["edits"]:
        i = edit.get("index")
        if type(i) is not int or not 0 <= i < len(lines) or i in seen:
            raise ValueError("Invalid or repeated line")
        seen.add(i)
        if edit.keys() - {"index", "size", "font", "color", "tracking", "dy"}:
            raise ValueError("Only typography edits allowed")
        line = lines[i]
        for key, low, high in (("size", 1, height), ("tracking", -100, 500),
                               ("dy", -.04*height, .04*height)):
            if key in edit and (type(edit[key]) is not int or not low <= edit[key] <= high):
                raise ValueError(key)
        if "font" in edit and edit["font"] not in FONTS:
            raise ValueError("Unknown font")
        if "color" in edit and not re.fullmatch("#[0-9a-fA-F]{6}", edit["color"]):
            raise ValueError("Invalid ink")
        if len(line) == 10 and line[9].get("runs") and {"font","color"} & edit.keys():
            raise ValueError("Preserve styled runs")
        line[3] += edit.get("dy", 0)
        for j, key in enumerate(("size", "font", "color"), 5):
            if key in edit:
                line[j] = edit[key]
        if "tracking" in edit:
            if len(line) == 9:
                line.append({})
            line[9]["tracking"] = edit["tracking"]
    return result


def run(src, background, brief, logo, out, response=None):
    import json
    from PIL import Image, ImageChops
    from .__main__ import main
    out.mkdir(parents=True, exist_ok=False)
    preview = background / "poster.png"
    if response is None:
        raw, usage = with_deepseek(lambda llm: request(src, preview, llm))
        save(out, "usage", usage)
    else:
        raw = json.loads(response.read_bytes())
    save(out, "proposal_type", raw)
    with Image.open(preview) as image:
        plan = revise(read(src, "plan"), raw, image.height)
    save(out, "plan_type", plan)
    draft = out / "typeset"
    # The source renderer may have exchanged a square KCT tile for a transparent mark.
    if (src / "logo.json").exists():
        from .creative import KCT
        report = read(src, "logo")
        if (report.get("selected") in ("navy", "white") and report.get("supplied")
                and Path(logo).resolve() == (KCT / report["supplied"]).resolve()):
            logo = KCT / f"horizontal_{report['selected']}.png"
    main([str(brief), str(draft), "--direct", "--balanced", "--keep-logo",
          "--logo", str(logo), "--art", str(src / "background.png"),
          "--plan", str(out / "plan_type.json")])
    with Image.open(src / "backdrop.png") as a, Image.open(draft / "backdrop.png") as b:
        if a.size != b.size or ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox():
            raise ValueError("Backdrop or logo changed")
    before, after = read(src, "lines"), read(draft, "lines")
    for old, new in zip(before, after, strict=True):
        if old["text"] != new["text"] or old["field"] != new["field"]:
            raise ValueError("Copy changed")
    for old, new in zip(read(src, "typography"), read(draft, "typography"), strict=True):
        if set(new["issues"]) - set(old["issues"]):
            raise ValueError("New readability issue")
    proposal = read(background, "proposal")
    save(out, "proposal", proposal)
    render(draft, out, proposal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "background", "brief", "logo", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--response", type=Path)
    run(**vars(parser.parse_args()))
