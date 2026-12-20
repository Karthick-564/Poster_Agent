"""Compile validated plans into native editable VectorCraft objects."""
import json
from pathlib import Path

from PIL import Image, ImageChops

from poster_agent.compile.vc_client import VectorCraftSession
from .design import Design, layout
from .planner import SIZES


def steps_for(design, height, lines, logo, art=None, subject=None):
    steps = []

    def add(command, **params):
        steps.append(dict(id=command, params=params))
        return f"${len(steps)-1}"

    def rect(x, y, w, h, color):
        add("draw_shape", shape="rectangle", x=x, y=y, width=w, height=h,
            fill=color, stroke="none")

    def place(path, x, y, w, h, opacity=100):
        ref = add("file.place", path=str(path.resolve()), rect=[x,y,w,h])
        if opacity != 100:
            add("object.setProps", ids=[ref+".ids.0"], opacity=opacity)

    rect(0, 0, 1080, height, design.base)
    if design.panorama and not art:
        raise ValueError("Panorama requires artwork")
    if art:
        with Image.open(art) as im:
            scale = 1080/im.width if design.panorama else max(1080/im.width, height/im.height)
            w, h = round(im.width*scale), round(im.height*scale)
        if design.panorama:
            y, feather = design.panorama
            if y < 160 or y+h > height or not 0 < feather*2 < h:
                raise ValueError("Panorama must fit below the logo with a visible central area")
            place(art, 0, y, w, h, design.opacity)
            ref = add("shape.rectangle", x=0, y=y, width=w, height=h)
            stops = [dict(offset=offset, color=design.base, opacity=alpha) for offset, alpha in
                     [(0, 1), (feather/h, 0), (1-feather/h, 0), (1, 1)]]
            add("paint.setFill", ids=[ref+".id"], gradient=dict(
                kind="linear", start=[540,y], end=[540,y+h], stops=stops))
            add("paint.setStroke", ids=[ref+".id"], none=True)
        else:
            place(art, (1080-w)//2, (height-h)//2, w, h, design.opacity)
    for edge, extent, alpha, color in design.fades:
        if not extent or not alpha:
            continue
        start, end = {
            "top": ([540,0], [540,height*extent]),
            "bottom": ([540,height], [540,height*(1-extent)]),
            "left": ([0,0], [1080*extent,0]),
            "right": ([1080,0], [1080*(1-extent),0]),
        }[edge]
        ref = add("shape.rectangle", x=0, y=0, width=1080, height=height)
        add("paint.setFill", ids=[ref+".id"], gradient=dict(kind="linear", start=start, end=end,
            stops=[dict(offset=0, color=color, opacity=alpha), dict(offset=1, color=color, opacity=0)]))
        add("paint.setStroke", ids=[ref+".id"], none=True)
    if bool(subject) != bool(design.subject):
        raise ValueError("Subject file and subject coordinates must be supplied together")
    if subject:
        x, w = design.subject
        with Image.open(subject) as im:
            h = round(w*im.height/im.width)
        if min(w,h) < 1 or x+w > 1080 or height-h < 160:
            raise ValueError("Subject outside canvas or in logo area")
        place(subject, x, height-h, w, h)
    for rule in design.rules:
        rect(*rule)
    with Image.open(logo) as im:
        scale = min(420/im.width, 115/im.height)
        w, h = round(im.width*scale), round(im.height*scale)
    place(logo, {"left":55, "center":(1080-w)//2, "right":1025-w}[design.logo], 30, w, h)
    for row in lines:
        add("text.create", **row["params"])
    return steps


async def render(brief, design: Design, out: Path, logo: Path, art=None, subject=None):
    lines = layout(brief, design)
    height = SIZES[brief.format]
    steps = steps_for(design, height, lines, logo, art, subject)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    roots = {asset.resolve().parent for asset in (logo, art, subject) if asset}
    (out/"plan.json").write_text(design.model_dump_json(indent=2), encoding="utf8")
    (out/"lines.json").write_text(json.dumps(lines, indent=2), encoding="utf8")
    async with VectorCraftSession([out, *roots]) as vc:
        await vc.command("file.new", width=1080, height=height, name=brief.event_title)
        await vc.batch(steps)
        await vc.export(out/"poster.png")
        await vc.export(out/"poster.vectorcraft")
        await vc.command("file.open", path=str(out/"poster.vectorcraft"))
        nodes = (await vc.inspect())["layers"][0]["children"]
        if sorted(n["text"] for n in nodes if n["kind"] == "Type") != sorted(
                line["params"]["text"] for line in lines):
            raise ValueError("Editable text changed during export")
        await vc.export(out/"reopened.png")
        with Image.open(out/"poster.png") as a, Image.open(out/"reopened.png") as b:
            if a.size != (1080, height) or a.size != b.size or ImageChops.difference(
                    a.convert("RGB"), b.convert("RGB")).getbbox():
                raise ValueError("Export changed on reopening")
    return out/"poster.png"
