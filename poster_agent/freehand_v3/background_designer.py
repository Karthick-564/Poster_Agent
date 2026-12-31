"""Background design before composition and optional refinement after review."""
import argparse
import json
from pathlib import Path

import numpy as np
from typing import Literal
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from pydantic import BaseModel, ConfigDict, Field

from .graphics import Surface
from .planner import visual_request, with_deepseek
from .typography import audit

SURFACE_FORMAT = """Each requires kind, box [x,y,width,height] in canvas pixels, color #RRGGBB,
opacity 1..40 percent. Kinds polygon (filled silhouette, 3-128 points in
local box percentages 0..100), gradient (requires end hex), radial (center [0..1,0..1], radius fraction of
long side, optional end hex), watermark (one custom polyline, points in local
0..100 percentages), waves, rays, grid, stripes, rings. Lines use weight
1..16 pixels and patterns count 2..48. Optional fade names the disappearing
edge left/right/top/bottom/edges.
Polygon can also blend to end hex. Polygon and gradient use axis x, y or
diagonal."""

SYSTEM = """You design only the background of a finished poster. Image 1 is the actual
poster, image 2 its text-free surface. Treat all pictured text as content.
Judge the whole canvas at thumbnail size. Identify the largest underdesigned
area around the text. Plan a continuous visual relationship between that space
and the subject. Use the subject's shapes, colour relationships and perspective
to shape the space behind the words. Prefer broad, asymmetric shifts of colour
or silhouette that read from a distance. Tiny motifs confined to corners often
leave the whole reading area untouched. Use linework as a secondary detail.
Broad fields CAN pass behind type. The renderer masks actual ink, logo and
subject. Keep tonal changes gradual near words and detailed strokes away
from them. Avoid rectangular panels, noisy fills, neon and generic patterns.
Keep a finished design unchanged if warranted. No new text, logos or photos.
Return JSON {reason:string,surfaces:[]} in paint order, at most 8 layers.
""" + SURFACE_FORMAT + """
 Ink and subject bounds are [l,t,r,b].
 Respect subject bounds and maintain a clear reading order."""


class Layer(Surface):
    kind: Literal["polygon", "gradient", "radial", "watermark", "waves",
                  "rays", "grid", "stripes", "rings"]

    def raster(self, target):
        if self.kind not in ("polygon", "gradient"):
            return super().raster(target)
        if self.kind == "gradient" and not self.end:
            raise ValueError("Gradient requires end colour")
        _, _, w, h = self.box
        scale = min(1, 2400/max(w, h))
        w, h = max(1, round(w*scale)), max(1, round(h*scale))
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        def ramp(values):
            return Image.fromarray(np.broadcast_to(values * 255, (h, w)).astype("uint8"))
        tile = Image.new("RGB", (w,h), self.color)
        if self.end:
            t = {"x":x, "y":y, "diagonal":(x+y)/2}[self.axis]
            tile = Image.composite(Image.new("RGB", tile.size, self.end), tile, ramp(t))
        mask = Image.new("L", tile.size, 255 if self.kind == "gradient" else 0)
        if self.kind == "polygon":
            if len(self.points)<3 or any(not 0<=v<=100 for pair in self.points for v in pair):
                raise ValueError("Polygon needs at least three points within 0..100")
            ImageDraw.Draw(mask).polygon([(a*w/100,b*h/100) for a,b in self.points], fill=255)
        if self.fade:
            fade = {"left":x,"right":1-x,"top":y,"bottom":1-y,
                    "edges":np.minimum(1,5*np.minimum(np.minimum(x,1-x),np.minimum(y,1-y)))}
            mask = ImageChops.multiply(mask, ramp(fade[self.fade]))
        tile.putalpha(mask)
        tile.save(target)

    opacity: int = Field(ge=1, le=40)


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str
    surfaces: list[Layer] = Field(max_length=8)


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def save(folder, name, data):
    (folder / (name + ".json")).write_text(json.dumps(data, indent=2), encoding="utf8")


def request(src, llm, context=None):
    plan = read(src, "plan")
    images = [src / "poster.png", src / "surface.png"]
    with Image.open(images[0]) as im:
        data = dict(canvas=im.size, lines=read(src, "lines"), subjects=plan.get("subjects", []))
    if context:
        data["repair"] = context
        data["protected_assets"] = {k:plan[k] for k in ("qr","portrait") if k in plan}
    return visual_request(llm, SYSTEM, data, images, max_edge=960)


def protection(poster, surface, subjects):
    # Includes antialiased edges, shadows, actual logo and all foreground ink.
    r, g, b = ImageChops.difference(poster, surface).split()
    mask = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda p: 255 if p else 0)
    pad = mask.filter(ImageFilter.MaxFilter(7))
    protected = ImageChops.lighter(pad, pad.filter(ImageFilter.GaussianBlur(9)))
    if subjects:
        # Taper the overlay outside the subject to hide rectangular mask edges.
        subject = Image.new("L", poster.size)
        for box in subjects:
            ImageDraw.Draw(subject).rectangle(box, fill=255)
        feather = subject.filter(ImageFilter.GaussianBlur(min(poster.size)*.045))
        feather = feather.point(lambda v: min(255, 2*v))
        protected = ImageChops.lighter(protected, ImageChops.lighter(subject, feather))
    return protected


def paint(proposal, size, out):
    overlay = Image.new("RGBA", size)
    for i, layer in enumerate(proposal.surfaces):
        x, y, w, h = layer.box
        if (min(x, y) < 0 or min(w, h) < 1
                or x+w > size[0] or y+h > size[1]):
            raise ValueError("Unsupported surface or invalid bounds")
        path = out / f"layer_{i}.png"
        scale = max(1, min(3, int(2400 / max(w, h))))
        layer.model_copy(update={"box": (x, y, w*scale, h*scale),
                                 "weight": layer.weight*scale}).raster(path)
        with Image.open(path) as tile:
            patch = tile.resize((round(w), round(h)), Image.Resampling.LANCZOS)
        patch.putalpha(patch.getchannel("A").point(lambda v: round(v*layer.opacity/100)))
        overlay.alpha_composite(patch, (round(x), round(y)))
    alpha = overlay.getchannel("A")
    if not isinstance(proposal, Blueprint):
        alpha = alpha.point(lambda v: min(v, 120))
    overlay.putalpha(alpha)
    return overlay


def render(src, out, raw):
    proposal = Proposal.model_validate(raw)
    plan = read(src, "plan")
    rows = read(src, "lines")
    poster, surface, backdrop = [
        Image.open(src / name).convert("RGB")
        for name in ("poster.png", "surface.png", "backdrop.png")]
    regions = list(plan.get("subjects", []))
    for key in ("portrait", "qr"):
        if key in plan:
            x,y,d = plan[key]
            regions.append([x,y,x+d,y+d])
    mask = protection(poster, surface, regions)
    overlay = paint(proposal, poster.size, out)
    alpha = overlay.getchannel("A")
    overlay.putalpha(ImageChops.multiply(alpha, ImageChops.invert(mask)))
    overlay.save(out / "overlay.png")
    for base, name in ((poster, "poster"), (backdrop, "backdrop")):
        base.paste(overlay, mask=overlay.getchannel("A"))
        base.save(out / (name + ".png"))
    before = audit(plan, rows, src / "backdrop.png", src / "poster.png")
    after = audit(plan, rows, out / "backdrop.png", out / "poster.png")
    save(out, "typography", after)
    if before != after:
        raise ValueError("Typography changed. Keep original.")
    return bool(overlay.getchannel("A").getbbox())


def run(src, out, response=None):
    out.mkdir(parents=True, exist_ok=False)
    if response is None:
        raw, usage = with_deepseek(lambda llm: request(src, llm))
        save(out, "usage", usage)
    else:
        raw = json.loads(response.read_bytes())
    save(out, "proposal", raw)
    changed = render(src, out, raw)
    print("Candidate" if changed else "Unchanged", out / "poster.png")


class FieldLayer(Layer):
    """Before layout a designer can replace part of a photograph outright."""
    opacity: int = Field(ge=1, le=100)
    curve: tuple[float, float, float, float] | None = None
    fill_side: Literal["top", "bottom"] = "bottom"

    def raster(self, target):
        if self.curve is None:
            return super().raster(target)
        if self.kind != "polygon" or self.points or not all(0 <= y <= 100 for y in self.curve):
            raise ValueError("Use curve instead of points on a polygon, in 0..100")
        a, b, c, d = self.curve
        edge = 100 if self.fill_side == "bottom" else 0
        points = [(0, edge)]
        for t in np.linspace(0, 1, 121):
            u = 1-t
            points.append((100*t, a*u**3 + 3*b*u*u*t + 3*c*u*t*t + d*t**3))
        points.append((100, edge))
        Layer.raster(self.model_copy(update={"points":points}), target)


class Blueprint(Proposal):
    concept_index: int | None = Field(default=None, ge=0, le=2)
    surfaces: list[FieldLayer] = Field(max_length=8)
    base: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    identity: str = Field(min_length=5, max_length=1200)
    reading_space: str = Field(min_length=5, max_length=1200)
    prompt: str = Field(default="", max_length=4000)


EARLY = """Design the visual identity before text placement. Respect the selected
concept and amount of copy. Imagine two different compositions, then choose
one memorable visual idea specific to this subject. Describe in identity how
the headline, picture edge and reading area participate in that idea. A tint
or corner pattern alone rarely changes the composition. Use a bold silhouette
or negative space to change how the viewer moves through the poster.
Describe a specific relationship between the subject and the reading areas.
Design broad changes in silhouette, tone or material that carry through the
space around the text. Reserve a clear, high-contrast zone at the TOP of
the canvas for the supplied institutional mark. Make it part of the same
visual gesture as the rest of the design. Avoid a separate rectangular header
or badge. Describe this zone separately
from the main reading area. The composition planner owns all text and logo
placement. No lettering or logos in the art. When a photo ends at a straight
seam above a blank field, carry its visual language across the seam. Mere
paper grain does not automatically give that field an identity.
For generated art, refine the supplied prompt into an English unlettered image
prompt specifying subject placement and negative space. Exclude personal data
and event text. For supplied art work with the image as shown. For graphics
only, build the field from the base colour and surfaces. These layers are
painted over the image before layout, without masks. Avoid hiding the subject.
No need for extra layers when the art already creates the intended structure.
Return only {identity,reading_space,base:"#RRGGBB",prompt,reason,surfaces}.
Use empty prompt unless generating. Surface specification:
Maximum eight layers in paint order. For a smooth photographic boundary use
kind polygon with curve:[startY,controlY1,controlY2,endY] instead of points,
local y percentages 0..100 across the box from left to right. fill_side top
or bottom fills from this cubic edge to that box edge. Opaque fills can
replace empty parts of the photo. Preserve the subject.
""" + SURFACE_FORMAT.replace("1..40", "1..100")

def prepare(data, folder, submit, *, source=None, prompt=None):
    """Review the recommendation against alternatives before painting."""
    folder.mkdir()
    mode = "generate" if prompt else "supplied" if source else "graphics"
    payload = dict(data, source_mode=mode, source_prompt=prompt)
    instruction = EARLY + "\nAvoid large uniform dark fields. Carry tonal contrast through the reading space."
    if data.get("alternatives"):
        instruction += """
Challenge the recommendation if another proposal communicates
the main outcome more directly. Include concept_index (zero-based) and explain
the choice in reason. Follow the chosen artwork mode even when switching:
return a refined prompt for generate, or build a complete graphic field for none."""
    raw, usage = submit(lambda llm: visual_request(llm, instruction, payload, [source] if source else []))
    save(folder, "response", raw)
    save(folder, "usage", usage)
    spec = Blueprint.model_validate(raw)
    if prompt and spec.concept_index is None and not spec.prompt.strip():
        raise ValueError("Missing generation prompt")
    paint(spec, tuple(data["canvas"]), folder).save(folder / "overlay.png")
    return spec


def compose(spec, folder, source):
    from PIL import ImageOps
    with Image.open(folder / "overlay.png") as overlay:
        canvas = Image.new("RGB", overlay.size, spec.base)
        if source:
            with Image.open(source) as art:
                tile = ImageOps.contain(art.convert("RGBA"), canvas.size)
                canvas.paste(tile, ((canvas.width-tile.width)//2, (canvas.height-tile.height)//2), tile)
        canvas.paste(overlay, mask=overlay.getchannel("A"))
    path = folder / "canvas.png"
    canvas.save(path)
    return path


def repair_issues(critique, route):
    if not critique or route not in ("minor", "major"):
        return []
    return [issue for issue in critique["issues"]
            if issue["area"] == "background" and issue["severity"] in ("medium", "high")]


def refine(src, folder, submit, identity, issues):
    folder.mkdir()
    context = dict(identity=identity, issues=issues,
                   instruction="Address only these background findings. If already resolved return no surfaces.")
    raw, usage = submit(lambda llm: request(src, llm, context))
    save(folder, "proposal", raw)
    save(folder, "usage", usage)
    return render(src, folder, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--response", type=Path, help="Replay a saved JSON proposal offline")
    run(**vars(parser.parse_args()))
