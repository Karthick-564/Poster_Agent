"""Direct planner options and local draft comparison."""
import json
from typing import Literal
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from pydantic import BaseModel, Field, model_validator


class Concept(BaseModel):
    direction: str = Field(min_length=1)
    prompt: str = Field(min_length=1)


class Exploration(BaseModel):
    concepts: list[Concept] = Field(min_length=3, max_length=3)
    selected: int = Field(ge=0, le=2)
    reason: str = Field(min_length=1)


def explore(instruction):
    return instruction.replace('{"prompt":"your English FLUX image prompt"}',
        '{"concepts":[{"direction":"visual approach","prompt":"English FLUX prompt"}],'
        '"selected":0,"reason":"why it fits"}') + """
Describe the entire poster in direction, including headline treatment, type hierarchy, supporting copy, motif and subject placement. Keep prompt exclusively for unlettered artwork.
Propose exactly three distinct visual concepts with different composition, medium or
point of view. Choose one by audience fit, subject clarity and room for copy.
selected is its zero-based index. Only the chosen image will be generated."""


CREATIVE = """
Use typography to express the event. Try a deliberate line break, contrasting display
and supporting faces or a single emphasized phrase. Optional line style keys:
outline [widthPx,"#RRGGBB"] (1-6px around filled letters), runs [[wordCount,fontKey,"#RRGGBB"],...]
for consecutive phrases on a common baseline. Counts must exhaust that line.
Optional foreground_z (integer) places a locally segmented cutout of the original
subject above layers with lower z. Supply tight subjects boxes for that subject.
Use only for intentional depth, e.g. title z 18, foreground_z 19. Avoid covering
important letters. Keep body copy clear. Omit for abstract or reframed pictures."""


def branding(args):
    args.variants = {"original": args.logo}
    for name, path in args.logo_variant:
        if name in args.variants:
            raise ValueError(f"Duplicate logo variant {name}")
        args.variants[name] = Path(path)
    if not args.logo_variant and not args.creative:
        return ""
    aspects = {}
    for name, path in args.variants.items():
        with Image.open(path) as im:
            rgba = im.convert("RGBA")
            rgba.thumbnail((100, 100))
            pixels = np.asarray(rgba)
            visible = pixels[..., 3] > 128
            if not visible.any():
                raise ValueError(f"Empty logo variant {name}")
            color = np.median(pixels[visible, :3], axis=0).astype(int)
            aspects[name] = dict(aspect=round(im.width / im.height, 3),
                                 transparent=bool((~visible).any()),
                                 median_rgb=color.tolist())
    if args.logo_aspect:
        aspects["original"]["aspect"] = args.logo_aspect
    return ("\nSet logo_variant to one of these supplied names (width/height): "
            + json.dumps(aspects) + ". Preserve the mark. Choose suitable contrast and clear space "
            "at the top. Choose a quiet surface. The logo color does not dictate the poster palette.")


def foreground(source, canvas, boxes, target):
    """Keep the full canvas registration so the overlay aligns with the source."""
    import cv2
    with Image.open(source) as im:
        rgb = im.convert("RGB")
    small = rgb.copy()
    small.thumbnail((720, 720))
    w, h = small.size
    mask = np.zeros((h, w), np.uint8)
    for x, y, right, bottom in boxes:
        a, b, c, d = [round(v * scale) for v, scale in zip(
            (x, y, right, bottom), (w/canvas[0], h/canvas[1])*2)]
        mask[max(0,b):max(0,d), max(0,a):max(0,c)] = cv2.GC_PR_FGD
    if not mask.any() or mask.all():
        raise ValueError("Foreground needs subject boxes and visible background")
    try:
        cv2.grabCut(np.asarray(small), mask, None, None, None, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        raise ValueError("Could not segment this foreground") from exc
    alpha = (mask & 1) * 255
    if not alpha.any():
        raise ValueError("No foreground detected")
    rgb.putalpha(Image.fromarray(alpha).resize(rgb.size, Image.Resampling.BILINEAR)
                 .filter(ImageFilter.GaussianBlur(.65)))
    rgb.save(target)


def score(report, placement, *, advisory=False):
    """Lower wins. Unreadable copy takes precedence over spacing advice."""
    issues = [item for row in report for item in row["issues"]]
    warnings = placement["review"]
    return (sum(i in {"outside canvas", "no visible ink detected"} for i in issues)
            + sum("overlap" in w or ("missing" in w and not advisory) for w in warnings),
            len(issues), len(warnings))


def comparison(out, results, winner):
    cards = []
    selection = json.loads((out / "selection.json").read_bytes())
    metric = "consistency" if "consistency" in selection["priority"] else "spatial"
    reviews = []
    for path in sorted(out.glob("comparison_*.json")):
        from html import escape
        vote = json.loads(path.read_bytes()).get("answer")
        if vote:
            reviews.append(f'<p><b>Blind review {len(reviews)+1} favored {escape(vote["preferred"] or "neither draft")}.</b> '
                           f'{escape(vote["reason"])}</p>')
    if len(reviews) == 2 and len(results) == 2:
        votes = [json.loads((out/f"comparison_{i}.json").read_bytes())["answer"]["preferred"] for i in range(2)]
        if votes[0] and votes[0] == votes[1] and votes[0] != winner:
            reviews.append("<p>Both reviewers preferred the other draft. The harness retained the local choice "
                           "to prevent a regression in protected checks or text size.</p>")
    for name, (values, report) in results.items():
        selected = " &middot; Selected" if name == winner else ""
        critical, typography, *visibility, spatial = values
        detail = f' &middot; <a href="{name}/visibility.json">{visibility[0]} visibility penalty</a>' if visibility else ""
        cards.append(f'''<article><h2>{name.title()}{selected}</h2>
            <p>{critical} critical &middot; {typography} typography{detail} &middot; {spatial} {metric} checks</p>
            <a href="{name}/poster.png"><img alt="{name} poster" src="{name}/poster.png"></a>
            <p><a href="{name}/poster.vectorcraft">Editable file</a> &middot;
            <a href="{name}/typography.json">Typography</a> &middot;
            <a href="{name}/spatial.json">Placement</a></p></article>''')
    (out / "index.html").write_text('''<!doctype html><meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>Compare poster drafts</title>
        <style>body{font:16px system-ui;background:#f6f4ef;color:#162b30;margin:3vw auto;
        max-width:1100px;padding:0 16px}main{display:grid;gap:24px;
        grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr))}
        img{width:100%}a{color:#17514f}</style>
        <h1>Compare drafts</h1><p>Local checks favor lower counts. When independent review is enabled,
        two consistent visual votes can decide between technically comparable drafts.
        Select an image to inspect full size.</p>
        <main>''' + "".join(cards) + "</main>" + "".join(reviews), encoding="utf8")


KCT = Path(__file__).resolve().parents[2] / "brands/kct/logos"


def adaptive_kct(args):
    """Only switch between known local KCT assets, never infer identity from a filename."""
    if not args.creative or args.keep_logo or args.logo_aspect or args.logo_variant:
        return False
    originals = [KCT / "rectangle.png"]
    if args.balanced:
        originals.append(KCT / "quadrangle.png")
    return (args.logo.resolve() in [p.resolve() for p in originals]
            and all((KCT / f"horizontal_{tone}.png").is_file() for tone in ("white", "navy")))


def from_square(surface, plan, rows, canvas):
    """Fit a standalone horizontal signature into the available header of a square-logo plan."""
    w, h = canvas
    x, y, size = plan["logo"]
    center = x + size/2
    # Keep the original alignment, including left/right-aligned compositions.
    widths = [round(w*fraction) for fraction in (.56, .48, .40)]
    if size >= .4*w:
        widths = [size] + [width for width in widths if width < size]
    alternate = None
    for width in widths:
        if center < w/3:
            left = x
        elif center > 2*w/3:
            left = x + size - width
        else:
            left = round((w-width)/2)
        left = max(round(.04*w), min(round(.96*w)-width, left))
        top = max(round(.035*w), min(y, round(.05*h)))
        candidate = dict(plan, logo=[left, top, width])
        tone, scores, box = locate_mark(surface, candidate, rows, canvas, prefer_alignment=True)
        if tone and box[0] == left:
            return tone, scores, box
        if tone and alternate is None:
            alternate = tone, scores, box
    # Do not use a wide candidate box for the much taller original square.
    return alternate or (None, {}, plan["logo"])


def integrated_mark(surface, box):
    """Check contrast where the actual letters and emblem will land."""
    from .typography import luminance
    x, y, width, height = map(round, box)
    if not isinstance(surface, Image.Image):
        with Image.open(surface) as image:
            return integrated_mark(image, box)
    if min(x, y) < 0 or min(width, height) <= 0 or x+width > surface.width or y+height > surface.height:
        return None, {}
    patch = luminance(surface.crop((x, y, x+width, y+height)).convert("RGB"))
    with Image.open(KCT / "horizontal_navy.png") as mark:
        mask = np.asarray(mark.getchannel("A").resize((width, height))) > 80
    if not mask.any():
        return None, {}
    levels = patch[mask]
    scores = {}
    for name, rgb in (("navy", (30, 40, 66)), ("white", (255, 255, 255))):
        ink = luminance(rgb)
        ratios = (np.maximum(levels, ink)+.05)/(np.minimum(levels, ink)+.05)
        scores[name] = float(np.percentile(ratios, 5))
    best = max(scores, key=scores.get)
    return (best if scores[best] >= 4.5 else None), scores


def locate_mark(surface, plan, rows, canvas, *, prominent=False, prefer_alignment=False):
    """Keep a passing position, otherwise search the top band for clear space."""
    w, h = canvas
    x, y, width = plan["logo"]
    if prominent:
        width = max(width, round(.4*w))
        x = max(round(.04*w), min(round(.96*w-width), round(x+(plan["logo"][2]-width)/2)))
    with Image.open(KCT / "horizontal_navy.png") as mark:
        height = width * mark.height / mark.width
    fallback_height = height
    if prominent:
        with Image.open(KCT / "rectangle.png") as original:
            fallback_height = width * original.height / original.width
    occupied = [r["ink"] for r in rows] + list(plan.get("subjects", []))
    for g in plan.get("graphics", []) + [photo for photo in plan.get("photos", []) if photo.get("source", 0)]:
        a, b, c, d = g["box"]
        occupied.append([a, b, a+c, b+d])
    for key in ("qr", "portrait"):
        if key in plan:
            a, b, c = plan[key]
            occupied.append([a, b, a+c, b+c])
    pad = round(.015*w)
    with Image.open(surface) as source:
        surface = source.convert("RGB")
    # Project a near-edge request onto the legal margin before trying coarse offsets.
    y = max(y, pad)
    choice, scores = integrated_mark(surface, [x, y, width, height])
    best = fallback = passing = None
    for u in dict.fromkeys([x, round(w*.05), round((w-width)/2), round(w*.95-width),
                            round(w*.15), round(w*.85-width)]):
        for v in dict.fromkeys([y, round(.02*h), round(.05*h), round(.06*h), pad]):
            if u < pad or u+width > w-pad or v < pad or v+height > h*.18:
                continue
            if any(u < c+pad and u+width > a-pad and v < d+pad and v+height > b-pad
                   for a, b, c, d in occupied):
                continue
            tone, values = integrated_mark(surface, [u, v, width, height])
            # The opaque institutional lockup is taller than the transparent one.
            if fallback is None and v+fallback_height <= h*.18 and not any(
                    u < c+pad and u+width > a-pad and v < d+pad and v+fallback_height > b-pad
                    for a,b,c,d in occupied):
                fallback = (None, values, [u,v,width])
            if prominent and tone and values[tone] < 7:
                # A transparent mark that passes contrast beats an unrelated opaque tile.
                if passing is None or values[tone] > passing[0]:
                    passing = (values[tone], tone, values, [u, v, width])
                continue
            if tone:
                candidate = (values[tone], tone, values, [u, v, width])
                if (u, v) == (x, y) or (prefer_alignment and u == x):
                    return candidate[1:]
                if best is None or candidate[0] > best[0]:
                    best = candidate
    best = best or passing
    return best[1:] if best else fallback or (None, scores, plan["logo"])



def phone_mark(poster, surface, mark, position, aspect=None):
    """Check actual downsampled strokes against the local surface or opaque mark field."""
    from .typography import luminance
    x, y, width = position
    with Image.open(mark) as source, Image.open(poster) as final:
        scale = 360/final.width
        ratio = aspect or source.width/source.height
        box = tuple(round(v*scale) for v in (x,y,x+width,y+width/ratio))
        size = (360, round(final.height*scale))
        rendered = final.convert("RGB").resize(size, Image.Resampling.LANCZOS).crop(box)
        if min(rendered.size) < 1:
            return {"issues":["Logo has no visible area"]}
        template = source.convert("RGBA").resize(rendered.size, Image.Resampling.LANCZOS)
    ink = luminance(rendered)
    alpha = np.asarray(template.getchannel("A"))
    if alpha.min() < 128:
        with Image.open(surface) as bg:
            field = luminance(bg.convert("RGB").resize(size, Image.Resampling.LANCZOS).crop(box))
        mask = alpha >= 150
    else:
        ref = luminance(template.convert("RGB"))
        field = float(np.median(ref))
        mask = np.abs(ref-field) > .18
    contrast = (np.maximum(ink,field)+.05)/(np.minimum(ink,field)+.05)
    strong = int((mask & (contrast >= 3)).sum())
    fraction = strong/max(1,int(mask.sum()))
    issues = []
    if (rendered.width < 130 and ratio > 2.5) or min(rendered.size) < 32:
        issues.append("Logo too small at phone size")
    if fraction < .65 or strong < 60:
        issues.append("Logo loses contrast at phone size")
    return dict(size=list(rendered.size), strong_pixels=strong, readable_fraction=round(fraction,3), issues=issues)


class PosterIdea(Concept):
    background_plan: str | None = Field(default=None, max_length=1200)
    lead: Literal["image", "typography", "information"] | None = None
    artwork: Literal["generate", "none"] = "generate"
    medium: str = Field(min_length=1)
    idea: str = Field(min_length=1)
    title_interaction: str = Field(min_length=1)


class ArtSelection(Exploration):
    concepts: list[PosterIdea] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def distinct(self):
        for key in ("idea", "prompt"):
            values = {" ".join(getattr(item, key).casefold().split()) for item in self.concepts}
            if len(values) != 3 or "" in values:
                raise ValueError(f"Expected three distinct {key} values")
        return self

    def handoff(self):
        item = self.concepts[self.selected]
        extra = {"lead": item.lead, "artwork": item.artwork} if item.lead else {}
        if item.background_plan:
            extra["background_plan"] = item.background_plan
        return dict(**extra, design_concept=item.direction, visual_idea=item.idea,
                    medium=item.medium, title_interaction=item.title_interaction)


FREE_ART = """Act as a poster art director. Propose three distinct visual ideas for this
specific brief. Start with what the audience should understand and feel. Let the
main benefit or achievement determine the composition. Follow explicit user style.
Explore different media and spatial arrangements, e.g. dimensional craft, editorial
photography, expressive illustration, experimental type, print or collage.
Each idea must still communicate the subject in a thumbnail with the words removed.
Describe how the editable headline participates in the image through scale,
alignment, silhouette, interleaving or another device. Give a concrete placement cue.
When the artwork is compact, use its proportions, texture or movement to shape
the display lettering. Explain which words carry the visual weight and how a
supporting phrase relates to them. Keep room for the layout planner to adapt.
Plan the typography footprint before framing the image. In each direction account for
the actual headline, institutional mark and all supporting fields in the full composition.
Give the key information a broad, connected reading area with generous inner margins.
For event posters, leave room to read date, time and venue together across at least
two thirds of the width. Increase quiet space with copy density. Avoid side slivers.
Translate this into every image prompt with explicit proportions, subject bounds,
camera distance and low-detail areas. Keep focal detail around half the canvas or
less when there are several information groups. Use material, light or a receding
scene to sustain those quiet areas. Full bleed describes the canvas, not subject size.
Vary how the headline, mark and details connect to the scene across the three concepts.
Use the subject's geometry or a natural tonal transition to carry the eye into the copy.
Reject compositions that depend on fitting copy between faces or in leftover corners.
Select by relevance, visual distinction and feasibility of legible type. Explain
why the winner beats both alternatives. Rework any idea reusable for an unrelated event.
Each prompt describes one complete full-bleed unlettered image at the canvas aspect,
including focal action, materials and local contrast. No names, private data,
lettering, logos or event copy in image prompts. Type and supplied marks are rendered separately.
Return JSON only with three entries and zero-based selected:
{"concepts":[{"medium":"...","idea":"...","title_interaction":"...","direction":"overall hierarchy and placement","prompt":"English image prompt"}],"selected":0,"reason":"..."}"""


FREE_REVIEW = """
Keep the original visual idea, lettering and deliberate overlaps. Measurements
are advisory. Fix actual readability or visibility problems with minimal changes.
Keep all assets and copy. Return a complete plan. Report subjects as [left,top,right,bottom]
boxes in canvas pixels, [] for abstract art."""


def free_layout(assets, variants, photos, fonts):
    return f"""Design an original poster. Compose lettering and imagery together.
Expressive type and intentional overlap are welcome. Respect the brief. JSON only.
Canvas pixels from top left. Required: base hex, opacity 0-100, logo [x,y,width] at top,
{assets}lines [[field,wordCount,x,y,width,size,font,hex,left|center|right,optionalStyle]].
Each line consumes next words, 0 for remainder. All copy exactly once. Fits width by shrinking.
Fonts {', '.join(fonts)}. Optional logo_variant {', '.join(variants)}.
Optional rectangles [[x,y,w,h,hex,optionalStyle]], fades [[x,y,endX,endY,hex,opacity0to1]].
Style keys z, angle degrees CCW, pivot [x,y], shadow [dx,dy,blur,percent,hex],
rectangle radius, line uppercase true for display capitals, tracking (-100..500),
outline [1..6,hex], runs [[wordCount,font,hex]]. Preserve case-sensitive details.
photos objects: source 0 background or supplied 1..{photos}, box [x,y,w,h], focus [0..1,0..1],
ellipse, radius and style keys. Layers default photos 5, rectangles 10, logo/qr/portrait 20
(asset_z overrides), text 30. Set higher z for marks over shapes.
graphics objects: box, color, z, field for auto icon or SVG path in 0..100 with weight or fill true.
Optional edges list for a sloped or curved color field. Each object has side "top" or
"bottom", color hex, optional opacity 1-100 and z (default 8). depths are inward
distances in pixels from that edge, left to right: [left,right] for a slope or
[left,control1,control2,right] for a cubic curve. Keep endpoints clear of copy.
Optional foreground_z for segmented subject over type requires subjects [[left,top,right,bottom]]."""
