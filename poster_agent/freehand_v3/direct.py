"""Model-directed line placement with local copy and assets."""
import json
import math
import shutil
from copy import copy

from . import creative
from functools import partial
import httpx

from PIL import Image, ImageFont

from poster_agent.compile.compiler import _image_unit, _rect_unit
from poster_agent.compile.vc_client import VectorCraftSession
from poster_agent.ingest import load_brief
from poster_agent.layout.fonts import FontBook
from poster_agent.spec import Box

from .art import generate
from .planner import request, visual_request, with_deepseek
from .principles import ART_GUIDANCE, INK_GUIDANCE
from .typography import audit, guidance, regressions
from . import graphics
from .styling import OPTIONS, PhotoStyle, ShapeStyle, TextStyle

FONTS = {
    "semibold": ("Segoe UI", "Semibold"),
    "barlow": ("Barlow", "Regular"), "barlowBold": ("Barlow", "Bold"),
    "condensed": ("Barlow Condensed", "Regular"), "condensedBold": ("Barlow Condensed", "Bold"),
    "mont": ("Montserrat", "Regular"), "montBold": ("Montserrat", "Bold"),
    "sans": ("Segoe UI", "Bold"), "ui": ("Segoe UI", "Regular"),
    "light": ("Segoe UI", "Light"), "heavy": ("Impact", "Regular"),
    "mono": ("Consolas", "Bold"), "serif": ("Georgia", "Regular"),
    "book": ("Georgia", "Bold"), "ital": ("Georgia", "Italic"),
    "slant": ("Arial", "Bold Italic"), "bold": ("Arial", "Bold"),
}


def typeset(lines, fields, add, layers):
    def draw_text(params, options):
        if options.outline:
            radius, color = options.outline
            # Offset live text copies preserve editability in VectorCraft.
            for i in range(16):
                a = math.pi * i / 8
                offset = dict(params, color=color, x=params["x"]+round(radius*math.cos(a)),
                              y=params["y"]+round(radius*math.sin(a)))
                draw_text(offset, options.model_copy(update={"outline": None, "shadow": None}))
        ref = add("text.create", **params) + ".id"
        if options.tracking:
            add("text.setStyle", ids=[ref], tracking=options.tracking)
        options.apply(add, ref)

    book = FontBook()
    remaining = {key: value.split() for key, value in fields.items()}
    rows = []
    for line in lines:
        if len(line) not in (9, 10):
            raise ValueError("Expected nine line values and optional style")
        role, count, x, y, width, size, font, color, align = line[:9]
        options = TextStyle.model_validate(line[9] if len(line) == 10 else {})
        words = remaining[role]
        if not words or count < 0:
            raise ValueError(f"Invalid word count for {role}")
        count = min(count or len(words), len(words))
        text = " ".join(words[:count])
        if options.uppercase:
            text = text.upper()
        del words[:count]
        runs = options.runs or [(count, font, color)]
        if any(n <= 0 for n, _, _ in runs) or sum(n for n, _, _ in runs) != count:
            raise ValueError("Run counts must match the line")
        if len(runs) > 1 and options.angle and not options.pivot:
            raise ValueError("Rotated runs require a shared pivot")
        radius = options.outline[0] if options.outline else 0
        if options.outline and not 1 <= radius <= 6:
            raise ValueError("Outline width must be 1-6 pixels")
        parts = []
        pos = 0
        for n, key, tint in runs:
            family, style = FONTS[key]
            parts.append((" ".join(text.split()[pos:pos+n]), family, style, tint,
                          str(book.path(family, style))))
            pos += n
        for pt in range(int(size), 0, -1):
            cursor, measured = 0, []
            for part, family, style, tint, path in parts:
                face = ImageFont.truetype(path, pt)
                left, top, right, bottom = face.getbbox(part, anchor="ls")
                right += round((len(part)-1) * pt * options.tracking / 1000)
                measured.append((part, family, style, tint, cursor-left, top,
                                 cursor+right-left, bottom))
                cursor += right-left + round(face.getlength(" "))
            span = measured[-1][6] + 2*radius
            if span <= width:
                break
        else:
            raise ValueError(f"Cannot fit {role}")
        offset = {"left": 0, "center": 0.5, "right": 1}[align]
        start = round(x + (width-span)*offset) + radius
        baseline = y-min(m[5] for m in measured)+radius
        for part, family, style, tint, dx, *_ in measured:
            params = dict(text=part, x=start+dx, y=baseline, size=pt, font=family, style=style, color=tint)
            layers.append((options.z, partial(draw_text, params, options)))
        rows.append(dict(field=role, text=text, size=pt, requested=size,
                         ink=options.bounds(start-radius, y, start-radius+span,
                                            baseline+max(m[7] for m in measured)+radius)))
    missing = [key for key, words in remaining.items() if words]
    if missing:
        raise ValueError(f"Unplaced fields: {missing}")
    return rows


def commands(args, canvas, fields, plan, *, include_text=True, art_only=False):
    steps = []

    def add(command, **params):
        steps.append(dict(id=command, params=params))
        return f"${len(steps)-1}"

    def place(path, box):
        return add("file.place", path=str(path.resolve()), rect=box) + ".ids.0"

    def rectangle(x, y, width, height, color):
        add("draw_shape", shape="rectangle", x=x, y=y, width=width, height=height,
            fill=color, stroke="none")

    rectangle(0, 0, *canvas, plan["base"])
    if args.art:
        art = place(args.art, [0, 0, *canvas])
        add("object.setProps", ids=[art], opacity=plan["opacity"])
    layers = []
    for z, target, box in getattr(args, "graphics", []):
        layers.append((z, partial(place, target, box)))

    def draw_edge(target, box, opacity):
        ref = place(target, box)
        if opacity != 100:
            add("object.setProps", ids=[ref], opacity=opacity)

    for z, target, box, opacity in getattr(args, "edges", []):
        layers.append((z, partial(draw_edge, target, box, opacity)))
    asset_z = plan.get("asset_z", {})

    def draw_shape(rect, style):
        x, y, width, height, color = rect
        unit = _rect_unit("shape", dict(x=x, y=y, width=width, height=height),
                          color, radius=min(style.radius, width/2, height/2))
        draw_unit(unit, style)

    def draw_unit(unit, style):
        base = len(steps)
        commands, main = unit.emit(base)
        steps.extend(commands)
        style.apply(add, f"${base+main}.{unit.main_ref}")

    def draw_photo(style):
        sources = [args.art, *args.photo]
        x, y, width, height = style.box
        if style.source >= len(sources) or min(width, height) <= 0:
            raise ValueError("Invalid photo source or dimensions")
        if any(not 0 <= n <= 1 for n in style.focus):
            raise ValueError("Photo focus must be between 0 and 1")
        crop = "circle" if style.ellipse else "rounded" if style.radius else "cover"
        unit = _image_unit("photo", sources[style.source].resolve(), Box(x=x, y=y, w=width, h=height),
                           crop=crop, radius=min(style.radius, width/2, height/2), focus=style.focus)
        draw_unit(unit, style)

    # Reframed background occupies the same layer as the full-bleed artwork.
    photo_layers = list(plan.get("photos", []))
    if getattr(args, "balanced", False):
        from .balanced import reframed
        for photo in list(photo_layers):
            if reframed(plan, photo) or (art_only and photo.get("source") == 0):
                draw_photo(PhotoStyle.model_validate(photo))
                photo_layers.remove(photo)
    if art_only:
        return steps, []
    def draw_surface(s, target):
        if target:
            draw_edge(target, list(s.box), s.opacity)
            return
        x, y, w, h = s.box
        end = [x if s.axis == "y" else x+w, y if s.axis == "x" else y+h]
        stops = [dict(offset=i, color=c, opacity=1) for i, c in enumerate((s.color, s.end))]
        ref = add("shape.rectangle", x=x, y=y, width=w, height=h) + ".id"
        add("paint.setFill", ids=[ref], gradient=dict(kind="linear", start=[x,y], end=end, stops=stops))
        add("paint.setStroke", ids=[ref], none=True)
        if s.opacity < 100:
            add("object.setProps", ids=[ref], opacity=s.opacity)

    for s, target in getattr(args, "surfaces", []):
        layers.append((s.z, partial(draw_surface, s, target)))
    for x, y, u, v, color, alpha in plan.get("fades", []):
        stops = [dict(offset=0, color=color, opacity=alpha), dict(offset=1, color=color, opacity=0)]
        box = [0, 0, *canvas]
        if getattr(args, "balanced", False) and ((x == u) != (y == v)):
            # Bound the wash physically: the exporter can extend a gradient past its end.
            axis = int(x == u)
            start, end = (y, v) if axis else (x, u)
            edge = 0 if end > start else canvas[axis]
            if 0 <= start <= canvas[axis] and 0 <= end <= canvas[axis]:
                box[axis] = min(edge, end)
                box[axis+2] = abs(edge-end)
                if start != edge:
                    stops.insert(1, dict(offset=(start-edge)/(end-edge), color=color, opacity=alpha))
                if axis:
                    y = edge
                else:
                    x = edge
        ref = add("shape.rectangle", x=box[0], y=box[1], width=box[2], height=box[3]) + ".id"
        add("paint.setFill", ids=[ref], gradient=dict(kind="linear", start=[x,y], end=[u,v], stops=stops))
        add("paint.setStroke", ids=[ref], none=True)
    for photo in photo_layers:
        style = PhotoStyle.model_validate(photo)
        layers.append((style.z, partial(draw_photo, style)))
    for rect in plan.get("rectangles", []):
        if len(rect) == 5:
            layers.append((10, partial(rectangle, *rect)))
        elif len(rect) == 6:
            style = ShapeStyle.model_validate(rect[5])
            layers.append((style.z, partial(draw_shape, rect[:5], style)))
        else:
            raise ValueError("Expected five rectangle values and optional style")
    x, y, width = plan["logo"]
    if "foreground_z" in plan:
        layers.append((int(plan["foreground_z"]), partial(place, args.foreground, [0, 0, *canvas])))
    variant = plan.get("logo_variant", "original")
    mark = getattr(args, "variants", {"original": args.logo})[variant]
    with Image.open(mark) as logo:
        aspect = (args.logo_aspect if variant == "original" else None) or logo.width / logo.height
    if not getattr(args, "skip_logo", False):
        layers.append((asset_z.get("logo", 20), partial(place, mark, [x, y, width, width/aspect])))
    if args.qr:
        x, y, width = plan["qr"]
        layers.append((asset_z.get("qr", 20), partial(place, args.qr, [x, y, width, width])))

    def draw_portrait():
        x, y, width = plan["portrait"]
        with Image.open(args.subject) as image:
            w, h = image.size
        cx, cy, diameter = args.portrait_crop or (w/2, h/2, min(w,h))
        scale = width / diameter
        ref = place(args.subject, [x+width/2-cx*scale, y+width/2-cy*scale, w*scale, h*scale])
        mask = add("shape.ellipse", x=x, y=y, width=width, height=width) + ".id"
        add("object.clippingMask.make", ids=[ref, mask])

    if args.subject:
        layers.append((asset_z.get("portrait", 20), draw_portrait))
    rows = typeset(plan["lines"], fields, add, layers) if include_text else []
    for _, draw in sorted(layers, key=lambda layer: layer[0]):
        draw()
    if getattr(args, "design_overlay", None) and not art_only:
        place(args.design_overlay, [0, 0, *canvas])
    return steps, rows


def spatial_request(data, fields, plan):
    from .spatial import measurements
    rows = typeset(plan["lines"], fields, None, [])
    return dict(data, draft=plan, placement=measurements(plan, rows, data["canvas"]),
                typography=guidance(rows, plan, data["canvas"][0]))


def save(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf8")


async def run(args, parser):
    if args.previous or args.preview or args.feedback or args.repairs:
        parser.error("Direct mode accepts first drafts or saved plans")
    if args.portrait_crop and (not args.subject or args.portrait_crop[2] <= 0):
        parser.error("Supply --subject and a positive crop diameter")
    if args.logo_aspect is not None and args.logo_aspect <= 0:
        parser.error("Expected a positive logo aspect")
    if args.brief.suffix.lower() == ".json":
        data = json.loads(args.brief.read_bytes())
    else:
        brief = load_brief(args.brief / "brief.yaml" if args.brief.is_dir() else args.brief)
        if brief.partner_assets or len(brief.speakers) + bool(brief.chief_guest) > 1:
            parser.error("Direct mode supports one speaker and one logo")
        if any(p and p.asset for p in [brief.chief_guest, *brief.speakers]) and not args.subject:
            parser.error("Supply the speaker portrait with --subject")
        if brief.photo_assets and not (args.art or args.photo):
            parser.error("Select a supplied background with --art")
        data = request(brief)
        data["canvas"] = [data.pop("width"), data.pop("height")]
        with Image.open(args.logo) as logo:
            aspect = args.logo_aspect or logo.width / logo.height
        data["assets"] = f"Prominent top logo, aspect {aspect:.3f}:1."
        if args.subject:
            data["assets"] += " Circular portrait."
        if args.qr:
            data["assets"] += " Square QR code."
    width, height = data["canvas"]
    fields = json.loads(args.copy.read_bytes()) if args.copy else data["fields"]
    if fields.keys() != data["fields"].keys():
        parser.error("Local copy must match the brief field keys")
    assets = []
    if args.subject:
        assets.append("portrait: [x,y,diameter] for circular portrait")
    if args.qr:
        assets.append("qr: [x,y,width] for square QR code")
    instruction = LAYOUT.replace("ASSETS", "".join(asset + ", " for asset in assets))
    if args.photo:
        instruction += f" Available local photo numbers: 1 through {len(args.photo)} in command order."
    art_instruction = ART
    if args.knowledge:
        from .knowledge import guide
        art_instruction, instruction = guide(data, ART, instruction)
    instruction += creative.branding(args)
    args.integrate = creative.adaptive_kct(args)
    args.square_kct = args.integrate and args.logo.resolve() == (creative.KCT / "quadrangle.png").resolve()
    if args.integrate:
        instruction += (" Original horizontal logo adapts to light or dark surfaces in transparent navy or white. "
                        "Reserve clear space directly on the artwork without a dedicated logo bar.")
    if args.creative:
        art_instruction = creative.explore(art_instruction)
        minimum = (width + 29)//30
        instruction += creative.CREATIVE + graphics.OPTIONS + f"""
At this canvas width budget at least {minimum}px after fitting for supporting text,
including contacts. Break long lines by phrase before reducing type. Match repeated
items in weight, baseline rhythm and size. Give the action and headline distinct emphasis.
If a typography report is supplied, use its estimated widths to reflow undersized lines.
Preserve readable sizes. Line indices start at zero."""
    if args.spatial:
        from .spatial import FIRST, SECOND
        instruction += FIRST
    if args.creative_first:
        art_instruction = creative.FREE_ART
        instruction = creative.free_layout("".join(a+", " for a in assets), args.variants, len(args.photo), FONTS)
        SECOND = creative.FREE_REVIEW
    if args.balanced:
        from . import balanced
        data["copy_budget"] = balanced.copy_budget(data["fields"], data["canvas"])
        if data["copy_budget"]["density"] == "dense":
            data.setdefault("background_preference", "varied")
        art_instruction = balanced.art_brief(creative.FREE_ART)
        instruction = creative.free_layout("".join(a+", " for a in assets), args.variants, len(args.photo), FONTS)
        instruction = instruction.replace("Fits width by shrinking.", "Break long lines before fitting.")
        if args.integrate:
            mark = creative.KCT / "horizontal_navy.png"
            with Image.open(mark) as image:
                aspect = image.width / image.height
            args.variants["original"] = mark
            signature = (f" Use the transparent KCT signature ({aspect:.2f}:1, navy or white) "
                         "directly on a quiet part of the artwork. Align it with the headline. "
                         "Allow about 56% of canvas width when alone, 40-48% beside partners. "
                         "Leave breathing room above and below. No tile, plate or logo bar.")
            data["logo_placement"] = "Use this geometry instead of the source logo shape." + signature
            instruction += signature
        else:
            instruction += (" Reserve a calm top area for a prominent logo visible on a phone. "
                            "For horizontal institutional marks allow 40-46% of canvas width, "
                            "with clear space below.")
        instruction += " Keep detailed textures away from small copy."
        instruction += balanced.guidance(width, args) + balanced.COMPOSE
        if args.no_art:
            instruction += balanced.NO_ART
            art_instruction = ""
        if args.knowledge:
            art_instruction, instruction = guide(data, art_instruction, instruction)
        SECOND = balanced.TYPE_REVIEW if args.no_art else balanced.REVIEW
    if args.contract:
        print(art_instruction, instruction, json.dumps(data, indent=2))
        return
    if not args.no_art and not args.art and not (args.generate_at and args.deepseek):
        parser.error("Supply --art or use --generate-at with --deepseek")
    paths = [path.resolve() for path in (args.logo, args.subject, args.qr, args.art, args.plan, args.compare_plan, *args.variants.values(), *args.photo) if path]
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing file {path}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.balanced:
        save(out / "copy_budget.json", data["copy_budget"])
    design = getattr(args, "background_design", False)
    repairs = []
    rejected_concept = False
    guided = bool(design and args.generate_at)
    if guided:
        from . import direction_review, critic
        original_brief = dict(data)
        judge = critic.client(args.critic)
        def build_canvas(folder, seed, rejection=None):
            brief = dict(original_brief)
            if rejection:
                brief["rethink"] = rejection
            return direction_review.build(brief, art_instruction, folder, with_deepseek,
                                          judge, generate, args.generate_at, seed)
    if design:
        from . import background_designer as designer
        early = out / "background_design"
    if guided:
        args.art, data = build_canvas(early, args.seed)
        original_canvas = args.art
    elif args.generate_at:
        direction, usage = with_deepseek(lambda llm: llm.generate_json(
            art_instruction, json.dumps(data), temperature=0.85))
        save(out / "direction.json", dict(direction=direction, usage=usage))
        args.art = out / "background.png"
        if args.creative:
            if args.creative_first or args.balanced:
                exploration = creative.ArtSelection.model_validate(direction)
                data = dict(data, **exploration.handoff())
                instruction += (" Use title_interaction as a starting point. Adapt it to the actual "
                                "artwork. Keep the headline editable and legible.")
            else:
                exploration = creative.Exploration.model_validate(direction)
                data = dict(data, design_concept=exploration.concepts[exploration.selected].direction)
            direction = exploration.concepts[exploration.selected].model_dump()
        if args.balanced and direction.get("artwork") == "none":
            args.art = args.generate_at = None
            args.no_art = True
            instruction += balanced.NO_ART
            SECOND = balanced.TYPE_REVIEW
        else:
            prompt = direction["prompt"]
            generate(prompt, args.seed, round(height*1080/width), args.generate_at, args.art)
    if design and not guided:
        spec = designer.prepare(data, early, with_deepseek, source=args.art)
        args.art = designer.compose(spec, early, args.art)
        original_canvas = args.art
        args.no_art = False
        data["background_identity"] = dict(identity=spec.identity, reading_space=spec.reading_space)
    if design:
        instruction = instruction.replace(balanced.NO_ART, "")
        instruction += (" The image is the designed canvas. Follow background_identity, adapting "
                        "to visible geometry. Let the visual idea shape headline rhythm and alignment. "
                        "Place the supplied mark directly in the designed top space with at least "
                        "1.5% of canvas width as inset. Preserve the silhouette. Avoid adding a logo bar.")
        SECOND = balanced.REVIEW
    if args.art and args.deepseek and args.creative and not args.creative_first:
        from .palette import GUIDE, palette
        colors = palette(args.art)
        save(out / "palette.json", colors)
        data = dict(data, art_palette=colors)
        if not args.balanced:
            instruction += GUIDE
    if args.deepseek:
        preview = args.art
        layout_instruction = instruction
        if args.balanced and args.art:
            preview, framing = balanced.canvas_preview(args.art, data["canvas"], out)
            instruction += framing
        if args.start_plan:
            plan = json.loads(args.start_plan.read_bytes())
            usage = {"source":"saved plan"}
        else:
            plan, usage = with_deepseek(lambda llm: visual_request(llm, instruction, data, [preview] if preview else []))
        save(out / "usage.json", usage)
    else:
        plan = json.loads(args.plan.read_bytes())
    compare = args.compare_plan or (args.deepseek and args.spatial)
    if compare:
        save(out / "first.json", plan)
        results = {}
        reviewer = None
        route = "standard"
        if args.critic:
            from . import critic
            reviewer = judge if guided else critic.client(args.critic)
        if args.deepseek:
            save(out / "first_usage.json", usage)
            feedback = spatial_request(data, fields, plan)
            if args.creative_first:
                from .palette import palette
                feedback["art_palette"] = palette(args.art)
                save(out / "palette.json", feedback["art_palette"])
                if args.knowledge:
                    SECOND += guide(data, "", "")[1]
            if args.balanced:
                feedback["edge_review"] = balanced.edge_review(plan, data["canvas"])
                feedback["reading_space"] = balanced.reading_space(plan, feedback["placement"]["ink"], data["canvas"])
                feedback["asset_issues"] = balanced.asset_issues(args, plan, data["canvas"], feedback["placement"]["ink"])
                feedback["image_visibility"] = balanced.visibility(plan, data["canvas"], feedback["placement"]["ink"])
                save(out / "first_visibility.json", feedback["image_visibility"])
            save(out / "first_spatial.json", feedback["placement"])
            images = [preview] if preview else []
            if args.visual_review:
                first = out / "first"
                first.mkdir()
                try:
                    results["first"] = await render_candidate(args, data, fields, plan, first, paths)
                except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
                    save(first / "error.json", {"error": str(exc)})
                    SECOND += "\nDraft export failed. Repair the plan using the measurements."
                else:
                    images.append(first / "poster.png")
                    feedback["rendered"] = {key: json.loads((first / f"{key}.json").read_bytes())
                                            for key in ("typography", "visibility", "assets", "logo", "background_review")
                                            if (first / f"{key}.json").exists()}
                    feedback["rendered"]["alternatives"] = balanced.alternatives(
                        first, plan, feedback["placement"]["ink"], results["first"][1])
                    save(first / "alternatives.json", feedback["rendered"]["alternatives"])
                    if preview:
                        SECOND += balanced.VISUAL_REVIEW
                    SECOND += ("\nInspect quiet_vertical_ranges_pct on the rendered draft. Where a broad "
                               "flat area disconnects the details, carry a tone or motif through it. "
                               "Preserve intentional negative space and local contrast.")
                    if reviewer:
                        critique = critic.record(out, "critique", reviewer,
                            lambda: critic.review(reviewer, data, first/"poster.png", can_generate=bool(args.generate_at)))
                        if design and feedback["rendered"].get("background_review", {}).get("flat_dark"):
                            critique = critic.require_variation(critique)
                        if critique:
                            route = critic.route(critique, results["first"][0], bool(args.generate_at))
                            if design:
                                rejected_concept = any(i["area"] == "concept" and i["severity"] == "high"
                                                       for i in critique["issues"])
                                repairs = designer.repair_issues(critique, route)
                            task = critic.revision_brief(critique, route)
                            feedback["independent_review"] = task
                            save(out/"revision_brief.json", task)
                            save(out/"route.json", dict(requested=critique["route"], applied=route))
                            if route == "major":
                                SECOND = ("\nRecompose freely on the supplied artwork. Address independent_review "
                                          "as design feedback. Preserve strengths and exact copy. Return a complete "
                                          "new plan." + (" Image 1 is the artwork, image 2 the prior poster." if preview else ""))
                            elif route == "minor":
                                SECOND += "\nAddress independent_review with targeted changes. Local legibility takes priority."
                            SECOND += ("\nUse the impact and desired outcome to choose your own feasible edits. "
                                       "Suggestions are optional. Solve the highest impact issue first. Check the result against each desired outcome. Preserve exact copy, subject framing and unaffected strengths.")
            if args.balanced and feedback["typography"]["recompose"]:
                if route == "accept":
                    route = "minor"
                    save(out/"route.json", dict(requested="accept", applied=route, reason="type fit"))
                SECOND += balanced.REFLOW
            if args.no_art:
                SECOND += "\nThere is no source image. Any attached image is the prior poster only."
            try:
                revision = None
                if route == "regenerate" and guided:
                    args.art, feedback = build_canvas(out/"replacement_design", args.seed+2,
                        [i["desired_outcome"] for i in task["issues"]])
                    preview, framing = balanced.canvas_preview(args.art, feedback["canvas"], out)
                    images = [preview]
                    feedback["art_palette"] = palette(args.art)
                    instruction = layout_instruction
                    SECOND = framing + "\nCompose anew for this replacement artwork. Return the complete plan."
                elif route == "regenerate":
                    replacement = out/"replacement.png"
                    fresh, art_usage = with_deepseek(lambda llm: llm.generate_json(
                        creative.FREE_ART, json.dumps(dict(data, independent_review=task)), temperature=.85))
                    exploration = creative.ArtSelection.model_validate(fresh)
                    save(out/"replacement_direction.json", dict(direction=fresh, usage=art_usage))
                    generate(exploration.concepts[exploration.selected].prompt, args.seed+1,
                             round(height*1080/width), args.generate_at, replacement)
                    args.art = replacement
                    preview, framing = balanced.canvas_preview(replacement, data["canvas"], out)
                    images = [preview]
                    feedback = dict(data, **exploration.handoff(), art_palette=palette(replacement),
                                    independent_review=task)
                    instruction = layout_instruction
                    SECOND = framing + "\nCompose anew for this replacement artwork. Return the complete plan."
                if route != "accept":
                    revision, usage = with_deepseek(
                        lambda llm: visual_request(llm, instruction + SECOND, feedback, images))
                    usage["input_images"] = len(images)
                    save(out / "revision_usage.json", usage)
            except (ValueError, RuntimeError, OSError, httpx.HTTPError, KeyError, IndexError, TypeError) as exc:
                save(out / "revision_error.json", {"error": type(exc).__name__})
                revision = None
        else:
            try:
                revision = json.loads(args.compare_plan.read_bytes())
            except ValueError as exc:
                save(out / "revision_error.json", {"error": str(exc)})
                revision = None
        # Share protected regions only when artwork registration is unchanged.
        regions = plan.get("subjects") or (revision.get("subjects") if isinstance(revision, dict) else None)
        if route == "regenerate" or (args.balanced and isinstance(revision, dict)
                                     and balanced.framing(plan) != balanced.framing(revision)):
            regions = None
        if "first" in results and regions and not plan.get("subjects"):
            first = out / "first"
            visibility = balanced.image_audit(dict(plan, subjects=regions), data["canvas"], args.art, first)
            save(first / "visibility.json", visibility)
            old, report = results["first"]
            penalty = balanced.visibility_penalty(visibility)
            results["first"] = (*old[:2], penalty, old[3]), report
        for name, candidate in (("first", plan), ("revision", revision)):
            if name == "revision" and route == "accept":
                continue
            folder = out / name
            if name == "first" and args.visual_review:
                continue
            folder.mkdir()
            try:
                if not isinstance(candidate, dict):
                    raise ValueError("Expected a plan object")
                results[name] = await render_candidate(args, data, fields, candidate, folder, paths, regions)
            except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
                save(folder / "error.json", {"error": str(exc)})
                print(f"Could not render {name}: {exc}")
        if not results:
            raise ValueError(f"No renderable draft in {out}")
        if design:
            status = "skipped"
            if repairs and "revision" in results:
                status = "unchanged"
                late = out / "background_repair"
                try:
                    if designer.refine(out/"revision", late, with_deepseek,
                                       data["background_identity"], repairs):
                        updated = copy(args)
                        updated.design_overlay = late / "overlay.png"
                        candidate = late / "candidate"
                        candidate.mkdir()
                        scored = await render_candidate(updated, data, fields, revision, candidate,
                                                        [*paths, updated.design_overlay], regions)
                        status = "rejected"
                        if all(a <= b for a,b in zip(scored[0], results["revision"][0])):
                            for file in candidate.iterdir():
                                if file.is_file():
                                    shutil.copyfile(file, out/"revision"/file.name)
                            results["revision"] = scored
                            status = "applied to revision"
                except (ValueError, RuntimeError, OSError, httpx.HTTPError, KeyError, IndexError, TypeError) as exc:
                    status = "fallback " + type(exc).__name__
            save(out/"background_status.json", dict(status=status, findings=repairs))
        shrink = []
        if len(results) == 2:
            shrink = regressions(results["first"][1], results["revision"][1])
        # Decorative contact with the image is advisory in creative-first mode.
        rank = 2 if args.creative_first else 4 if args.balanced else 3
        winner = min(results, key=lambda name: results[name][0][:rank])
        if shrink and results["first"][0][0] <= results["revision"][0][0]:
            winner = "first"
        local_winner = winner
        selection_reason = "local ranking"
        if reviewer and route != "standard" and len(results) == 2:
            candidates = {k:out/k/"poster.png" for k in results}
            verdicts = []
            for flip in (False, True):
                verdict = critic.record(out, f"comparison_{int(flip)}", reviewer,
                    lambda: critic.compare(reviewer, data, candidates, reverse=flip))
                if not verdict:
                    break
                verdicts.append(verdict)
            winner, selection_reason = critic.decision(winner, verdicts, {k:v[0] for k,v in results.items()}, shrink)
        if design:
            eligible = [name for name in results
                        if not (rejected_concept and name == "first")
                        and not designer.read(out/name, "background_review")["flat_dark"]]
            if winner not in eligible:
                if not eligible:
                    raise ValueError("No draft cleared concept and dark-field checks. Drafts retained for review.")
                alternative = eligible[0]
                if results[alternative][0][:2] > results[winner][0][:2] or (alternative == "revision" and shrink):
                    raise ValueError("Background repair risks readability. Drafts retained for review.")
                winner, selection_reason = alternative, "cleared concept and dark-field checks"
        save(out / "selection.json", dict(selected=winner, reason=selection_reason, local_winner=local_winner, route=route, smaller_fields=shrink,
             scores={k: v[0] for k, v in results.items()},
             priority=["critical", "typography", "visibility", "consistency"] if args.balanced else
                      ["critical", "typography", "spatial"][:rank], tie="first"))
        if design:
            selected_art = args.art if route == "regenerate" and winner == "revision" else original_canvas
            if (out/"background.png").exists():
                shutil.copyfile(out/"background.png", early/"source.png")
            shutil.copyfile(selected_art, out/"background.png")
        creative.comparison(out, results, winner)
        for path in (out / winner).iterdir():
            if path.is_file():
                shutil.copyfile(path, out / path.name)
        report = results[winner][1]
        print(f"Selected {winner}. See {out / 'selection.json'}")
    else:
        _, report = await render_candidate(args, data, fields, plan, out, paths)
    if args.balanced:
        fit_path = out / "type_fit.json"
        if fit_path.exists() and json.loads(fit_path.read_bytes())["recompose"]:
            message = "Draft needs recomposition. See type_fit.json for affected lines."
            if args.deepseek or args.readable:
                parser.error(message)
            print(message)
        issues = json.loads((out / "assets.json").read_bytes())
        if issues:
            parser.error("Draft retained for review. " + ", ".join(issues))
        if (out / "spatial.json").is_file():
            for warning in json.loads((out / "spatial.json").read_bytes()).get("reading_space", []):
                if args.readable:
                    parser.error("Draft retained for review. " + warning)
                print("Review reading space:", warning)
    flagged = [r for r in report if r["issues"]]
    if flagged:
        message = f"Draft saved. Review {len(flagged)} lines in {out / 'typography.json'}"
        if args.readable:
            parser.error(message)
        print(message)
    print(out / "poster.png")


async def render_candidate(args, data, fields, plan, out, paths, regions=None):
    if not args.art and (plan.get("subjects") or "foreground_z" in plan or
                         any(p.get("source") == 0 for p in plan.get("photos", []))):
        raise ValueError("A source image is required for subject boxes, cutouts and source 0 photos")
    placement = {"review": []}
    if args.balanced and plan.get("reading_field") is not None:
        from . import balanced
        save(out / "requested_plan.json", plan)
        plan = balanced.reading_field(plan, typeset(plan["lines"], fields, None, []), data["canvas"])
    save(out / "plan.json", plan)
    width, height = data["canvas"]
    args = copy(args)
    args.graphics = graphics.prepare(plan, fields, out)
    args.surfaces = graphics.prepare_surfaces(plan, data["canvas"], out)
    args.edges = graphics.prepare_edges(plan, data["canvas"], out)
    if "foreground_z" in plan:
        args.foreground = out / "foreground.png"
        creative.foreground(args.art, data["canvas"], plan.get("subjects", []), args.foreground)
    steps, rows = commands(args, (width, height), fields, plan)
    save(out / "lines.json", rows)
    metrics = guidance(rows, plan, width)
    save(out / "type_fit.json", metrics)
    if args.spatial:
        from .spatial import measurements
        placement = measurements(plan, rows, data["canvas"])
        placement["review"].extend(metrics["consistency"])
        if args.balanced:
            from . import balanced
            placement["reading_space"] = balanced.reading_space(plan, placement["ink"], data["canvas"])
            placement["edge_review"] = balanced.edge_review(plan, data["canvas"])
        save(out / "spatial.json", placement)
    args.variants = dict(args.variants)
    roots = {path.parent for path in paths}
    if args.art:
        roots.add(args.art.resolve().parent)
    async with VectorCraftSession([out, *roots]) as vc:
        if args.balanced:
            crops = balanced.framing(plan)
            if crops:
                source, _ = commands(args, (width, height), fields, plan, art_only=True)
                await vc.command("file.new", name="Reframed art", width=width, height=height)
                await vc.batch(source)
                await vc.export(out / "reframed.png")
        variant = plan.get("logo_variant", "original")
        adaptive = args.integrate and variant == "original"
        logo_report = dict(selected=variant, requested=plan["logo"], position=plan["logo"])
        if adaptive or args.balanced:
            args.skip_logo = True
            surface, _ = commands(args, (width, height), fields, plan, include_text=False)
            await vc.command("file.new", name="Logo surface", width=width, height=height)
            await vc.batch(surface)
            await vc.export(out / "surface.png")
            args.skip_logo = False
        if adaptive:
            if args.square_kct:
                choice, scores, position = creative.from_square(out / "surface.png", plan, rows, data["canvas"])
            else:
                choice, scores, position = creative.locate_mark(out / "surface.png", plan, rows, data["canvas"], prominent=True)
            logo_report["supplied"] = args.logo.name
            logo_report.update(selected=choice or "original", contrast=scores, position=position)
            plan = dict(plan, logo=position)
            save(out / "plan.json", plan)
            args.variants["original"] = creative.KCT / f"horizontal_{choice}.png" if choice else args.logo
            steps, rows = commands(args, (width, height), fields, plan)
        backdrop, _ = commands(args, (width, height), fields, plan, include_text=False)
        await vc.command("file.new", name="Backdrop", width=width, height=height)
        await vc.batch(backdrop)
        await vc.export(out / "backdrop.png")
        await vc.command("file.new", name=out.name, width=width, height=height)
        await vc.batch(steps)
        await vc.export(out / "poster.png")
        await vc.export(out / "poster.vectorcraft")
    report = audit(plan, rows, out / "backdrop.png", out / "poster.png")
    if args.balanced:
        save(out / "background_review.json", balanced.background_review(out / "surface.png"))
    if adaptive or args.balanced:
        logo_report["phone"] = creative.phone_mark(out/"poster.png", out/"surface.png",
            args.variants[variant], plan["logo"], args.logo_aspect if variant == "original" else None)
        if (adaptive and args.square_kct and not choice and not args.photo
                and plan["logo"][2] < .20 * width):
            logo_report["phone"]["issues"].append(
                "Small standalone KCT tile. Reserve clear space above the headline for the horizontal signature.")
        save(out/"logo.json", logo_report)
    save(out / "typography.json", report)
    if args.balanced:
        from . import balanced
        issues = balanced.asset_issues(args, plan, data["canvas"], placement["ink"])
        issues.extend(logo_report["phone"]["issues"])
        save(out / "assets.json", issues)
        visibility = balanced.image_audit(dict(plan, subjects=regions or plan.get("subjects")),
                                          data["canvas"], args.art, out)
        save(out / "visibility.json", visibility)
        critical, typography, exposure, consistency = balanced.score(report, placement, issues, visibility)
        # Existing typography checks already penalize undersized lines.
        compressed = len(metrics["recompose"]) - len(metrics["undersized"])
        return (critical, typography + compressed, exposure, consistency), report
    return creative.score(report, placement, advisory=args.creative_first), report


ART = ART_GUIDANCE + "\n" + """Art-direct the background for a university poster based on this brief.
Return only JSON {"prompt":"your English FLUX image prompt"}. Fill the specified canvas.
Lettering and supplied assets will be added separately. Generate only unlettered artwork.
Do not include personal information or actual event copy in the prompt."""

LAYOUT = INK_GUIDANCE + "\n" + """Plan a finished university poster from this brief and your generated background. Independently choose the composition, typography and colors. Return only JSON. Pixel coordinates from top left. Required keys:
logo: [x,y,width] for the supplied logo at top, ASSETSopacity: background image percent 0-100 over base: "#RRGGBB".
fades: optional list of [startX,startY,endX,endY,"#RRGGBB",opacityFraction] full canvas linear gradients fading to transparent.
rectangles: optional list of [x,y,width,height,"#RRGGBB"].
lines: list of [fieldKey,numberOfWords,x,y,width,fontSize,fontKey,"#RRGGBB","left|center|right"]. Each row consumes the next numberOfWords from that field in order, 0 means the entire remainder. All copy exactly once. Each row is a single line, x and y are the left and top of its alignment span, width is the maximum width in pixels. Size in pixels may shrink to fit width. No wrapping or automatic repositioning. Fonts: sans=Segoe UI Bold, ui=Segoe UI, light=Segoe UI Light, heavy=Impact, mono=Consolas Bold, serif=Georgia, book=Georgia Bold, ital=Georgia Italic, slant=Arial Bold Italic, bold=Arial Bold.""" + OPTIONS + """
Font keys also include semibold
(Segoe UI Semibold), barlow and barlowBold, condensed and condensedBold (Barlow
Condensed), mont and montBold (Montserrat)."""

