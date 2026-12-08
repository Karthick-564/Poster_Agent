"""Option 2 (freedom): LLM-centered poster designer using a local multimodal model (e.g. Qwen3-VL-32B) directly inside VectorCraft.

No rigid templates, no forced look overrides, no layout-solver stack:
  1. Phase 1 (VLM -> unload): decide whether background art / hero cutout / person framing is needed, and write art direction.
  2. Phase 2 (ComfyUI / local matte -> free GPU): generate imagery and prep supplied photos + QR vector.
  3. Phase 3 (VLM + VectorCraft MCP + measurement tools): the VLM sees the canvas, brand, brief, and art image, draws directly
     with VectorCraft commands/shapes/paths/effects, inspects exported PNG previews visually, and refines against measured checks.
"""
from __future__ import annotations

import asyncio
import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from poster_agent.agent_tools import poster_tools as pt
from poster_agent.assets import ArtDirection, AssetGenerator, ComfyClient, GenInfo
from poster_agent.assets.matting import cutout
from poster_agent.assets.person import frame_person
from poster_agent.assets.prompts import CalmLayout
from poster_agent.checks import ocr, pixels
from poster_agent.checks.emptiness import measure_emptiness
from poster_agent.compile.vc_client import ROOT, VectorCraftError, VectorCraftSession, WatchConfig
from poster_agent.ingest import Brief, InventoryItem
from poster_agent.layout.base import resolve_color
from poster_agent.layout.qr import qr_svg
from poster_agent.llm.ollama_agent import OllamaVisionLLM, ToolResult
from poster_agent.llm.tokenharbor import TokenHarborLLM
from poster_agent.spec import AssetKind, AssetRef, Box, CanvasSpec
from poster_agent.spec.brand import BrandProfile
from poster_agent.spec.formats import MM_TO_PT

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s|,;]+", re.I)


class _ArtSpec(BaseModel):
    description: str
    subject: str = ""
    composition: str = ""
    devices: str = ""
    color_roles: str = ""
    style: str = ""
    lighting: str = ""
    medium: str = "digital illustration"
    tone: str = "dark"
    palette: list[str] = Field(default_factory=list)


class _HeroSpec(BaseModel):
    id: str = "hero_cutout"
    subject: str
    aspect: str = "1:1"


class _PhotoPrep(BaseModel):
    asset_id: str
    framing: str | None = None  # face | head | head_and_shoulders | half_body
    cutout: bool = False


class _AssetPlan(BaseModel):
    background_art: _ArtSpec | None = None
    hero_cutout: _HeroSpec | None = None
    photo_prep: list[_PhotoPrep] = Field(default_factory=list)
    rationale: str = ""


ASSET_SYSTEM = """You are the art director of an institutional event-poster designer.
Decide whether this event poster needs generated imagery (and/or framing/matting of supplied photos) BEFORE layout begins.

Rules:
- Keep `background_art` null if a clean solid/gradient/vector composition suits the brief better (or if no generation is requested).
- If `background_art` is used: imagery only (objects, architecture, atmosphere, lighting). NEVER mention text, letters, typography,
  words, logos, brands, people, faces or students, and never use quotation marks or apostrophes.
- Specify `composition` with clear calm space where poster typography will sit later (e.g. "focal hardware in the upper center,
  calm deep navy space across the lower half").
- Declare `hero_cutout` (a single isolated object) only when no supplied photo exists and a distinct cutout object would anchor the design.
- Never generate or alter people photos or logos; for supplied photos in `ASSET INVENTORY`, you may request `framing`
  (face | head | head_and_shoulders | half_body) and/or `cutout` (true to remove background).

Return one JSON object:
{
  "background_art": null or {"description": str, "subject": str, "composition": str, "devices": str, "color_roles": str, "style": str, "lighting": str, "medium": str, "tone": "dark|light", "palette": ["#hex", ...]},
  "hero_cutout": null or {"id": str, "subject": str, "aspect": "1:1|4:5|3:4|16:9|9:16"},
  "photo_prep": [{"asset_id": str, "framing": "face|head|head_and_shoulders|half_body"|null, "cutout": bool}],
  "rationale": str
}"""


DESIGNER_SYSTEM = """You are a senior graphic designer creating an institutional event poster directly inside VectorCraft.
There is NO automatic layout engine: YOU control the entire visual composition, typography, layering, shapes, gradients, and spacing.

HARD GUARDRAILS
1. VERBATIM COPY: Every printed word MUST come from BRIEF (exact words; you may change letter case). Never invent taglines,
   dates, prices, or extra copy. Every field in BRIEF (title, organizer, tagline, theme/extra lines, date, time, venue,
   speakers, cta, contact_lines) MUST appear on the poster. Short structural headers like DATE / VENUE / HIGHLIGHTS are allowed.
2. INSTITUTION LOGO: Place the brand's logo file (`file.place`) unaltered inside the canvas safe margins with at least
   `clear_space_pt` clearance around it (from canvas edges and all other elements). Do NOT exceed `max_width_pct` or `max_height_pct`.
   If `solid_field` is true (e.g. a navy square/rectangle artwork), place it directly without wrapping it in a contrasting box;
   if placed on a gradient or photo, match a solid header band behind it or pick a light/clean area.
3. FORBIDDEN GROUNDS: Never use palette colors listed in `forbidden_grounds` as a full background or large fill (accents/rules/small pills are fine).
4. LEGIBILITY, LOGO CLEARANCE & MARGINS: Keep all text inside `safe_box`, with WCAG contrast >= 3.0 for large display text (>= 24pt) and >= 4.5 for body text.
   NEVER place any text, QR code, or cutout inside the logo's bounding box + `clear_space_pt` margin around it (start headlines cleanly below `logo_y + logo_h + clear_space_pt`, or well to the right of a compact top-left logo).
   If `background_art` is provided, Step 1 MUST place `background_art.path` full-bleed at `[0, 0, width_pt, height_pt]` and NEVER cover it with an opaque full-canvas rectangle; keep text inside `calm_rectangles` and away from `subject_center_pt` (or add a translucent dark/light panel or gradient scrim behind text). Never overlap text with other text, QR codes, or cutouts.
5. EDIT EXISTING OBJECTS — NEVER DUPLICATE: Every created object has an `id`. When fixing contrast, position, or style after
   `check_and_preview()`, NEVER call `text.create` or `file.place` again at the same spot (that stacks duplicates!). Instead, call
   `vc_command` with `text.setStyle` (`{"ids": [id], "fill": "#ffffff"}`), `object.move` (`{"ids": [id], "dx": 0, "dy": 200}`), or
   `edit.clear` (`{"ids": [id]}`). Always use `text_nodes` bounds from `check_and_preview()` when adjusting positions. Always use raw characters like `&` (never HTML entities like `&amp;`).
6. VISUAL DESIGN FREEDOM: Design like a studio creative director — bold asymmetric or balanced editorial layouts, two-tone / accent headlines,
   keyline frames, subtle geometric dividers, translucent cards or gradient scrims over art, clean footer bars, and QR codes on a clean light pad. Make the real event title clearly the dominant hero (never let a standalone year like "2026" dwarf the real event name!).
7. FINISH ONCE PASSED: Keep refining and calling `check_and_preview()` until `"passed"` is `true` and the rendered PNG looks balanced and clean. As soon as `"passed"` is `true` and no visual defects remain in the PNG, STOP calling tools and reply immediately with a brief final summary.

VECTORCRAFT CHEATSHEET (document is ALREADY open at canvas width x height in pt; y=0 is top)
- `vc_batch` chains steps with `$N.id` or `$N.ids.0` (0-based index inside that batch). Inside `vc_batch`, use step ids `"draw_shape"`, `"draw_path"`, `"apply_effect"`, `"file.place"`, `"text.create"`, `"object.setProps"` (never `"vc_draw_shape"`/`"vc_draw_path"`):
  * Solid rect: `{"id": "draw_shape", "params": {"shape": "rectangle", "x": 0, "y": 0, "width": 1080, "height": 1920, "fill": "#1e2842", "stroke": "none", "name": "bg"}}`
  * Gradient fill (wrap inside `{"gradient": ...}`): `{"id": "draw_shape", "params": {"shape": "rectangle", "x": 0, "y": 0, "width": 1080, "height": 400, "fill": {"gradient": {"kind": "linear", "start": [0, 0], "end": [0, 400], "stops": [{"offset": 0.0, "color": "#1e2842", "opacity": 1.0}, {"offset": 1.0, "color": "#1e2842", "opacity": 0.0}]}}, "stroke": "none", "name": "scrim"}}`
  * Place image/logo/SVG: `{"id": "file.place", "params": {"path": "<abs path>", "rect": [x, y, w, h]}}` followed by `{"id": "object.setProps", "params": {"ids": ["$0.ids.0"], "name": "logo"}}`
  * Text (`text.create` accepts ONLY `{x, y, text, font, style, size, color, justify, area}` — NEVER pass `name`, `tracking`, or `leading` inside `text.create`!):
    `{"id": "text.create", "params": {"x": 60, "y": 320, "text": "LINE ONE\nLINE TWO", "font": "Montserrat", "style": "ExtraBold", "size": 96, "color": "#ffffff", "justify": "left", "area": {"width": 960, "height": 240, "fit": "autoHeight"}}}`
  * Styled sub-ranges / leading / tracking (optional step in `vc_batch` right after `text.create`, where `$N.id` is that text object):
    `{"id": "text.setStyle", "params": {"ids": ["$N.id"], "leading": 106, "tracking": 40}}` (or pass `"start": byte_from, "end": byte_to, "fill": "#85cebd"` to tint one line/word in a multi-line block with zero bbox overlap!)
  * When stacking separate headline `text.create` boxes vertically, space `y` by at least `1.25 * size` so glyph boxes never touch.
  * Delete wrong objects: `vc_command("edit.clear", {"ids": [id]})`.
  * Circular crop mask: place image -> `draw_shape` (`shape: "ellipse"`, same box) -> `object.clippingMask.make` with `ids: ["$0.ids.0", "$1.id"]`.
- Keep your internal reasoning VERY concise (under 120 words per turn) and move fast:
  1. Turn 1: Measure ALL text blocks in parallel (`fit_text` + `measure_text`) AND inspect sizes.
  2. Turn 2: Build the full poster in 1–2 `vc_batch` calls (background, shapes/scrims, logo, text blocks, QR/cutouts).
  3. Turn 3+: Call `check_and_preview()` to inspect the rendered PNG and fix any reported or visual issues (`edit.clear` / `object.move` / `text.setStyle`), then call `check_and_preview()` again until `"passed": true`."""


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "measure_text",
            "description": "Measure exact wrapped lines, widest line (pt), and block height (pt) for a text string in a real brand font.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "font_family": {"type": "string"},
                    "font_style": {"type": "string", "description": "e.g. Regular, Bold, ExtraBold, Light"},
                    "size_pt": {"type": "number"},
                    "width_pt": {"type": "number"},
                    "tracking": {"type": "number", "description": "1/1000 em, default 0"},
                    "leading": {"type": "number", "description": "line-height multiplier, default 1.2"},
                },
                "required": ["text", "font_family", "font_style", "size_pt", "width_pt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fit_text",
            "description": "Find the largest font size (pt) where text fits within width_pt in at most max_lines lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "font_family": {"type": "string"},
                    "font_style": {"type": "string"},
                    "width_pt": {"type": "number"},
                    "max_lines": {"type": "integer"},
                    "max_size_pt": {"type": "number"},
                    "min_size_pt": {"type": "number"},
                    "tracking": {"type": "number"},
                    "leading": {"type": "number"},
                },
                "required": ["text", "font_family", "font_style", "width_pt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "contrast_on_art",
            "description": "Measure WCAG contrast ratio of text_color_hex over an image region (x, y, w, h in pt).",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {"type": "string"},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "w": {"type": "number"},
                    "h": {"type": "number"},
                    "text_color_hex": {"type": "string"},
                },
                "required": ["image_path", "x", "y", "w", "h", "text_color_hex"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vc_batch",
            "description": "Execute multiple VectorCraft steps atomically. Each step is {'id': command_or_draw_shape_or_draw_path, 'params': {...}}. Reference earlier step results via '$N.id' or '$N.ids.0'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"id": {"type": "string"}, "params": {"type": "object"}},
                            "required": ["id"],
                        },
                    },
                    "atomic": {"type": "boolean"},
                },
                "required": ["steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vc_command",
            "description": "Run one VectorCraft command (e.g. text.create, text.setStyle, file.place, paint.setFill, object.setProps, object.move, edit.clear, object.group, object.clippingMask.make).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "params": {"type": "object"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vc_draw_shape",
            "description": "Draw a shape (rectangle, ellipse, polygon, star, line) with fill, stroke, radius, opacity, and name in one call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "shape": {"type": "string", "enum": ["rectangle", "ellipse", "polygon", "star", "line"]},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "width": {"type": "number"},
                    "height": {"type": "number"},
                    "radius": {"type": "number"},
                    "x1": {"type": "number"},
                    "y1": {"type": "number"},
                    "x2": {"type": "number"},
                    "y2": {"type": "number"},
                    "fill": {},
                    "stroke": {},
                    "strokeWidth": {"type": "number"},
                    "opacity": {"type": "number"},
                    "name": {"type": "string"},
                },
                "required": ["shape"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vc_draw_path",
            "description": "Draw a custom vector path from points [[x,y], ...] or SVG path string d, with fill, stroke, opacity, and name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "points": {"type": "array"},
                    "d": {"type": "string"},
                    "closed": {"type": "boolean"},
                    "fill": {},
                    "stroke": {},
                    "strokeWidth": {"type": "number"},
                    "opacity": {"type": "number"},
                    "name": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vc_apply_effect",
            "description": "Apply a live VectorCraft effect (e.g. stylize.dropShadow, blur.gaussian) to object ids.",
            "parameters": {
                "type": "object",
                "properties": {
                    "effect": {"type": "string"},
                    "ids": {"type": "array", "items": {"type": "integer"}},
                    "params": {"type": "object"},
                },
                "required": ["effect", "ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vc_inspect",
            "description": "Inspect the current VectorCraft document (ids, bounds, overflow, kind, depth).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ids": {"type": "array", "items": {"type": "integer"}},
                    "kind": {"type": "string"},
                    "depth": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_and_preview",
            "description": "Export PNG/PDF/SVG/.vectorcraft, run verbatim/OCR/contrast/margin/logo/emptiness checks, and return the rendered PNG for visual inspection.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@dataclass
class FreehandResult:
    ok: bool
    passed: bool
    run_dir: Path
    png: Path | None = None
    pdf: Path | None = None
    vectorcraft: Path | None = None
    svg: Path | None = None
    generated: list[GenInfo] = field(default_factory=list)
    tool_calls: dict[str, int] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    final_summary: str = ""
    notes: list[str] = field(default_factory=list)


def _brief_urls(brief: Brief) -> list[str]:
    found: list[str] = []
    for _, text in brief.text_fields():
        for m in _URL_RE.findall(text):
            u = m.rstrip(".,)")
            if u not in found:
                found.append(u)
    return found


def _flatten_nodes(info: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def walk(nodes: list[dict[str, Any]]) -> None:
        for n in nodes:
            out.append(n)
            if n.get("children"):
                walk(n["children"])

    for layer in info.get("layers", []):
        walk(layer.get("children", []))
    return out


def _box_of(node: dict[str, Any]) -> Box | None:
    b = node.get("bounds")
    if not b:
        return None
    return Box(x=float(b["x"]), y=float(b["y"]), w=float(b["width"]), h=float(b["height"]))


def _evaluate_render(png: Path, svg: Path, brief: Brief, brand: BrandProfile, canvas: CanvasSpec,
                     info: dict[str, Any], *, has_bg_art: bool) -> dict[str, Any]:
    """Run real measured checks on the exported PNG + SVG + VectorCraft doc_inspect."""
    img = Image.open(png).convert("RGB")
    scale = img.width / canvas.width
    nodes = _flatten_nodes(info)
    type_nodes = [n for n in nodes if n.get("kind") == "Type" and n.get("visible") is not False and _box_of(n) is not None]
    edge = 1.5 / 100.0 * min(canvas.width, canvas.height)

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Text overflow & margin checks on real VectorCraft bounds
    overflows = [f"{n.get('name') or 'text'} (id={n.get('id')})" for n in type_nodes if n.get("overflow")]
    if overflows:
        errors.append(f"text overflow in: {overflows}")
    margin_bad = []
    for n in type_nodes:
        b = _box_of(n)
        if b.x < edge - 0.5 or b.y < edge - 0.5 or b.right > canvas.width - edge + 0.5 or b.bottom > canvas.height - edge + 0.5:
            margin_bad.append(f"id={n.get('id')} ({b.x:.0f},{b.y:.0f}..{b.right:.0f},{b.bottom:.0f})")
    if margin_bad:
        errors.append(f"text within {edge:.0f}pt of canvas edge: {margin_bad[:4]}")

    # 2. Text-vs-text overlap
    overlaps = []
    for i, a in enumerate(type_nodes):
        ba = _box_of(a)
        for c in type_nodes[i + 1:]:
            bc = _box_of(c)
            area = ba.intersection_area(bc)
            if area > 0.04 * min(ba.w * ba.h, bc.w * bc.h):
                overlaps.append(f"id={a.get('id')} & id={c.get('id')} ({area:.0f}pt²)")
    if overlaps:
        errors.append(f"text overlap (delete duplicates with edit.clear or move with object.move): {overlaps[:4]}")

    # 3. Contrast under text
    low_contrast = []
    for n in type_nodes:
        fill = n.get("fill")
        b = _box_of(n)
        if not (isinstance(fill, str) and fill.startswith("#") and len(fill) == 7):
            continue
        m = pixels.text_contrast(img, b, scale, pixels.hex_rgb(fill))
        if m["ratio"] is None:
            continue
        need = 3.0 if (n.get("size") or b.h * 0.7) >= 24.0 else brand.min_text_contrast
        if m["ratio"] < need:
            low_contrast.append(f"id={n.get('id')} {str(n.get('text') or '')[:28]!r} ({fill} ratio {m['ratio']:.2f}:1 < {need:.1f}:1; move off bright art or restyle with text.setStyle)")
    if low_contrast:
        errors.append(f"low contrast: {low_contrast[:4]}")

    # 4. Verbatim SVG audit + OCR check
    svg_text = svg.read_text(encoding="utf-8", errors="ignore")
    found_svg = [html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m)).strip())
                 for m in re.findall(r"<text\b[^>]*>(.*?)</text>", svg_text, flags=re.S)]
    found_svg = [t for t in found_svg if t]
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    allowed_words = set(norm(" ".join(brief.corpus())).split())
    for f in (brand.footer.website, brand.footer.phone, brand.footer.address, brand.footer.email):
        if f:
            allowed_words |= set(norm(f).split())
    for w in ("date", "time", "venue", "highlights", "register", "contact", "details", "speakers", "speaker", "chief", "guest"):
        allowed_words.add(w)
    not_from_brief = [t for t in found_svg if any(wd not in allowed_words for wd in norm(t).split())]
    if not_from_brief:
        errors.append(f"invented/non-verbatim text in SVG: {not_from_brief[:4]}")

    joined_svg = norm(" ".join(found_svg))
    missing_svg = [t for _, t in brief.required_fields() if norm(t) and norm(t) not in joined_svg]
    if missing_svg:
        errors.append(f"brief fields missing from SVG text: {missing_svg[:4]}")

    ocr_lines = ocr.read_lines(img, scale=scale)
    ocr_corpus = " ".join(ln.text for ln in ocr_lines)
    missing_ocr = [t for _, t in brief.required_fields() if ocr.verifiable(t) and ocr.match_score(t, ocr_corpus) < 80]
    if missing_ocr:
        warnings.append(f"OCR did not clearly read: {missing_ocr[:4]}")

    # 5. Logo check (presence, clear space from canvas edge & other foreground elements, max width/height)
    clear_pt = brand.logo_rules.clear_space_mm * MM_TO_PT
    logo_nodes = [n for n in nodes if "logo" in (n.get("name") or "").lower() and n.get("kind") in ("Image", "Group")]
    if not logo_nodes:
        logo_nodes = [n for n in nodes if n.get("kind") == "Image" and any(v.file.split("/")[-1] in str(n.get("path", "")) for v in brand.logos.values())]
    logo_ids = {n.get("id") for n in logo_nodes}
    if not logo_nodes:
        errors.append("institution logo is missing (or not named 'logo')")
    else:
        lb = _box_of(logo_nodes[0])
        if lb:
            if lb.x < clear_pt - 1 or lb.y < clear_pt - 1 or lb.right > canvas.width - clear_pt + 1 or lb.bottom > canvas.height - clear_pt + 1:
                errors.append(f"logo closer than {clear_pt:.1f}pt ({brand.logo_rules.clear_space_mm:g}mm) to canvas edge")
            if lb.w / canvas.width * 100 > brand.logo_rules.max_width_pct + 0.5:
                errors.append(f"logo width {lb.w / canvas.width * 100:.1f}% exceeds max {brand.logo_rules.max_width_pct:g}%")
            if lb.h / canvas.height * 100 > brand.logo_rules.max_height_pct + 0.5:
                errors.append(f"logo height {lb.h / canvas.height * 100:.1f}% exceeds max {brand.logo_rules.max_height_pct:g}%")
            logo_clear = Box(x=lb.x - clear_pt, y=lb.y - clear_pt, w=lb.w + 2 * clear_pt, h=lb.h + 2 * clear_pt)
            for n in type_nodes:
                nb = _box_of(n)
                if nb and nb.intersection_area(logo_clear) > 1.0:
                    errors.append(f"logo clear-space violation ({clear_pt:.0f}pt): text id={n.get('id')} overlaps logo zone (move text below y={lb.bottom + clear_pt:.0f})")
                    break

    # 6. Non-background image / QR overlap & generated-background placement checks
    placed_images = [n for n in nodes if n.get("kind") == "Image" and n.get("visible") is not False and _box_of(n) is not None]
    if has_bg_art:
        has_full_bg = any(_box_of(n).w >= canvas.width * 0.85 and _box_of(n).h >= canvas.height * 0.85 for n in placed_images)
        if not has_full_bg:
            errors.append(f"background_art was generated but no full-bleed background image [0, 0, {canvas.width:.0f}, {canvas.height:.0f}] is placed")

    qr_or_cutout_nodes = [
        n for n in nodes
        if n.get("id") not in logo_ids
        and n.get("visible") is not False
        and _box_of(n) is not None
        and (
            (n.get("kind") == "Image" and _box_of(n).w * _box_of(n).h < 0.55 * canvas.width * canvas.height)
            or (n.get("kind") == "Group" and "qr" in (n.get("name") or "").lower())
        )
    ]
    for q in qr_or_cutout_nodes:
        qb = _box_of(q)
        for tn in type_nodes:
            tb = _box_of(tn)
            if tb and qb.intersection_area(tb) > 0.03 * min(qb.w * qb.h, tb.w * tb.h):
                errors.append(f"text overlaps foreground graphic/QR: text id={tn.get('id')} & graphic id={q.get('id')}")
                break

    # 6. Emptiness (informative warning on generated art, error only on plain ground)
    emp = measure_emptiness(img, scale)
    if not has_bg_art and (emp.empty_fraction > 0.24 or emp.largest_fraction > 0.14 or emp.longest_band_fraction > 0.035):
        errors.append(f"plain-ground dead space too high: {emp.empty_fraction:.0%} empty, largest {emp.largest_fraction:.0%}, band {emp.longest_band_fraction:.0%}")

    return {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "png_size": [img.width, img.height],
        "empty_fraction_pct": round(100 * emp.empty_fraction, 1),
        "largest_empty_region_pct": round(100 * emp.largest_fraction, 1),
        "text_nodes_count": len(type_nodes),
        "text_nodes": [{"id": n.get("id"), "text": str(n.get("text") or "")[:36], "fill": n.get("fill"),
                        "bounds": {k: round(v, 1) for k, v in (n.get("bounds") or {}).items()}} for n in type_nodes],
        "logo_count": len(logo_nodes),
        "ocr_lines_count": len(ocr_lines),
    }


def _pick_freehand_llm(model: str | None = None, provider: str = "auto"):
    """Use Token Harbor (e.g. deepseek-v4.1-flash:free) when configured, else local Ollama VLM."""
    if provider == "ollama" or (model and any(tag in model.lower() for tag in ("qwen", "lfm", "ollama"))):
        return OllamaVisionLLM(model=model)
    th = TokenHarborLLM(model=model)
    if provider == "tokenharbor" or th.available():
        return th
    return OllamaVisionLLM(model=model)


async def make_poster_freehand_async(
    brief: Brief,
    brand: BrandProfile,
    inventory: dict[str, InventoryItem],
    run_dir: Path,
    *,
    comfy: ComfyClient | None = None,
    model: str | None = None,
    provider: str = "auto",
    max_turns: int = 18,
    watch: WatchConfig | None = None,
    name: str = "poster",
) -> FreehandResult:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    llm = _pick_freehand_llm(model=model, provider=provider)
    fmt = brief.format or "story"
    canvas = CanvasSpec.from_format(fmt, brand.safe_margin_pct)
    notes: list[str] = []
    generated: list[GenInfo] = []

    # ---- Phase 1: Art & asset prep decisions via multimodal LLM --------------------------------------------
    asset_plan = _AssetPlan()
    if comfy is not None or inventory:
        prep_prompt = json.dumps({
            "format": fmt,
            "canvas": {"width_pt": canvas.width, "height_pt": canvas.height},
            "brand": {"name": brand.name, "palette": brand.palette, "forbidden_grounds": brand.forbidden_grounds},
            "generation_available": comfy is not None,
            "asset_inventory": [{"id": i.id, "kind": i.kind.value, "label": i.label, "size": f"{i.width}x{i.height}"}
                                for i in inventory.values()],
            "brief": brief.model_dump(exclude_none=True, exclude_defaults=True),
        }, ensure_ascii=False)
        try:
            raw_plan = llm.generate_json(ASSET_SYSTEM, prep_prompt, temperature=0.2)
            asset_plan = _AssetPlan.model_validate(raw_plan)
            if asset_plan.rationale:
                notes.append(f"art plan: {asset_plan.rationale}")
        except Exception as e:
            notes.append(f"art plan skipped ({str(e)[:140]}); continuing without generated art")
        finally:
            if hasattr(llm, "unload"):
                llm.unload()

    # ---- Phase 2: ComfyUI generation & local photo prep ---------------------------------------------------
    ready_assets: dict[str, dict[str, Any]] = {}
    for aid, item in inventory.items():
        ready_assets[aid] = {"path": str((ROOT / item.path).resolve()), "kind": item.kind.value,
                             "label": item.label, "width": item.width, "height": item.height}

    for prep in asset_plan.photo_prep:
        item = inventory.get(prep.asset_id)
        if not item:
            continue
        cur_path = (ROOT / item.path).resolve()
        if prep.framing and prep.framing in ("face", "head", "head_and_shoulders", "half_body"):
            with Image.open(cur_path) as im:
                cropped, fr = frame_person(im, prep.framing)
            dest = run_dir / "assets" / f"{item.id}__{prep.framing}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(dest)
            cur_path = dest.resolve()
            ready_assets[item.id].update(path=str(cur_path), width=cropped.width, height=cropped.height, note=fr.note)
            notes.append(f"{item.id}: {fr.note}")
        if prep.cutout and item.kind in (AssetKind.headshot, AssetKind.photo):
            rgba = cutout(cur_path, pad_pct=0.02)
            dest = run_dir / "assets" / f"{item.id}__cutout.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            rgba.save(dest)
            cur_path = dest.resolve()
            ready_assets[item.id].update(path=str(cur_path), width=rgba.width, height=rgba.height, cutout=True)
            notes.append(f"{item.id}: local matte cutout created")

    bg_path: Path | None = None
    bg_art_map: dict[str, Any] | None = None
    if comfy is not None and asset_plan.background_art is not None:
        gen = AssetGenerator(comfy, run_dir / "assets")
        a = asset_plan.background_art
        art = ArtDirection(description=a.description, subject=a.subject, composition=a.composition,
                           devices=a.devices, color_roles=a.color_roles, style=a.style, lighting=a.lighting,
                           medium=a.medium, tone=a.tone, palette=[resolve_color(brand, c) for c in a.palette])
        calm = CalmLayout(a.composition or "Balanced poster composition with generous calm space for typography.", [(0, 1000)])
        try:
            ref, info = gen.background("background", art, canvas, calm)
            generated.append(info)
            bg_path = (ROOT / ref.path).resolve()
            bg_art_map = json.loads(pt.art_map(str(bg_path), canvas.width, canvas.height))
            notes.append(f"generated background ({info.model}, seed={info.seed}) -> {ref.path}")
        except Exception as e:
            notes.append(f"background generation failed ({str(e)[:160]})")

    if comfy is not None and asset_plan.hero_cutout is not None:
        gen = AssetGenerator(comfy, run_dir / "assets")
        h = asset_plan.hero_cutout
        aspect = h.aspect if h.aspect in ("1:1", "4:5", "3:4", "16:9", "9:16") else "1:1"
        try:
            ref, info = gen.hero_cutout(h.id or "hero", h.subject, aspect=aspect)
            generated.append(info)
            p = (ROOT / ref.path).resolve()
            with Image.open(p) as im:
                ready_assets[ref.id] = {"path": str(p), "kind": "generated_hero", "width": im.width, "height": im.height}
            notes.append(f"generated hero cutout ({info.model}, seed={info.seed}) -> {ref.path}")
        except Exception as e:
            notes.append(f"hero cutout failed ({str(e)[:160]})")

    # Pre-generate vector QR SVGs for any URL in the brief so the designer can drop them in effortlessly
    qr_assets: list[dict[str, str]] = []
    for i, url in enumerate(_brief_urls(brief)):
        qpath = qr_svg(url, dark=brand.palette["primary"])
        qr_assets.append({"url": url, "path": str(qpath.resolve())})

    # ---- Phase 3: 32B VLM designs directly inside VectorCraft -------------------------------------------
    png_path = run_dir / f"{name}.png"
    pdf_path = run_dir / f"{name}.pdf"
    vcf_path = run_dir / f"{name}.vectorcraft"
    svg_path = run_dir / f"{name}.svg"
    last_checks: dict[str, Any] = {}

    async with VectorCraftSession(roots=[ROOT], watch=watch) as vc:
        await vc.command("file.new", width=canvas.width, height=canvas.height, name=name)

        async def handle_tool(tool_name: str, args: dict[str, Any]) -> ToolResult:
            nonlocal last_checks
            if tool_name == "measure_text":
                return ToolResult(pt.measure_text(
                    str(args["text"]), str(args["font_family"]), str(args["font_style"]),
                    float(args["size_pt"]), float(args["width_pt"]),
                    float(args.get("tracking", 0.0)), float(args.get("leading", 1.2)),
                ))
            if tool_name == "fit_text":
                return ToolResult(pt.fit_text(
                    str(args["text"]), str(args["font_family"]), str(args["font_style"]),
                    float(args["width_pt"]), int(args.get("max_lines", 3)),
                    float(args.get("max_size_pt", 200.0)), float(args.get("min_size_pt", 12.0)),
                    float(args.get("tracking", 0.0)), float(args.get("leading", 1.2)),
                ))
            if tool_name == "contrast_on_art":
                return ToolResult(pt.contrast_on_art(
                    str(args["image_path"]), canvas.width, canvas.height,
                    float(args["x"]), float(args["y"]), float(args["w"]), float(args["h"]),
                    str(args["text_color_hex"]),
                ))
            if tool_name == "vc_command":
                try:
                    res = await vc.command(str(args["command"]), **(args.get("params") or {}))
                    return ToolResult(json.dumps(res, ensure_ascii=False))
                except VectorCraftError as e:
                    return ToolResult(json.dumps({"error": str(e)}))
            if tool_name == "vc_batch":
                try:
                    res = await vc.batch(list(args.get("steps") or []), atomic=bool(args.get("atomic", True)))
                    return ToolResult(json.dumps(res, ensure_ascii=False)[:4000])
                except VectorCraftError as e:
                    return ToolResult(json.dumps({"error": str(e)}))
            if tool_name == "vc_draw_shape":
                try:
                    res = await vc.call("draw_shape", args)
                    return ToolResult(json.dumps(res, ensure_ascii=False))
                except VectorCraftError as e:
                    return ToolResult(json.dumps({"error": str(e)}))
            if tool_name == "vc_draw_path":
                try:
                    res = await vc.call("draw_path", args)
                    return ToolResult(json.dumps(res, ensure_ascii=False))
                except VectorCraftError as e:
                    return ToolResult(json.dumps({"error": str(e)}))
            if tool_name == "vc_apply_effect":
                try:
                    res = await vc.call("apply_effect", args)
                    return ToolResult(json.dumps(res, ensure_ascii=False))
                except VectorCraftError as e:
                    return ToolResult(json.dumps({"error": str(e)}))
            if tool_name == "vc_inspect":
                try:
                    res = await vc.call("doc_inspect", {k: v for k, v in args.items() if v is not None})
                    return ToolResult(json.dumps(res, ensure_ascii=False)[:8000])
                except VectorCraftError as e:
                    return ToolResult(json.dumps({"error": str(e)}))
            if tool_name == "check_and_preview":
                await vc.export(png_path, scale=canvas.export_scale)
                await vc.export(svg_path, outlineText=False)
                await vc.export(pdf_path)
                await vc.export(vcf_path)
                info = await vc.inspect()
                last_checks = _evaluate_render(png_path, svg_path, brief, brand, canvas, info, has_bg_art=bg_path is not None)
                return ToolResult(json.dumps(last_checks, ensure_ascii=False, indent=1), images=[png_path])
            return ToolResult(json.dumps({"error": f"unknown tool {tool_name!r}"}))

        brand_info = json.loads(pt.brand_info(brand.key))
        canvas_info = json.loads(pt.canvas_info(fmt, brand.key))
        brief_payload = {
            "canvas": canvas_info,
            "brand": brand_info,
            "brief": brief.model_dump(exclude_none=True, exclude_defaults=True),
            "background_art": ({"path": str(bg_path), "calm_rectangles": (bg_art_map or {}).get("calm_rectangles_lowest_cost_for_each_size"),
                                "subject_center_pt": (bg_art_map or {}).get("subject_center_pt")} if bg_path else None),
            "assets": ready_assets,
            "qr_svgs": qr_assets,
            "instruction": "Design the poster now in the open VectorCraft document. Place background first, build all elements "
                           "(measuring text with measure_text/fit_text first), then call check_and_preview() to visually inspect and verify.",
        }
        init_images = [bg_path] if bg_path else None
        final_text, counts = await llm.tool_loop(
            DESIGNER_SYSTEM,
            json.dumps(brief_payload, ensure_ascii=False),
            TOOLS,
            handle_tool,
            images=init_images,
            max_turns=max_turns,
            log_path=run_dir / "agent.log",
        )
        # Ensure final exports & checks exist even if the model stopped without calling check_and_preview on its last edit
        await vc.export(png_path, scale=canvas.export_scale)
        await vc.export(svg_path, outlineText=False)
        await vc.export(pdf_path)
        await vc.export(vcf_path)
        info = await vc.inspect()
        last_checks = _evaluate_render(png_path, svg_path, brief, brand, canvas, info, has_bg_art=bg_path is not None)

    result = FreehandResult(
        ok=png_path.exists(),
        passed=bool(last_checks.get("passed")),
        run_dir=run_dir,
        png=png_path if png_path.exists() else None,
        pdf=pdf_path if pdf_path.exists() else None,
        vectorcraft=vcf_path if vcf_path.exists() else None,
        svg=svg_path if svg_path.exists() else None,
        generated=generated,
        tool_calls=counts,
        checks=last_checks,
        final_summary=final_text,
        notes=notes,
    )
    report = {
        "mode": "freehand",
        "model": llm.name,
        "ok": result.ok,
        "passed": result.passed,
        "reviewed": bool(counts.get("check_and_preview")),
        "best_round": 0,
        "generated": [g.__dict__ for g in generated],
        "tool_calls": counts,
        "notes": notes,
        "checks": last_checks,
        "final_summary": final_text,
        "outputs": {
            "png": str(png_path), "pdf": str(pdf_path),
            "vectorcraft": str(vcf_path), "svg": str(svg_path),
        },
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


def make_poster_freehand(*args, **kwargs) -> FreehandResult:
    return asyncio.run(make_poster_freehand_async(*args, **kwargs))
