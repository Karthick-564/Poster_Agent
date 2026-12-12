"""--freehand v2: concept-first poster designer (KCT only, TokenHarbor deepseek-v4.1-flash:free).

Workflow:
  1. CREATIVE_DIRECTOR (reasoning high, temp 0.8): meaning -> 3 ideas -> cliche check -> commit (persisted to plan.json).
  2. Asset generation (single AssetGenerator, existing screening/cache) + art_map + subject_box.
  3. LAYOUT_PLAN (reasoning low, sees art image + art_map): % zones validated in code before drawing.
  4. Invariant placement (bg_art, keyed/strip logo, QR) + locked IDs guard.
  5. Slim DESIGNER loop (max_turns=8, temp=0.2) with forced checkpoints, best-snapshot rollback, and design checks.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from poster_agent.agent_tools import poster_tools as pt
from poster_agent.assets import ArtDirection, AssetGenerator, ComfyClient, GenInfo
from poster_agent.assets.matting import cutout
from poster_agent.assets.person import frame_person
from poster_agent.assets.prompts import CalmLayout
from poster_agent.checks import pixels
from poster_agent.compile.vc_client import ROOT, VectorCraftError, VectorCraftSession, WatchConfig
from poster_agent.freehand import (
    TOOLS,
    FreehandResult,
    _ArtSpec,
    _available_fonts_summary,
    _available_icons,
    _box_of,
    _brief_urls,
    _evaluate_render,
    _flatten_nodes,
    _HeroSpec,
    _logo_plate_hex,
    _PhotoPrep,
    _pick_freehand_llm,
    _suggested_icons,
)
from poster_agent.ingest import Brief, InventoryItem
from poster_agent.layout.base import resolve_color
from poster_agent.layout.icons import choose_icon
from poster_agent.layout.qr import qr_svg
from poster_agent.llm.ollama_agent import ToolResult
from poster_agent.spec import AssetKind, Box, CanvasSpec
from poster_agent.spec.brand import BrandProfile

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_FORBIDDEN_ART_WORDS = re.compile(
    r"\b(?:text|letters?|words?|typography|font|fonts|logo|logos|brand|brands|person|people|faces?|students?)\b|['\"]",
    re.I,
)

SKILLS_DIR = ROOT / "skills" / "freehand"
GENRE_FILES = {
    "cultural_fest": SKILLS_DIR / "cultural_fest.md",
    "technical_talk": SKILLS_DIR / "technical_talk.md",
    "workshop": SKILLS_DIR / "workshop.md",
    "formal_lecture": SKILLS_DIR / "formal_lecture.md",
    "sports": SKILLS_DIR / "sports.md",
}


class _CreativeIdea(BaseModel):
    kind: str = ""
    image: str = ""
    why_meaning: str = ""
    obvious_cliche: str = ""


class _CreativeConcept(BaseModel):
    genre: str = "technical_talk"
    meaning: str = ""
    audience_feel: str = ""
    ideas: list[_CreativeIdea] = Field(default_factory=list)
    idea: str = ""
    content_structure: str = ""
    dominant_element: str = ""
    eye_path: str = ""
    mood: str = ""
    ground_tone: str = "dark"
    palette_hexes: list[str] = Field(default_factory=list)
    type_voice: str = "Montserrat ExtraBold + Barlow Regular"
    background_art: _ArtSpec | None = None
    hero_cutout: _HeroSpec | None = None
    photo_prep: list[_PhotoPrep] = Field(default_factory=list)
    decoration_budget: int = 2
    rejected_cliche: str = ""
    uncertainty_notes: str = ""


CREATIVE_DIRECTOR_SYSTEM = """You are the creative director for a college event poster. Do not choose a layout.
Work in these steps and show each in the JSON:
1 MEANING: what the event name and theme mean, including language and cultural context; who it is for; what they should feel in 2 seconds. If you are unsure of a term, say so in uncertainty_notes. Do not invent.
2 IDEAS: three ideas of different kinds (literal object, metaphor, diagram/process, cultural motif, typographic idea). For each: the image, why it expresses the meaning, and the obvious cliche it could be mistaken for.
3 CHOOSE: pick one. Reject the cliche unless you justify it. It must read in 2 seconds, be renderable by an image model, and leave calm space for text.
4 COMMIT: idea, content_structure (HOW content is visually organized — e.g. dark left-column panel over photo + bold title banner; white inset card over texture + 2-column highlight blocks; clean top editorial + bottom photo fade — NEVER a single plain vertical list of lines!), dominant element, eye path (entry -> exit), mood, ground tone (light|dark|mid), palette_hexes, type_voice (from fonts_available), a plain scene description for background_art framed specifically to serve that content_structure (imagery only: NO text, letters, words, typography, logos, brands, people, faces, students, quotation marks, or apostrophes; null if a supplied bg__* already exists in asset_inventory), an optional hero_cutout, photo_prep for supplied photos, and a decoration_budget (1-3). Honor brand.forbidden_grounds.

Return ONE JSON object:
{
  "genre": "cultural_fest | technical_talk | workshop | formal_lecture | sports",
  "meaning": str,
  "audience_feel": str,
  "ideas": [{"kind": str, "image": str, "why_meaning": str, "obvious_cliche": str}],
  "idea": str,
  "content_structure": str,
  "dominant_element": str,
  "eye_path": str,
  "mood": str,
  "ground_tone": "light | dark | mid",
  "palette_hexes": ["#ground", "#dominant_type", "#accent_1", "#accent_2"],
  "type_voice": str,
  "background_art": null or {"description": str, "subject": str, "composition": str, "devices": str, "color_roles": str, "style": str, "lighting": str, "medium": str, "tone": "dark|light", "palette": ["#hex", ...]},
  "hero_cutout": null or {"id": str, "subject": str, "aspect": "1:1|4:5|3:4|16:9|9:16"},
  "photo_prep": [{"asset_id": str, "framing": "face|head|head_and_shoulders|half_body"|null, "cutout": bool}],
  "decoration_budget": 0..3,
  "rejected_cliche": str,
  "uncertainty_notes": str
}"""


LAYOUT_PLAN_SYSTEM = """You see the generated art and its busyness map. Plan zones in percent of the canvas (0..100).
One focal point, then second and third tiers. Info order: what, when, where, how to join.
Hold one or two alignment axes. Put text in calm areas or give it a deliberate relationship to the subject (aligned to its edge, wrapped around it, or over a planned scrim/card). Whitespace is an element. Do not draw.
Keep all text zones inside safe_box_pct, below the top logo header zone (y >= 15%), and clear of the bottom-right QR zone if has_qr is true. Give `title` h >= 20% and `details` h >= 18% so multi-line text never overflows its planned zone.

Return JSON only:
{
  "alignment_axis": "left | center | right",
  "title_to_body_ratio": float,
  "allow_subject_overlap": bool,
  "zones": {
    "title": {"x": float, "y": float, "w": float, "h": float, "scrim": bool},
    "tagline": {"x": float, "y": float, "w": float, "h": float, "scrim": bool},
    "details": {"x": float, "y": float, "w": float, "h": float, "scrim": bool},
    "cta": {"x": float, "y": float, "w": float, "h": float, "scrim": bool},
    "hero_focus": {"x": float, "y": float, "w": float, "h": float},
    "whitespace": {"x": float, "y": float, "w": float, "h": float}
  }
}"""


DESIGNER_SYSTEM_V2 = """You are a senior graphic designer building the committed concept in VectorCraft.
The layout plan and the logo/QR/background are already placed and locked. Do not redesign, move, or delete them; style and refine inside the planned zones.
Studio craft & principles (build real graphic design, NEVER a plain vertical list of lines pasted on paper):
- Follow `concept.content_structure`: build structured color blocks, elevated `card_*` surfaces, side-by-side 2-column grids for highlights/details, or a bold title banner so a viewer grasps the poster in 2 seconds.
- One focal point; strong hierarchy (hero title 115-150pt, body 26-32pt, labels >= 20pt). Paint hero titles with `paint.setFill` gradient + subtle `stylize.dropShadow` over art or cards so they pop cleanly.
- Highlight the key hook/tagline or CTA (`Register at ...`) inside a clean reversed accent ribbon or CTA pill.
- Pair supplied SVG `icons` (`calendar`, `clock`, `map-pin`, highlight icons) next to date/time/venue and highlights (recolored cleanly or inside small bright pills).
- Use soft linear `scrim_*` fades or elevated `card_*` surfaces to keep text crisp over art; two type voices at most; hold alignment axes with >= 14pt vertical gap between stacked blocks.
- When moving or deleting a text block, also move or `edit.clear` its paired icon so no orphaned icon overlaps other text.
Each turn after check_and_preview, before editing, write 4 lines:
focal point? does the title dominate? what can I remove? does it express the concept?
Then make the smallest edits that fix the failures.

HARD GUARDRAILS
1. VERBATIM COPY: Every printed word MUST come from BRIEF (exact words; you may change letter case). Never invent taglines, venue/college names not in BRIEF, dates, prices, or extra copy. Every field in BRIEF MUST appear on the poster. Short structural labels (`DATE`, `TIME`, `VENUE`, `HIGHLIGHTS`, `CHIEF GUEST`, `SCAN TO REGISTER`) are allowed.
2. INSTITUTION LOGO: Place unaltered inside `safe_box` with >= `clear_space_pt` margin from edges and other text/graphics. Follow `max_width_pct` and `max_height_pct`.
3. LEGIBILITY & NO OVERLAP: All text inside `safe_box`, WCAG contrast >= 3.0 display (>= 24pt), >= 4.5 body. Keep `background_art` subject (`subject_center_pt`) unobstructed and place text in `calm_rectangles` or over soft scrims/cards. Never overlap text boxes (except an intentional ghosted/stroked watermark at `opacity <= 0.30`), QR codes, or cutouts.
4. EDIT EXISTING OBJECTS — NEVER DUPLICATE: Modify via `text.setStyle`, `object.move`, `paint.setFill`, `effect.apply`, or `edit.clear` (`{"ids": [id]}`). Use raw characters (`&`, never `&amp;`).
5. HARNESS CONTROLS STOPPING: The harness runs `check_and_preview()` automatically after mutating turns, stops when checks pass, and restores the best snapshot at max_turns (18). Focus on clean typography and minimal edits.

VECTORCRAFT CHEATSHEET (document is ALREADY open at canvas width x height in pt; y=0 is top)
- `vc_batch` chains steps with `$N.id` (for `draw_shape`, `draw_path`, `text.create`) or `$N.ids.0` (ONLY for `file.place`). **Index `$N` is the 0-based index of the step in THAT batch.** Inside `vc_batch`, use step ids `"draw_shape"`, `"draw_path"`, `"apply_effect"`, `"effect.apply"`, `"file.place"`, `"text.create"`, `"text.setStyle"`, `"paint.setFill"`, `"paint.setStroke"`, `"object.setProps"`, `"edit.clear"`, `"object.arrange.bringToFront"`, `"object.arrange.sendToBack"` (NEVER `"vc_draw_shape"`/`"vc_draw_path"`/`"object.toBack"`, and NEVER guess IDs in `vc_inspect(ids=[...])` — use `vc_inspect(depth=1)` or `kind="Type"`). Never re-place a second `bg_art` later unless you call `object.arrange.sendToBack` immediately.
- Place Image / Logo / SVG (`file.place` requires `"rect": [x, y, w, h]` — NEVER pass `x`/`y`/`width`/`height`/`name` directly inside `file.place`!):
  `{"id": "file.place", "params": {"path": "<abs path>", "rect": [x, y, w, h]}}` followed by `{"id": "object.setProps", "params": {"ids": ["$0.ids.0"], "name": "logo"}}` (for background art, use `"rect": [0, 0, 1080, 1920]`, `"name": "bg_art"`).
- Soft Scrim Band (full-width linear fade over busy art so text stays legible without a box edge):
  `{"id": "draw_shape", "params": {"shape": "rectangle", "x": 0, "y": 540, "width": 1080, "height": 680, "fill": {"gradient": {"kind": "linear", "start": [0, 540], "end": [0, 1220], "stops": [{"offset": 0.0, "color": "#090f1d", "opacity": 0.0}, {"offset": 0.5, "color": "#090f1d", "opacity": 0.72}, {"offset": 1.0, "color": "#090f1d", "opacity": 0.0}]}}, "stroke": "none", "name": "scrim_mid"}}`
- Live Text (`text.create` accepts ONLY `{x, y, text, font, style, size, color, justify, area}` — put `tracking` in `text.setStyle`. WARNING: `text.setStyle` `leading` is in **ABSOLUTE POINTS (`pt`)** like `110` or `"auto"`, NEVER a `1.1` multiplier! Omit `leading` in `text.setStyle` unless passing `pt >= size`):
  `{"id": "text.create", "params": {"x": 60, "y": 300, "text": "TITLE", "font": "Montserrat", "style": "ExtraBold", "size": 140, "color": "#ffffff", "justify": "left", "area": {"width": 960, "height": 180, "fit": "autoHeight"}}}`
  `{"id": "paint.setFill", "params": {"ids": ["$N.id"], "gradient": {"kind": "linear", "angle": 25, "stops": [{"offset": 0.0, "color": "#ffffff"}, {"offset": 0.55, "color": "#a7f3d0"}, {"offset": 1.0, "color": "#38bdf8"}]}}}`
  `{"id": "effect.apply", "params": {"ids": ["$N.id"], "effect": "stylize.dropShadow", "params": {"x": 0, "y": 6, "blur": 14, "opacity": 55, "color": "#090f1d"}}}`
- Icons (`brands/icons/*.svg`): Ready vector `.svg` paths for event features & metadata are supplied in `icons` (or call `find_icon`). Place them with `file.place` (`"rect": [x, y, 28, 28]`). NOTE: these SVGs use dark black strokes — recolor the SVG `Group` stroke white with `"target": "contents"`: `{"id": "paint.setStroke", "params": {"ids": ["$N.ids.0"], "color": "#ffffff", "width": 2.2, "target": "contents"}}`!
- Fast execution cadence (finish cleanly in 3-6 turns; max 18):
  1. Turn 1: Measure all text blocks in one parallel batch (`measure_text`).
  2. Turn 2: Place cutouts (if any), scrims (name `scrim_*` or `card_*`), and all text inside the planned `zones` in 1 `vc_batch` call.
  3. Turn 3+: Inspect the automatic `check_and_preview()` output, write the 4 reflection lines, and apply minimal fixes until passed."""


def _load_genre_skills() -> dict[str, str]:
    out: dict[str, str] = {}
    for g, p in GENRE_FILES.items():
        if p.exists():
            out[g] = p.read_text(encoding="utf-8")
    return out


def load_recent_fingerprints(limit: int = 5) -> list[dict[str, Any]]:
    """Read up to `limit` recent layout fingerprints from outputs/index.json and data/fingerprints.json."""
    fps: list[dict[str, Any]] = []
    fp_file = ROOT / "data" / "fingerprints.json"
    if fp_file.exists():
        try:
            fps.extend(json.loads(fp_file.read_text(encoding="utf-8")))
        except Exception:
            pass
    idx_file = ROOT / "outputs" / "index.json"
    if idx_file.exists():
        try:
            for e in json.loads(idx_file.read_text(encoding="utf-8")):
                if isinstance(e.get("layout_fingerprint"), dict):
                    fps.append({"name": e.get("name"), "image": e.get("image"), **e["layout_fingerprint"]})
        except Exception:
            pass
    return fps[-limit:]


def _keyed_white_logo(logo_path: Path, plate_hex: str) -> Path:
    """Key out solid plate_hex (#1e2942) to transparent alpha with edge un-premultiply; cache + save preview."""
    cache_dir = ROOT / "data" / "cache" / "logos"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{logo_path.stem}_white_keyed.png"
    preview_path = cache_dir / "kct_white_keyed_preview.png"
    if out_path.exists() and preview_path.exists():
        return out_path

    pr, pg, pb = pixels.hex_rgb(plate_hex)
    arr = np.array(Image.open(logo_path).convert("RGBA"), dtype=np.float32)
    rgb = arr[..., :3]
    plate = np.array([pr, pg, pb], dtype=np.float32)
    dist = np.linalg.norm(rgb - plate, axis=-1)
    # Smooth alpha ramp from plate distance 22..68
    alpha = np.clip((dist - 22.0) / 46.0, 0.0, 1.0)
    # Edge un-premultiply: recover foreground color against plate_hex
    a_safe = np.maximum(alpha[..., None], 1e-3)
    fg = (rgb - (1.0 - alpha[..., None]) * plate) / a_safe
    fg = np.clip(fg, 0.0, 255.0)
    fg[alpha <= 0.02] = 0.0
    out_arr = np.dstack([fg, alpha * 255.0]).astype(np.uint8)
    keyed_im = Image.fromarray(out_arr, mode="RGBA")
    keyed_im.save(out_path)

    # Save composite preview (dark navy left + mid slate right) for manual inspection
    pw, ph = keyed_im.width + 80, keyed_im.height + 80
    prev = Image.new("RGBA", (pw, ph), (30, 40, 66, 255))
    for y in range(ph):
        for x in range(pw // 2, pw):
            prev.putpixel((x, y), (100, 116, 139, 255))
    prev.alpha_composite(keyed_im, (40, 40))
    prev.convert("RGB").save(preview_path)
    return out_path


def _validate_concept(raw: dict[str, Any], brand: BrandProfile, has_supplied_bg: bool) -> tuple[_CreativeConcept | None, list[str]]:
    errs: list[str] = []
    try:
        c = _CreativeConcept.model_validate(raw)
    except Exception as e:
        return None, [f"JSON schema invalid: {e}"]
    if c.ground_tone not in ("light", "dark", "mid"):
        errs.append(f"ground_tone must be light|dark|mid, got {c.ground_tone!r}")
    if not c.palette_hexes or any(not _HEX_RE.match(str(h)) for h in c.palette_hexes):
        errs.append(f"palette_hexes must contain valid #rrggbb hex strings: {c.palette_hexes!r}")
    elif brand.forbidden_grounds and "accent" in brand.forbidden_grounds:
        acc = brand.palette.get("accent", "").lower()
        if acc and c.palette_hexes[0].lower() == acc:
            errs.append(f"palette_hexes[0] cannot be forbidden accent color {acc}")
    if has_supplied_bg and c.background_art is not None:
        c.background_art = None
    if c.background_art is not None:
        text_blob = " ".join([
            c.background_art.description, c.background_art.subject,
            c.background_art.composition, c.background_art.devices,
        ])
        m = _FORBIDDEN_ART_WORDS.search(text_blob)
        if m:
            errs.append(f"background_art contains forbidden word/quote {m.group(0)!r} (no text/people/logos/quotes)")
    if c.hero_cutout is not None:
        m = _FORBIDDEN_ART_WORDS.search(c.hero_cutout.subject)
        if m:
            errs.append(f"hero_cutout contains forbidden word/quote {m.group(0)!r}")
    c.decoration_budget = max(0, min(3, int(c.decoration_budget)))
    return (None if errs else c), errs


def _fallback_concept(brief: Brief, brand: BrandProfile, has_supplied_bg: bool) -> _CreativeConcept:
    return _CreativeConcept(
        genre="technical_talk",
        meaning=brief.meaning_hint or brief.event_title,
        audience_feel="focused, invited, clear",
        idea=f"Clean studio typography anchored by {brief.event_title}",
        dominant_element=brief.event_title,
        eye_path="title -> primary visual -> details -> CTA",
        mood="crisp institutional clarity",
        ground_tone="dark",
        palette_hexes=[brand.palette["primary"], "#ffffff", brand.palette["accent"], brand.palette["neutral"]],
        type_voice="Montserrat ExtraBold + Barlow Regular",
        background_art=None if has_supplied_bg else _ArtSpec(
            description=f"Minimal architectural studio atmosphere evoking {brief.event_title}, clean lighting, broad calm lower zone",
            subject="minimal architectural light volume",
            composition="focal form in upper third, calm deep navy space across lower two thirds",
            tone="dark",
            palette=[brand.palette["primary"], brand.palette["accent"]],
        ),
        decoration_budget=2,
        rejected_cliche="generic neon grid or stacked boxes",
    )


def _validate_layout_plan(raw: dict[str, Any], canvas: CanvasSpec, bg_art_map: dict[str, Any] | None) -> tuple[dict[str, Any] | None, list[str]]:
    errs: list[str] = []
    if not isinstance(raw, dict) or not isinstance(raw.get("zones"), dict):
        return None, ["missing zones object"]
    ratio = float(raw.get("title_to_body_ratio") or 0.0)
    if ratio < 3.0:
        errs.append(f"title_to_body_ratio {ratio:.2f} < 3.0")
    safe = canvas.safe_box
    sx0, sy0 = safe.x / canvas.width * 100.0, safe.y / canvas.height * 100.0
    sx1, sy1 = safe.right / canvas.width * 100.0, safe.bottom / canvas.height * 100.0

    sbox_raw = (bg_art_map or {}).get("subject_box")
    sbox = Box(x=sbox_raw[0], y=sbox_raw[1], w=sbox_raw[2], h=sbox_raw[3]) if sbox_raw else None
    calms = [Box(x=r["x"], y=r["y"], w=r["w"], h=r["h"]) for r in ((bg_art_map or {}).get("calm_rectangles_lowest_cost_for_each_size") or [])]

    for zname in ("title", "tagline", "details", "cta"):
        z = raw["zones"].get(zname)
        if not isinstance(z, dict) or not all(k in z for k in ("x", "y", "w", "h")):
            errs.append(f"zone {zname!r} missing x/y/w/h")
            continue
        zx, zy, zw, zh = float(z["x"]), float(z["y"]), float(z["w"]), float(z["h"])
        if zx < sx0 - 0.5 or zy < sy0 - 0.5 or (zx + zw) > sx1 + 0.5 or (zy + zh) > sy1 + 0.5:
            errs.append(f"zone {zname!r} outside safe_box ({sx0:.1f}..{sx1:.1f}%, {sy0:.1f}..{sy1:.1f}%)")
        if zy < 13.5:
            errs.append(f"zone {zname!r} y={zy:.1f}% overlaps top logo header (<13.5%)")
    return (None if errs else raw), errs


def _fallback_layout_plan(canvas: CanvasSpec) -> dict[str, Any]:
    return {
        "alignment_axis": "left",
        "title_to_body_ratio": 3.5,
        "allow_subject_overlap": False,
        "zones": {
            "title": {"x": 5.5, "y": 16.0, "w": 89.0, "h": 22.0, "scrim": True},
            "tagline": {"x": 5.5, "y": 39.0, "w": 89.0, "h": 8.0, "scrim": True},
            "hero_focus": {"x": 15.0, "y": 48.0, "w": 70.0, "h": 22.0},
            "details": {"x": 5.5, "y": 71.0, "w": 66.0, "h": 17.0, "scrim": True},
            "cta": {"x": 5.5, "y": 89.0, "w": 66.0, "h": 6.0, "scrim": True},
            "whitespace": {"x": 74.0, "y": 48.0, "w": 20.0, "h": 22.0},
        },
    }


def _locked_ids_in_call(tool_name: str, args: dict[str, Any], locked_ids: set[int]) -> list[int]:
    """Return any locked IDs referenced by mutating VectorCraft commands."""
    if not locked_ids:
        return []
    bad: list[int] = []

    def check_params(cmd: str, params: dict[str, Any]) -> None:
        if cmd in ("edit.clear", "object.move", "object.setProps") or cmd.startswith("object.arrange."):
            raw_ids = params.get("ids") or ([params["id"]] if "id" in params else [])
            for x in raw_ids:
                if isinstance(x, int) and x in locked_ids:
                    bad.append(x)

    if tool_name == "vc_command":
        check_params(str(args.get("command") or ""), args.get("params") or {})
    elif tool_name == "vc_batch":
        for step in args.get("steps") or []:
            if isinstance(step, dict):
                check_params(str(step.get("id") or ""), step.get("params") or {})
    return bad


def compute_layout_fingerprint(info: dict[str, Any], canvas: CanvasSpec, concept: dict[str, Any] | None, layout_plan: dict[str, Any] | None, design_checks: dict[str, Any]) -> dict[str, Any]:
    nodes = _flatten_nodes(info)
    type_nodes = [n for n in nodes if n.get("kind") == "Type" and n.get("visible") is not False and _box_of(n) is not None]
    title_align = (layout_plan or {}).get("alignment_axis") or "left"
    if type_nodes:
        biggest = max(type_nodes, key=lambda n: float(n.get("size") or 0))
        bb = _box_of(biggest)
        if bb and abs(bb.cx - canvas.width / 2.0) <= 0.04 * canvas.width:
            title_align = "center"
        elif bb and bb.x > 0.45 * canvas.width:
            title_align = "right"
    img_nodes = [n for n in nodes if n.get("kind") == "Image" and "logo" not in str(n.get("name") or "").lower()]
    img_place = "none"
    if img_nodes:
        full = any(_box_of(n) and _box_of(n).w >= 0.85 * canvas.width for n in img_nodes)
        img_place = "full_bleed_bg" if full else "inset_or_cutout"
    return {
        "image_placement": img_place,
        "title_alignment": title_align,
        "ground_tone": (concept or {}).get("ground_tone", "dark"),
        "device_count": int((design_checks.get("decorative_budget") or {}).get("count", 0)),
    }


async def make_poster_freehand_v2_async(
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
    time_cap_s: float | None = None,
) -> FreehandResult:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    llm = _pick_freehand_llm(model=model, provider=provider)
    fmt = brief.format or "story"
    canvas = CanvasSpec.from_format(fmt, brand.safe_margin_pct)
    notes: list[str] = []
    generated: list[GenInfo] = []
    t_run0 = time.monotonic()
    phase_times: dict[str, float] = {}
    png_path = run_dir / f"{name}.png"
    pdf_path = run_dir / f"{name}.pdf"
    vcf_path = run_dir / f"{name}.vectorcraft"
    svg_path = run_dir / f"{name}.svg"
    last_checks: dict[str, Any] = {}
    counts: dict[str, int] = {}
    final_text = ""
    best_round = 0
    time_cap_hit = False
    error_msg: str | None = None
    concept_dict: dict[str, Any] = {}
    layout_plan: dict[str, Any] = {}
    fingerprint: dict[str, Any] = {}

    try:
        # ---- 3.3 CREATIVE_DIRECTOR (reasoning high, temp 0.8) ------------------------------------
        t_cd = time.monotonic()
        skills = _load_genre_skills()
        recent_fps = load_recent_fingerprints(5)
        fonts_available = _available_fonts_summary()
        supplied_bgs = [item for item in inventory.values() if item.kind == AssetKind.background]
        has_supplied_bg = bool(supplied_bgs)
        cd_user = json.dumps({
            "canvas": {"format": fmt, "width_pt": canvas.width, "height_pt": canvas.height},
            "brand": {"name": brand.name, "palette": brand.palette, "forbidden_grounds": brand.forbidden_grounds},
            "generation_available": comfy is not None,
            "asset_inventory": [{"id": i.id, "kind": i.kind.value, "label": i.label, "size": f"{i.width}x{i.height}"} for i in inventory.values()],
            "brief": brief.model_dump(exclude_none=True, exclude_defaults=True),
            "fonts_available": fonts_available,
            "genre_skills": skills,
            "recent_fingerprints": recent_fps,
        }, ensure_ascii=False)

        concept: _CreativeConcept | None = None
        cd_err_note = ""
        for attempt in range(2):
            prompt_txt = cd_user if attempt == 0 else (cd_user + f"\n\nFIX VALIDATION ERRORS: {cd_err_note}")
            try:
                raw_cd = llm.generate_json(CREATIVE_DIRECTOR_SYSTEM, prompt_txt, temperature=0.8, reasoning_effort="high")
                concept, cd_errs = _validate_concept(raw_cd, brand, has_supplied_bg)
                if concept is not None:
                    break
                cd_err_note = "; ".join(cd_errs)
            except Exception as e:
                cd_err_note = str(e)[:140]
        if concept is None:
            notes.append(f"creative_director fallback ({cd_err_note})")
            concept = _fallback_concept(brief, brand, has_supplied_bg)
        concept_dict = concept.model_dump(mode="json")
        (run_dir / "plan.json").write_text(json.dumps({"concept": concept_dict}, indent=1, ensure_ascii=False), encoding="utf-8")
        notes.append(f"concept ({concept.genre}): {concept.idea}")
        phase_times["phase1_creative_director_s"] = round(time.monotonic() - t_cd, 3)

        # ---- 3.4 Art generation (single AssetGenerator) + art_map + subject_box ------------------
        t_art = time.monotonic()
        ready_assets: dict[str, dict[str, Any]] = {}
        supplied_bg_ids = {item.id for item in supplied_bgs}
        for aid, item in inventory.items():
            if aid not in supplied_bg_ids:
                ready_assets[aid] = {"path": str((ROOT / item.path).resolve()), "kind": item.kind.value,
                                     "label": item.label, "width": item.width, "height": item.height}

        for prep in concept.photo_prep:
            item = inventory.get(prep.asset_id)
            if not item or item.id not in ready_assets:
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
            if prep.cutout and item.kind in (AssetKind.headshot, AssetKind.photo):
                try:
                    rgba = cutout(cur_path, pad_pct=0.02)
                    dest = run_dir / "assets" / f"{item.id}__cutout.png"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    rgba.save(dest)
                    ready_assets[item.id].update(path=str(dest.resolve()), width=rgba.width, height=rgba.height, cutout=True)
                except ValueError as e:
                    notes.append(f"{item.id}: cutout skipped ({e})")

        gen = AssetGenerator(comfy, run_dir / "assets") if comfy is not None else None
        bg_path: Path | None = None
        bg_art_map: dict[str, Any] | None = None
        if gen is not None and concept.background_art is not None:
            a = concept.background_art
            art = ArtDirection(description=a.description, subject=a.subject, composition=a.composition,
                               devices=a.devices, color_roles=a.color_roles, style=a.style, lighting=a.lighting,
                               medium=a.medium, tone=a.tone, palette=[resolve_color(brand, c) for c in a.palette])
            calm = CalmLayout(a.composition or "Balanced poster composition with generous calm space for typography.", [(0, 1000)])
            try:
                ref, info = gen.background("background", art, canvas, calm)
                generated.append(info)
                bg_path = (ROOT / ref.path).resolve()
                bg_art_map = json.loads(pt.art_map(str(bg_path), canvas.width, canvas.height))
                notes.append(f"generated background ({info.model}, seed={info.seed}, {info.seconds:.1f}s)")
            except Exception as e:
                notes.append(f"background generation failed ({str(e)[:140]})")

        if bg_path is None and supplied_bgs:
            bg_path = (ROOT / supplied_bgs[0].path).resolve()
            bg_art_map = json.loads(pt.art_map(str(bg_path), canvas.width, canvas.height))
            notes.append(f"using supplied backdrop {supplied_bgs[0].id}")

        if gen is not None and concept.hero_cutout is not None:
            h = concept.hero_cutout
            aspect = h.aspect if h.aspect in ("1:1", "4:5", "3:4", "16:9", "9:16") else "1:1"
            try:
                ref, info = gen.hero_cutout(h.id or "hero", h.subject, aspect=aspect)
                generated.append(info)
                p = (ROOT / ref.path).resolve()
                with Image.open(p) as im:
                    ready_assets[ref.id] = {"path": str(p), "kind": "generated_hero", "width": im.width, "height": im.height}
                notes.append(f"generated hero cutout ({info.model}, {info.seconds:.1f}s)")
            except Exception as e:
                notes.append(f"hero cutout failed ({str(e)[:140]})")

        qr_assets = [{"url": url, "path": str(qr_svg(url, dark=brand.palette["primary"]).resolve())} for url in _brief_urls(brief)]
        phase_times["phase2_assets_s"] = round(time.monotonic() - t_art, 3)

        # ---- 3.5 LAYOUT_PLAN (reasoning low, sees art + art_map, max 2 retry rounds) -------------
        t_lp = time.monotonic()
        matched_skill = skills.get(concept.genre, skills.get("technical_talk", ""))
        lp_payload = json.dumps({
            "canvas": {"width_pt": canvas.width, "height_pt": canvas.height, "safe_box_pt": canvas.safe_box.model_dump()},
            "concept": concept_dict,
            "genre_skill": matched_skill,
            "art_map": {
                "calm_rectangles": (bg_art_map or {}).get("calm_rectangles_lowest_cost_for_each_size"),
                "subject_box": (bg_art_map or {}).get("subject_box"),
                "subject_center_pt": (bg_art_map or {}).get("subject_center_pt"),
            } if bg_art_map else None,
            "has_qr": bool(qr_assets),
            "recent_fingerprints": recent_fps,
        }, ensure_ascii=False)
        lp_images = [bg_path] if bg_path else None
        validated_lp: dict[str, Any] | None = None
        lp_err = ""
        lp_eff = "low" if getattr(llm, "provider_name", "") == "nvidia" else "none"
        for attempt in range(3):
            msg_lp = lp_payload if attempt == 0 else (lp_payload + f"\n\nFIX LAYOUT ERRORS: {lp_err}")
            try:
                raw_lp = llm.generate_json(LAYOUT_PLAN_SYSTEM, msg_lp, images=lp_images, temperature=0.2, reasoning_effort=lp_eff)
                validated_lp, lp_errs = _validate_layout_plan(raw_lp, canvas, bg_art_map)
                if validated_lp is not None:
                    break
                lp_err = "; ".join(lp_errs)
            except Exception as e:
                lp_err = str(e)[:140]
        if validated_lp is None:
            notes.append(f"layout_plan fallback ({lp_err})")
            validated_lp = _fallback_layout_plan(canvas)
        layout_plan = validated_lp
        (run_dir / "plan.json").write_text(json.dumps({"concept": concept_dict, "layout_plan": layout_plan}, indent=1, ensure_ascii=False), encoding="utf-8")
        phase_times["phase2_5_layout_plan_s"] = round(time.monotonic() - t_lp, 3)

        # ---- 3.6 Place invariants BEFORE designer loop -------------------------------------------
        t_p3 = time.monotonic()
        brand_info = json.loads(pt.brand_info(brand.key))
        canvas_info = json.loads(pt.canvas_info(fmt, brand.key))
        rect_logo_meta = brand.logos.get("rectangle") or next(iter(brand.logos.values()))
        orig_logo_path = (ROOT / rect_logo_meta.path).resolve()
        plate_hex = _logo_plate_hex(orig_logo_path) or "#1e2942"

        # Sample logo zone luminance on bg_art (if present) to choose keyed white logo vs header strip
        safe = canvas.safe_box
        target_w_pct = min(brand.logo_rules.max_width_pct, 42.0)
        logo_w = round(canvas.width * (target_w_pct / 100.0), 1)
        logo_h = round(logo_w / max(rect_logo_meta.aspect, 0.5), 1)
        max_h = canvas.height * (brand.logo_rules.max_height_pct / 100.0)
        if logo_h > max_h:
            logo_h = round(max_h, 1)
            logo_w = round(logo_h * max(rect_logo_meta.aspect, 0.5), 1)
        logo_x, logo_y = round(safe.x, 1), round(safe.y, 1)
        use_keyed_logo = False
        if bg_path is not None:
            with Image.open(bg_path) as bim:
                bim_rgb = bim.convert("RGB").resize((round(canvas.width), round(canvas.height)))
                crop = np.array(bim_rgb.crop((round(logo_x), round(logo_y), round(logo_x + logo_w), round(logo_y + logo_h))))
                zone_lum = float(np.median(pixels.lum_array(crop)))
                use_keyed_logo = zone_lum < 0.55

        bg_ids: list[int] = []
        front_pad_ids: list[int] = []
        front_logo_qr_ids: list[int] = []
        locked_ids: set[int] = set()
        snap_dir = run_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        snapshots: list[dict[str, Any]] = []

        async with VectorCraftSession(roots=[ROOT], watch=watch) as vc:
            await vc.command("file.new", width=canvas.width, height=canvas.height, name=name)

            # Place bg_art, logo (+ header strip on light), and QR deterministically
            init_steps: list[dict[str, Any]] = []
            if bg_path is not None:
                idx_bg = len(init_steps)
                init_steps.append({"id": "file.place", "params": {"path": str(bg_path), "rect": [0, 0, canvas.width, canvas.height]}})
                init_steps.append({"id": "object.setProps", "params": {"ids": [f"${idx_bg}.ids.0"], "name": "bg_art"}})
            if use_keyed_logo:
                logo_file = _keyed_white_logo(orig_logo_path, plate_hex)
            else:
                logo_file = orig_logo_path
                strip_h = round(logo_y + logo_h + 24.0, 1)
                init_steps.append({"id": "draw_shape", "params": {"shape": "rectangle", "x": 0, "y": 0, "width": canvas.width, "height": strip_h, "fill": plate_hex, "stroke": "none", "name": "header_logo_strip"}})
            idx_logo = len(init_steps)
            init_steps.append({"id": "file.place", "params": {"path": str(logo_file), "rect": [logo_x, logo_y, logo_w, logo_h]}})
            init_steps.append({"id": "object.setProps", "params": {"ids": [f"${idx_logo}.ids.0"], "name": "logo"}})

            for qi, qr in enumerate(qr_assets):
                qr_sz = 140.0
                qx = round(safe.right - qr_sz - qi * (qr_sz + 16.0), 1)
                qy = round(safe.bottom - qr_sz, 1)
                init_steps.append({"id": "draw_shape", "params": {"shape": "rectangle", "x": round(qx - 8.0, 1), "y": round(qy - 8.0, 1), "width": qr_sz + 16.0, "height": qr_sz + 16.0, "radius": 8, "fill": "#ffffff", "stroke": "none", "name": f"qr_pad_{qi}"}})
                idx_qr = len(init_steps)
                init_steps.append({"id": "file.place", "params": {"path": qr["path"], "rect": [qx, qy, qr_sz, qr_sz]}})
                init_steps.append({"id": "object.setProps", "params": {"ids": [f"${idx_qr}.ids.0"], "name": f"qr_{qi}"}})

            await vc.batch(init_steps, atomic=True)
            pre_info = await vc.inspect()
            for n in _flatten_nodes(pre_info):
                nid = n.get("id")
                nlow = str(n.get("name") or "").lower()
                if nid is not None and nlow.startswith(("bg_art", "header_logo_strip", "logo", "qr_")):
                    locked_ids.add(int(nid))
                    if nlow.startswith("bg_art"):
                        bg_ids.append(int(nid))
                    elif nlow.startswith("qr_pad_"):
                        front_pad_ids.append(int(nid))
                    elif nlow.startswith(("logo", "qr_")):
                        front_logo_qr_ids.append(int(nid))

            async def _enforce_z_order() -> None:
                if bg_ids:
                    await vc.command("object.arrange.sendToBack", ids=bg_ids)
                if front_pad_ids:
                    await vc.command("object.arrange.bringToFront", ids=front_pad_ids)
                if front_logo_qr_ids:
                    await vc.command("object.arrange.bringToFront", ids=front_logo_qr_ids)

            # ---- 3.7 Slim DESIGNER loop --------------------------------------------------------
            async def handle_tool(tool_name: str, args: dict[str, Any]) -> ToolResult:
                nonlocal last_checks
                bad_locked = _locked_ids_in_call(tool_name, args, locked_ids)
                if bad_locked:
                    return ToolResult(json.dumps({"error": f"Cannot modify locked invariant element(s) {bad_locked} (bg_art/logo/QR are pre-placed and locked)."}))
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
                        return ToolResult(json.dumps(await vc.call("draw_shape", args), ensure_ascii=False))
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "vc_draw_path":
                    try:
                        return ToolResult(json.dumps(await vc.call("draw_path", args), ensure_ascii=False))
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "vc_apply_effect":
                    try:
                        return ToolResult(json.dumps(await vc.call("apply_effect", args), ensure_ascii=False))
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "vc_inspect":
                    try:
                        res = await vc.call("doc_inspect", {k: v for k, v in args.items() if v is not None})
                        return ToolResult(json.dumps(res, ensure_ascii=False)[:8000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "find_icon":
                    avail = _available_icons()
                    if not avail:
                        return ToolResult(json.dumps({"error": "no local icons found"}))
                    chosen = choose_icon(str(args.get("label") or ""), None, set(avail))
                    return ToolResult(json.dumps({"icon": chosen, "path": str(avail[chosen])}))
                if tool_name == "check_and_preview":
                    await _enforce_z_order()
                    await vc.export(png_path, scale=canvas.export_scale)
                    await vc.export(svg_path, outlineText=False)
                    info = await vc.inspect()
                    if canvas.height >= 1600:
                        tiny_ids = []
                        for n in _flatten_nodes(info):
                            if n.get("kind") != "Type" or n.get("visible") is False or n.get("id") is None:
                                continue
                            if str(n.get("fill", "")).lower() == "none" or (n.get("opacity") is not None and float(n["opacity"]) <= 0.35):
                                continue
                            nb = _box_of(n)
                            sz = float(n.get("size") or (nb.h * 0.7 if nb else 20.0))
                            if sz < 18.0:
                                tiny_ids.append(n["id"])
                        if tiny_ids:
                            await vc.command("text.setStyle", ids=tiny_ids, size=20.0)
                            await vc.export(png_path, scale=canvas.export_scale)
                            await vc.export(svg_path, outlineText=False)
                            info = await vc.inspect()
                    last_checks = _evaluate_render(
                        png_path, svg_path, brief, brand, canvas, info,
                        has_bg_art=bg_path is not None,
                        design_direction=concept_dict,
                        layout_plan=layout_plan,
                        bg_art_map=bg_art_map,
                        is_keyed_logo=use_keyed_logo,
                    )
                    snap_idx = len(snapshots) + 1
                    snap_vcf = snap_dir / f"snap_{snap_idx:02d}.vectorcraft"
                    await vc.export(snap_vcf)
                    snapshots.append({
                        "round": snap_idx,
                        "vcf": snap_vcf,
                        "errors": list(last_checks.get("errors") or []),
                        "design_score": int(last_checks.get("design_score", 0)),
                        "checks": last_checks,
                    })
                    return ToolResult(json.dumps(last_checks, ensure_ascii=False, indent=1), images=[png_path])
                return ToolResult(json.dumps({"error": f"unknown tool {tool_name!r}"}))

            brief_payload = {
                "canvas": canvas_info,
                "brand": brand_info,
                "brief": brief.model_dump(exclude_none=True, exclude_defaults=True),
                "concept": concept_dict,
                "layout_plan": layout_plan,
                "genre_skill": matched_skill,
                "subject_box": (bg_art_map or {}).get("subject_box"),
                "calm_rectangles": (bg_art_map or {}).get("calm_rectangles_lowest_cost_for_each_size"),
                "locked_ids": sorted(locked_ids),
                "fonts_available": fonts_available,
                "assets": ready_assets,
                "icons": _suggested_icons(brief),
                "instruction": "bg_art, logo, and QR are already placed and locked. Measure all text in Turn 1, place all text/scrims/cutouts inside layout_plan.zones in Turn 2, then refine until checks and design checks pass.",
            }
            init_images = [bg_path] if bg_path else None
            final_text, counts = await llm.tool_loop(
                DESIGNER_SYSTEM_V2,
                json.dumps(brief_payload, ensure_ascii=False),
                TOOLS,
                handle_tool,
                images=init_images,
                max_turns=max_turns,
                temperature=0.2,
                reasoning_effort="low" if getattr(llm, "provider_name", "") == "nvidia" else "none",
                log_path=run_dir / "agent.log",
                stop_on_pass=True,
                deadline_monotonic=(t_run0 + time_cap_s) if time_cap_s is not None else None,
                soft_deadline_monotonic=(t_run0 + 0.70 * time_cap_s) if time_cap_s is not None else None,
                mutating_tools={"vc_batch", "vc_command", "vc_draw_shape", "vc_draw_path", "vc_apply_effect"},
                forced_checkpoint_tool="check_and_preview",
            )
            time_cap_hit = bool(getattr(llm, "time_cap_hit", False)) or (time_cap_s is not None and (time.monotonic() - t_run0) >= time_cap_s)
            if time_cap_hit or not snapshots:
                await handle_tool("check_and_preview", {})

            if snapshots:
                best = min(
                    snapshots,
                    key=lambda s: (
                        1 if (s["checks"].get("text_nodes_count", 0) == 0 or any("missing from SVG" in e for e in s["errors"])) else 0,
                        len(s["errors"]),
                        s["design_score"],
                        -s["round"],
                    ),
                )
                best_round = best["round"]
                if best["round"] != snapshots[-1]["round"]:
                    await vc.command("file.open", path=str(best["vcf"]))
                    notes.append(f"restored best snapshot round {best_round}")

            await _enforce_z_order()
            await vc.export(png_path, scale=canvas.export_scale)
            await vc.export(svg_path, outlineText=False)
            await vc.export(pdf_path)
            await vc.export(vcf_path)
            info = await vc.inspect()
            last_checks = _evaluate_render(
                png_path, svg_path, brief, brand, canvas, info,
                has_bg_art=bg_path is not None,
                design_direction=concept_dict,
                layout_plan=layout_plan,
                bg_art_map=bg_art_map,
                is_keyed_logo=use_keyed_logo,
            )
            fingerprint = compute_layout_fingerprint(info, canvas, concept_dict, layout_plan, last_checks.get("design_checks") or {})
        phase_times["phase3_designer_s"] = round(time.monotonic() - t_p3, 3)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        notes.append(f"aborted: {error_msg}")
    finally:
        phase_times["total_s"] = round(time.monotonic() - t_run0, 3)
        result = FreehandResult(
            ok=png_path.exists() and error_msg is None,
            passed=bool(last_checks.get("passed")) and error_msg is None,
            run_dir=run_dir,
            png=png_path if png_path.exists() else None,
            pdf=pdf_path if pdf_path.exists() else None,
            vectorcraft=vcf_path if vcf_path.exists() else None,
            svg=svg_path if svg_path.exists() else None,
            generated=generated,
            tool_calls=counts,
            checks=last_checks,
            final_summary=final_text or (error_msg or ""),
            notes=notes,
            best_round=best_round,
            time_cap_hit=time_cap_hit,
        )
        report = {
            "mode": "freehand_v2",
            "model": llm.name,
            "concept": concept_dict,
            "layout_plan": layout_plan,
            "layout_fingerprint": fingerprint,
            "ok": result.ok,
            "passed": result.passed,
            "reviewed": bool(counts.get("check_and_preview")),
            "best_round": best_round,
            "time_cap_hit": time_cap_hit,
            "phase_times": phase_times,
            "turns": getattr(llm, "turn_logs", []),
            "token_usage": {
                "llm_calls": getattr(llm, "call_count", 0),
                "prompt_tokens": getattr(llm, "total_prompt_tokens", 0),
                "completion_tokens": getattr(llm, "total_completion_tokens", 0),
            },
            "generated": [g.__dict__ for g in generated],
            "tool_calls": counts,
            "notes": notes,
            "checks": last_checks,
            "final_summary": result.final_summary,
            "error": error_msg,
            "outputs": {
                "png": str(png_path), "pdf": str(pdf_path),
                "vectorcraft": str(vcf_path), "svg": str(svg_path),
            },
        }
        (run_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


def make_poster_freehand_v2(*args, **kwargs) -> FreehandResult:
    return asyncio.run(make_poster_freehand_v2_async(*args, **kwargs))
