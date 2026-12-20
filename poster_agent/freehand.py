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
import random
import re
import time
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
from poster_agent.layout.fonts import FontBook
from poster_agent.layout.icons import choose_icon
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
    person_selector: str | None = None  # e.g. "second person from left" for group photos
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
- Keep `background_art` null if a supplied `background` (`bg__*`) already appears in `asset_inventory`, or if a clean solid/gradient/vector composition suits the brief better (or if no generation is requested).
- Match `tone` (`light` vs `dark`) and palette genuinely to the brief — do NOT default to dark navy backgrounds unless the event specifically asks for night/dusk/dark tech! For daytime, architecture, campus, craft, design, or wellness events, prefer bright sunlit paper/linen, warm sandstone/terracotta, or soft botanical light tones (`tone: "light"`).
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


def _logo_plate_hex(path: Path) -> str | None:
    """Detect solid opaque corner colour (#rrggbb) of a brand logo image, or None if transparent."""
    try:
        with Image.open(path) as im:
            rgba = im.convert("RGBA")
            w, h = rgba.size
            pts = [rgba.getpixel((0, 0)), rgba.getpixel((w - 1, 0)),
                   rgba.getpixel((0, h - 1)), rgba.getpixel((w - 1, h - 1))]
            if min(p[3] for p in pts) < 230:
                return None
            r = round(sum(p[0] for p in pts) / 4)
            g = round(sum(p[1] for p in pts) / 4)
            b = round(sum(p[2] for p in pts) / 4)
            return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return None


_COMPOSITION_ARCHETYPES: list[dict[str, str]] = [
    {"id": "gallery_inset_frame", "summary": "Full-bleed art/texture fills the outer canvas; a tall full-height crisp white/ivory inset card (#f8fafc, y=56..1864, stylize.dropShadow) OR top-title + lower-details split frames all 4 edges cleanly — NEVER shrink the card to just the bottom half!"},
    {"id": "airy_white_bottom_fade", "summary": "Crisp #ffffff/#f7fafc upper canvas with bold dominant display type and thin rules; photo/backdrop placed in the lower half with a tall linear #ffffff fade gradient covering its seam."},
    {"id": "split_curved_sheet", "summary": "Rich dark #1e2942 top hero zone carrying the blended logo and display title, meeting a tall rounded light sheet (radius 36, #ffffff) below with icon-badged highlights and dark footer band."},
    {"id": "duotone_wash_cutout", "summary": "Monotone or two-tone brand gradient wash (opacity 0.60-0.82) tinting full-bleed art + luminous radial glow, crisp hero cutout/subject, reversed accent hook bar, and stacked display title."},
    {"id": "editorial_plaque_crest", "summary": "Light gallery paper (#f4f8fb) anchored by a slim full-width #1e2942 top header bar or a compact tight-fitted rectangular crest plaque around the logo (zero hanging circles/arches), tracked uppercase kickers, and structured lower columns/strip."},
]

_HERO_MOTIFS: list[dict[str, str]] = [
    {"id": "ghost_outline_layer", "summary": "Giant low-opacity stroked watermark year or short key word (fill: none, opacity: 24) layered behind a solid/gradient dominant event headline."},
    {"id": "ribbon_hook_bar", "summary": "Dominant headline paired with a high-contrast solid reversed accent ribbon pill/strip carrying the hook, tagline, or key date."},
    {"id": "diagonal_gradient_caps", "summary": "Tall condensed or bold display headline filled with a multi-stop diagonal linear gradient + soft dropShadow, anchored by thin horizontal rules."},
    {"id": "tracked_kicker_rules", "summary": "Wide-tracked Light uppercase eyebrow (tracking: 280) flanked by gradient hairline rules over an oversized warm-gold/teal display title."},
    {"id": "pill_and_split_axis", "summary": "Asymmetric 2-column grid anchored by a crisp 6pt vertical color accent bar, compact rounded pill tags, and clean tabular details."},
]

_COLOR_HARMONIES: list[dict[str, Any]] = [
    {"id": "warm_terracotta_cream", "note": "Warm cream paper #fcf8f2, deep espresso ink #241715, burnt terracotta #c2410c, warm gold #d97706 (bright daytime paper ground)"},
    {"id": "emerald_botanical_light", "note": "Crisp botanical ivory #f6fbf8, deep pine #0f3d39, emerald #059669, soft sage accent #85cebd (fresh light ground)"},
    {"id": "electric_coral_editorial", "note": "Clean gallery white #ffffff, deep charcoal #182032, punchy vermilion-coral #e11d48 / #ea580c, soft mist #f1f5f9"},
    {"id": "marigold_champagne", "note": "Warm champagne cream #fdf8ef, velvet plum-slate #23192d, rich marigold #d97706, deep teal #0f766e accent"},
    {"id": "deep_teal_cyan", "note": "Midnight navy #1e2842, cerulean #0e7490, luminous mint #85cebd, pale ice #f3f7fa"},
]


_TYPOGRAPHY_VOICES: list[dict[str, str]] = [
    {"id": "editorial_serif_contrast", "note": "Georgia Bold display + Georgia Italic accent/eyebrow + Barlow Regular clean body metadata"},
    {"id": "industrial_impact_poster", "note": "Impact Regular tight display headline + Bahnschrift Bold subheads + Corbel Regular structured grid"},
    {"id": "condensed_geometric_stack", "note": "Barlow Condensed Bold tall compressed hero + Montserrat Light wide-tracked kicker + Barlow Regular details"},
    {"id": "modern_humanist_clean", "note": "Montserrat ExtraBold wall-to-wall display + Candara Bold/Regular warm readable highlights"},
    {"id": "classic_crest_cambria", "note": "Cambria Bold institutional serif headline + Trebuchet MS Bold labels + Barlow Regular metadata"},
]


def _available_fonts_summary() -> dict[str, list[str]]:
    """Return {family: [styles]} guaranteed available in both FontBook and VectorCraft."""
    book = FontBook()
    candidates = [
        ("Montserrat", ["ExtraBold", "Bold", "Regular", "Light"]),
        ("Barlow", ["Bold", "Regular"]),
        ("Barlow Condensed", ["Bold", "Regular"]),
        ("Georgia", ["Bold", "Italic", "Regular"]),
        ("Impact", ["Regular"]),
        ("Bahnschrift", ["Bold", "Regular"]),
        ("Candara", ["Bold", "Regular"]),
        ("Corbel", ["Bold", "Regular"]),
        ("Trebuchet MS", ["Bold", "Regular"]),
        ("Cambria", ["Bold"]),
    ]
    out: dict[str, list[str]] = {}
    for fam, styles in candidates:
        avail = [st for st in styles if (fam.casefold(), st.casefold()) in book._files]
        if avail:
            out[fam] = avail
    return out


def _sample_creative_directions(seed: int | None = None) -> tuple[int, list[dict[str, Any]]]:
    """Sample 3 contrasting studio direction candidates to break model mode-collapse."""
    used_seed = random.SystemRandom().randrange(1, 2**31 - 1) if seed is None else int(seed)
    rng = random.Random(used_seed)
    archs = rng.sample(_COMPOSITION_ARCHETYPES, 3)
    motifs = rng.sample(_HERO_MOTIFS, 3)
    colors = rng.sample(_COLOR_HARMONIES, 3)
    voices = rng.sample(_TYPOGRAPHY_VOICES, 3)
    options = [
        {
            "option": i + 1,
            "archetype": archs[i],
            "hero_motif": motifs[i],
            "color_harmony": colors[i],
            "typography_voice": voices[i],
        }
        for i in range(3)
    ]
    return used_seed, options


def _available_icons() -> dict[str, Path]:
    icons_dir = ROOT / "brands" / "icons"
    if not icons_dir.exists():
        return {}
    return {p.stem: p.resolve() for p in sorted(icons_dir.glob("*.svg"))}


def _suggested_icons(brief: Brief) -> dict[str, str]:
    """Match brief feature lines and standard metadata cues to real SVG icons in brands/icons/."""
    avail = _available_icons()
    if not avail:
        return {}
    out: dict[str, str] = {}
    for label in list(brief.extra_lines) + list(brief.theme_lines):
        key = label.strip()
        if key:
            out[key] = str(avail[choose_icon(key, None, set(avail))])
    for cue in ("date", "time", "venue"):
        if cue in avail:
            out[cue] = str(avail[cue])
        else:
            out[cue] = str(avail[choose_icon(cue, None, set(avail))])
    return out


CONCEPT_SYSTEM = """You are a creative director pitching ONE bold, distinctive visual concept before layout execution begins.
Three contrasting `creative_options` are supplied from the studio dice so different posters never look identical.
Pick the option that best amplifies the brief (or boldly adapt one of its parts) while honoring `brand.forbidden_grounds` and asset availability:
- Never repeat generic SaaS web-UI stacked translucent cards OR default every poster to dark navy `#1e2842`! Pick light cream, crisp paper, warm terracotta, botanical green, or rich dark tones strictly based on what makes the brief pop (while keeping any solid-field dark logo on an explicit top header strip or elevated white/navy crest).
- Pair an expressive `typography_voice` (from `creative_options` / `fonts_available`), plan large legible typography (`110–175pt` hero, `28–36pt` body/details, `>= 20pt` labels — never tiny 12–16pt UI text!), fill the canvas confidently without >15% dead bands, and size any `generated_hero` / `cutout` bold (`35-55%` poster height).
- Return ONE JSON object:
{
  "chosen_archetype": str,
  "chosen_motif": str,
  "typography_voice": str,
  "texture_motif": str,
  "concept_name": str,
  "ground_style": "light_white | dark_navy | full_art_fade | inset_card | duotone_wash",
  "palette_hexes": ["#ground", "#dominant_type", "#accent_1", "#accent_2"],
  "logo_strategy": "header_fade_plate_hex | white_header_strip | elevated_plaque",
  "hero_treatment": str,
  "blending_plan": str,
  "pitch": str
}"""


DESIGNER_SYSTEM = """You are a senior studio graphic designer creating an award-worthy institutional event poster directly inside VectorCraft.
Follow the chosen `design_direction` concept boldly — make every poster look like authentic printed graphic design, NEVER flat UI cards or uniform stacked lines!

CRAFT & STUDIO QUALITY RULES (make every poster look custom-designed by a human studio, NEVER web-dashboard boxes):
1. LOGO SEAMLESS INTEGRATION (CRITICAL — zero pasted-sticker seams):
   - Brand logos in `brand.logos` carry `solid_field: true` and `plate_hex` (e.g. `#1e2942`, dark navy box!). NEVER drop a dark navy logo box directly onto a bright photo, gradient, or darker sky (`#050a18`) where its rectangular border sticks out!
   - Either: (a) Draw a **full-width top header band filled with a vertical linear gradient starting SOLID `plate_hex` (`#1e2942`, `opacity: 1.0` across `offset 0.0..0.65` behind the whole logo) fading smoothly to `opacity: 0.0` at `offset 1.0`** — so the logo vanishes seamlessly into the band AND the band melts seamlessly into the art! Prefer `rectangle` (`3.08:1`) in this band.
   - Or: (b) On light/cream posters, NEVER draw oversized hanging circles, arch blobs, or extra empty space behind/below the logo! House it inside EITHER: a **slim full-width `plate_hex` (`#1e2942`) top header strip (`0..180pt` tall)**, OR a **compact tight-fitted rectangular corner tab (`max 24–28pt` padding around the logo, `radius: 0..10`, no dangling circle/arch)**, OR set `rectangle`/`quadrangle` cleanly inside a `#ffffff` editorial card.
2. BLENDING, FADING & ATMOSPHERIC DEPTH (never hard edges between art and ground):
   - When using a `background_art` backdrop or photo:
     * **Light / Editorial Fade (`Swagatham` / `AI in Agriculture` style):** Place art in the lower or side canvas over `#ffffff`/`#f3f7fa`, then cover its top/side edge with a tall **linear fade scrim matching the ground** (`opacity 1.0 -> 0.0`) so photo and white paper melt together seamlessly.
     * **Gallery Inset Frame (`Electric Conclave` style):** Place rich texture/art full-bleed `[0,0,w,h]`, draw a dark tint or crisp keyline frame, and float an inset `#ffffff` (or `#f8fafc`) card with `stylize.dropShadow` (`blur: 18, opacity: 35`) for crisp typography while the art frames all 4 edges!
     * **Atmospheric Tinted Canvas (`Technology Day` / Cultural style):** Place dark/dusk art full-bleed, layer subtle **linear edge/band gradient washes** (`kind: "linear"`, `opacity 0.0 -> 0.78`), and keep crisp geometric rings (`fill: "none"`, `opacity: 14`) — NEVER use filled radial-gradient ellipses (they leave visible oval seams in VectorCraft) and avoid stacking dark translucent boxes!
3. RICH HARMONIOUS COLOR BEYOND TWO FLAT HEXES (STOP defaulting to dark blue!):
   - Only use dark `#1e2842` full-canvas backgrounds when `design_direction` is explicitly dark-mood; for light/warm/daytime concepts, build bright cream `#fcf8f2`, gallery `#ffffff`, botanical `#f6fbf8`, or warm terracotta/coral/emerald blocks (placing the `#1e2942` logo inside a clean top navy header bar or elevated crest plaque with clear margin). Honor `forbidden_grounds` (never use brand accent `#85cebd` as a full background).
4. EXPRESSIVE, LARGE-SCALE STUDIO TYPOGRAPHY (pick `{font, style}` directly from `fonts_available`):
   - **Follow `design_direction.typography_voice`:** Pair contrasting fonts (`Georgia` Bold/Italic serif authority, `Impact` Regular tight condensed impact, `Bahnschrift` Bold, `Cambria` Bold, `Candara`, `Corbel`, `Barlow Condensed` Bold, `Montserrat` ExtraBold/Light) — NEVER invent unsupported font styles (note: `Impact` uses `Regular`; `Cambria` uses `Bold`).
   - **Readable Poster Scale (1080x1920 — NO microscopic text!):** Every line must read cleanly from across a room: eyebrows/labels **`>= 20pt`**, metadata/highlights/URLs **`28–36pt`**, subheads/tagline **`34–44pt`**, hero headline **`110–175pt`** wall-to-wall (`80-95%` safe width). Never shrink body details or highlights to `14–20pt`! Paint hero titles with `paint.setFill` gradient + subtle `stylize.dropShadow` over art!
   - **Layered Display Depth:** Combine contrasting voices: wide-tracked uppercase eyebrow (`tracking: 220`, `size >= 20`) flanked by hairline rules, dominant display hero, an optional **giant stroked/ghost watermark year or motif (`fill: "none"`, `stroke: "#85cebd"`, `opacity: 0.22`) layered behind the solid hero**, and a **reversed solid accent ribbon bar** for the key hook/subtitle/CTA!
5. ANTI-UI-CARD POSTER CRAFT, BALANCED DENSITY & GRAPHIC TEXTURE:
   - **Ban SaaS UI boxes, bottom-cramming & dead space:** Do NOT stack rounded translucent boxes (`radius: 16..24`) unless building `gallery_inset_frame` or `split_curved_sheet`. **NEVER compress the logo, title, and all text into the bottom half leaving the top 40–50% blank!** Place the logo in the top zone (`y <= 250pt`), spread hero display across upper/mid zones (`y = 220..820`), let focal art shine cleanly, and anchor highlights/metadata/QR across the lower third (`y = 1150..1860`) so empty voids never exceed `26%` total or `14%` in one band!
   - **Tactile Vector Craft Details:** Add crisp studio texture matching `design_direction.texture_motif`: e.g., a subtle corner `4x6` dot-matrix grid (`4pt` circles at `opacity: 22` in one `draw_path`), a dotted curved trajectory arc built from small circle subpaths inside `draw_path` (NEVER pass `strokeDasharray`), or an oversized low-opacity cropped geometric ring/halo (`opacity: 14`).
6. HERO CUTOUT & FEATURED SUBJECT PLACEMENT (`assets`):
   - Whenever `assets` contains a `generated_hero` (`cutout__*` / `hero__*`) or framed portrait (`headshot`/`photo`): make it a **commanding foreground anchor (`35-55%` of poster height)** — NEVER shrink a hero cutout into a tiny postage stamp!
   - Stage cutouts in their own dedicated hero showcase zone (beside an asymmetric title column, above the footer, or centered on a glowing radial halo/plinth) so NO text box overlaps the cutout's bounding box.

HARD GUARDRAILS
1. VERBATIM COPY: Every printed word MUST come from BRIEF (exact words; you may change letter case). Never invent taglines, venue/college names not in BRIEF, dates, prices, or extra copy. Every field in BRIEF MUST appear on the poster. Short structural labels (`DATE`, `TIME`, `VENUE`, `HIGHLIGHTS`, `CHIEF GUEST`, `SCAN TO REGISTER`) are allowed.
2. INSTITUTION LOGO: Place unaltered inside `safe_box` with >= `clear_space_pt` margin from edges and other text/graphics. Follow `max_width_pct` and `max_height_pct`.
3. LEGIBILITY & NO OVERLAP: All text inside `safe_box`, WCAG contrast >= 3.0 display (>= 24pt), >= 4.5 body. Keep `background_art` subject (`subject_center_pt`) unobstructed and place text in `calm_rectangles` or over soft scrims/cards. Never overlap text boxes (except an intentional ghosted/stroked watermark at `opacity <= 0.30`), QR codes, or cutouts.
4. EDIT EXISTING OBJECTS — NEVER DUPLICATE: Modify via `text.setStyle`, `object.move`, `paint.setFill`, `effect.apply`, or `edit.clear` (`{"ids": [id]}`). Use raw characters (`&`, never `&amp;`).
5. FINISH ONCE PASSED: Keep refining and calling `check_and_preview()` until `"passed"` is `true` AND the PNG genuinely looks studio-crafted, balanced, and seamless (no logo box seam!). Then stop and summarize.

VECTORCRAFT CHEATSHEET (document is ALREADY open at canvas width x height in pt; y=0 is top)
- `vc_batch` chains steps with `$N.id` (for `draw_shape`, `draw_path`, `text.create`) or `$N.ids.0` (ONLY for `file.place`). **Index `$N` is the 0-based index of the step in THAT batch.** Inside `vc_batch`, use step ids `"draw_shape"`, `"draw_path"`, `"apply_effect"`, `"effect.apply"`, `"file.place"`, `"text.create"`, `"text.setStyle"`, `"paint.setFill"`, `"paint.setStroke"`, `"object.setProps"`, `"edit.clear"`, `"object.arrange.bringToFront"`, `"object.arrange.sendToBack"` (NEVER `"vc_draw_shape"`/`"vc_draw_path"`/`"object.toBack"`, and NEVER guess IDs in `vc_inspect(ids=[...])` — use `vc_inspect(depth=1)` or `kind="Type"`). Never re-place a second `bg_art` later unless you call `object.arrange.sendToBack` immediately.
- Place Image / Logo / SVG (`file.place` requires `"rect": [x, y, w, h]` — NEVER pass `x`/`y`/`width`/`height`/`name` directly inside `file.place`!):
  `{"id": "file.place", "params": {"path": "<abs path>", "rect": [x, y, w, h]}}` followed by `{"id": "object.setProps", "params": {"ids": ["$0.ids.0"], "name": "logo"}}` (for background art, use `"rect": [0, 0, 1080, 1920]`, `"name": "bg_art"`).
- Seamless Logo Header Gradient (on dark/art poster — matches `plate_hex` #1e2942 invisibly at top, fades smoothly into art):
  `{"id": "draw_shape", "params": {"shape": "rectangle", "x": 0, "y": 0, "width": 1080, "height": 230, "fill": {"gradient": {"kind": "linear", "start": [0, 0], "end": [0, 230], "stops": [{"offset": 0.0, "color": "#1e2942", "opacity": 1.0}, {"offset": 0.65, "color": "#1e2942", "opacity": 1.0}, {"offset": 1.0, "color": "#1e2942", "opacity": 0.0}]}}, "stroke": "none", "name": "logo_header_fade"}}`
- Soft Scrim Band (full-width linear fade over busy art so text stays legible without a box edge):
  `{"id": "draw_shape", "params": {"shape": "rectangle", "x": 0, "y": 540, "width": 1080, "height": 680, "fill": {"gradient": {"kind": "linear", "start": [0, 540], "end": [0, 1220], "stops": [{"offset": 0.0, "color": "#090f1d", "opacity": 0.0}, {"offset": 0.5, "color": "#090f1d", "opacity": 0.72}, {"offset": 1.0, "color": "#090f1d", "opacity": 0.0}]}}, "stroke": "none", "name": "mid_scrim"}}`
- Live Text (`text.create` accepts ONLY `{x, y, text, font, style, size, color, justify, area}` — put `tracking` in `text.setStyle`. WARNING: `text.setStyle` `leading` is in **ABSOLUTE POINTS (`pt`)** like `110` or `"auto"`, NEVER a `1.1` multiplier! Omit `leading` in `text.setStyle` unless passing `pt >= size`):
  `{"id": "text.create", "params": {"x": 60, "y": 300, "text": "TITLE", "font": "Montserrat", "style": "ExtraBold", "size": 140, "color": "#ffffff", "justify": "left", "area": {"width": 960, "height": 180, "fit": "autoHeight"}}}`
  `{"id": "paint.setFill", "params": {"ids": ["$N.id"], "gradient": {"kind": "linear", "angle": 25, "stops": [{"offset": 0.0, "color": "#ffffff"}, {"offset": 0.55, "color": "#a7f3d0"}, {"offset": 1.0, "color": "#38bdf8"}]}}}`
  `{"id": "effect.apply", "params": {"ids": ["$N.id"], "effect": "stylize.dropShadow", "params": {"x": 0, "y": 6, "blur": 14, "opacity": 55, "color": "#090f1d"}}}`
- Ghosted/Stroked Display Layer (subtle behind hero title):
  `text.create` -> `{"id": "paint.setFill", "params": {"ids": ["$N.id"], "none": true}}` -> `{"id": "paint.setStroke", "params": {"ids": ["$N.id"], "color": "#85cebd", "width": 2.5}}` -> `{"id": "object.setProps", "params": {"ids": ["$N.id"], "opacity": 25}}`
- Warped / Masked Graphics: `effect.apply` with `"warp.arc"`/`"warp.rise"` (`{"bend": 14}`) or `"threeD.extrude"`; `object.clippingMask.make` (`ids: [img_id, ellipse_id]`).
- Icons (`brands/icons/*.svg`): Ready vector `.svg` paths for event features & metadata are supplied in `icons` (or call `find_icon`). Place them with `file.place` (`"rect": [x, y, 28, 28]`). NOTE: these SVGs use dark black strokes — place them inside crisp bright circular pills (`#f0f9f6` or `#85cebd` or `#ffffff`) OR recolor the SVG `Group` stroke white with `"target": "contents"`: `{"id": "paint.setStroke", "params": {"ids": ["$N.ids.0"], "color": "#ffffff", "width": 2.2, "target": "contents"}}`!
- Fast execution cadence (finish cleanly in 5-8 turns):
  1. Turn 1: Measure ALL text blocks ONCE in one parallel batch (`measure_text` returns `widest_pt`; `fit_text` only checks fit). Set each text box's `area.width` tight (`widest_pt + 20`) so empty trailing width never hits adjacent cutouts; `object.setProps` cannot resize `area` (recreate with `edit.clear` + `text.create` if needed).
  2. Turn 2: Build the complete poster (background/fades/glow/inset card, header+logo, cutouts, layered hero, details, icons on pale pills or recolored white via `target: "contents"`, QR pad) in 1–2 `vc_batch` calls.
  3. Turn 3: Call `check_and_preview()` IMMEDIATELY before any extra inspection! Fix all reported errors + visual polish together in Turn 4, call `check_and_preview()` again, and finish as soon as `"passed": true`."""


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
            "name": "find_icon",
            "description": "Return the best matching local SVG icon file path from brands/icons/ for a short feature label (e.g. 'Robotics', 'Calendar', 'Venue').",
            "parameters": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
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
    best_round: int = 0
    time_cap_hit: bool = False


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


def _evaluate_design_checks(
    img: Image.Image,
    scale: float,
    brief: Brief,
    canvas: CanvasSpec,
    nodes: list[dict[str, Any]],
    active_type: list[dict[str, Any]],
    logo_nodes: list[dict[str, Any]],
    *,
    has_bg_art: bool,
    design_direction: dict[str, Any] | None = None,
    layout_plan: dict[str, Any] | None = None,
    bg_art_map: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Additive design checks answering 'does it look designed' (Stage 2)."""
    checks: dict[str, dict[str, Any]] = {}
    d_errors: list[str] = []

    # 1. title_to_body_ratio >= corpus P10 (1.94x; softened from old hardcoded 3.0x guess)
    sizes = [float(n.get("size") or (_box_of(n).h * 0.7)) for n in active_type if _box_of(n) is not None]
    if len(sizes) >= 2:
        max_sz = max(sizes)
        # Body/detail sizes are those meaningfully smaller than the hero display (or smallest half)
        smaller = sorted(s for s in sizes if s < max_sz * 0.75)
        if smaller:
            body_sz = smaller[len(smaller) // 2]
            ratio = max_sz / max(body_sz, 1.0)
            ratio_floor = 1.94
            try:
                from poster_agent.design_priors import load_priors
                tbr_p10 = (load_priors().get("universal_stats", {}).get("type.title_to_body_ratio") or {}).get("p10")
                if isinstance(tbr_p10, (int, float)) and tbr_p10 >= 1.5:
                    ratio_floor = float(tbr_p10)
            except Exception:
                pass
            ok_ratio = ratio >= ratio_floor
            checks["title_to_body_ratio"] = {"passed": ok_ratio, "ratio": round(ratio, 2), "floor": round(ratio_floor, 2), "title_pt": round(max_sz, 1), "body_pt": round(body_sz, 1)}
            if not ok_ratio:
                d_errors.append(f"title_to_body_ratio {ratio:.2f} < {ratio_floor:.2f} (title {max_sz:.0f}pt vs body {body_sz:.0f}pt)")
        else:
            checks["title_to_body_ratio"] = {"passed": True, "ratio": None}
    else:
        checks["title_to_body_ratio"] = {"passed": True, "ratio": None}

    # 2. dominant element (title or non-bg/non-logo hero graphic) >= 25% of canvas width or height
    logo_ids = {n.get("id") for n in logo_nodes}
    fg_candidates = list(active_type) + [
        n for n in nodes
        if n.get("id") not in logo_ids
        and n.get("visible") is not False
        and _box_of(n) is not None
        and (
            (n.get("kind") == "Image" and not (_box_of(n).w >= canvas.width * 0.85 and _box_of(n).h >= canvas.height * 0.85))
            or (n.get("kind") == "Group" and "qr" not in (n.get("name") or "").lower())
        )
    ]
    max_w_pct = max((_box_of(n).w / canvas.width for n in fg_candidates if _box_of(n)), default=0.0)
    max_h_pct = max((_box_of(n).h / canvas.height for n in fg_candidates if _box_of(n)), default=0.0)
    ok_dom = max(max_w_pct, max_h_pct) >= 0.25
    checks["dominant_element"] = {"passed": ok_dom, "max_w_pct": round(max_w_pct * 100, 1), "max_h_pct": round(max_h_pct * 100, 1)}
    if not ok_dom:
        d_errors.append(f"no dominant element >= 25% of canvas (max w={max_w_pct:.0%}, h={max_h_pct:.0%})")

    # 3. decorative shapes <= decoration_budget (default 3)
    budget = int((design_direction or {}).get("decoration_budget", 3))
    exempt_prefixes = ("scrim", "fade", "header", "footer", "slab", "card", "panel", "navy", "cta", "logo", "qr", "bg", "inset", "rule", "divider", "strip", "hero", "art", "badge", "bullet", "dot", "pill", "frame", "box", "bar")
    exempt_suffixes = ("_bg", "_mask", "_shadow", "-card", "-panel", "-edge", "_slab", "_footer")
    shape_kinds = ("Path", "Shape", "Rectangle", "Rounded Rectangle", "Ellipse", "Polygon", "Star", "Line", "Compound Path")
    deco_nodes: list[str] = []
    icon_count = 0
    for n in nodes:
        if n.get("visible") is False or n.get("id") in logo_ids:
            continue
        kind = str(n.get("kind") or "")
        name_raw = str(n.get("name") or "").strip()
        name_low = name_raw.lower()
        b = _box_of(n)
        if b and b.w >= canvas.width * 0.85 and b.h >= canvas.height * 0.85:
            continue
        if name_low == "<path>" or name_low.endswith(".svg"):
            if name_low.endswith(".svg") and "qr" not in name_low:
                icon_count = 1
            continue
        if "icon" in name_low or (kind == "Group" and b and b.w <= 56 and b.h <= 56 and "qr" not in name_low):
            icon_count = 1
            continue
        if kind in shape_kinds:
            if name_low.startswith(exempt_prefixes) or name_low.endswith(exempt_suffixes):
                continue
            deco_nodes.append(name_low or f"id={n.get('id')}")
    deco_total = len(deco_nodes) + icon_count
    ok_deco = deco_total <= budget
    checks["decorative_budget"] = {"passed": ok_deco, "count": deco_total, "budget": budget}
    if not ok_deco:
        d_errors.append(f"too many decorative devices ({deco_total} > budget {budget})")

    # 4. alignment diversity: fail if all active text blocks share one centered column unless allowed
    allow_center = (
        (layout_plan or {}).get("alignment_axis") == "center"
        or (design_direction or {}).get("chosen_archetype") == "gallery_inset_frame"
    )
    if len(active_type) >= 3 and not allow_center:
        cx_mid = canvas.width / 2.0
        tol_cx = 0.035 * canvas.width
        all_centered = all(abs(_box_of(n).cx - cx_mid) <= tol_cx for n in active_type if _box_of(n) is not None)
        ok_align_div = not all_centered
        checks["alignment_diversity"] = {"passed": ok_align_div, "all_centered": all_centered}
        if not ok_align_div:
            d_errors.append("all text blocks share one centered column without concept/layout_plan permission")
    else:
        checks["alignment_diversity"] = {"passed": True, "all_centered": False}

    # 5. text/art relationship + subject_box overlap
    sbox_raw = (bg_art_map or {}).get("subject_box")
    calm_rects = (bg_art_map or {}).get("calm_rectangles_lowest_cost_for_each_size") or []
    has_card_ground = any(
        str(n.get("name") or "").lower().startswith(("card", "inset", "panel", "navy"))
        for n in nodes
        if _box_of(n) and _box_of(n).w * _box_of(n).h >= 0.25 * canvas.width * canvas.height
    )
    if has_bg_art and (sbox_raw or calm_rects):
        sbox = Box(x=sbox_raw[0], y=sbox_raw[1], w=sbox_raw[2], h=sbox_raw[3]) if sbox_raw else None
        calms = [Box(x=r["x"], y=r["y"], w=r["w"], h=r["h"]) for r in calm_rects]
        has_rel = False
        for n in active_type:
            nb = _box_of(n)
            if not nb:
                continue
            if sbox and min(abs(nb.x - sbox.x), abs(nb.right - sbox.right), abs(nb.y - sbox.y), abs(nb.bottom - sbox.bottom), abs(nb.y - sbox.bottom), abs(nb.bottom - sbox.y)) <= 24.0:
                has_rel = True
                break
            if any(nb.intersection_area(c) >= 0.70 * max(nb.w * nb.h, 1.0) for c in calms):
                has_rel = True
                break
        checks["text_art_relationship"] = {"passed": has_rel}
        if not has_rel:
            d_errors.append("no text block is aligned to subject edge or placed inside a calm rectangle")
        if sbox and not has_card_ground and not (layout_plan or {}).get("allow_subject_overlap"):
            sub_overlaps = []
            for n in active_type:
                nb = _box_of(n)
                if nb and nb.intersection_area(sbox) > 0.35 * max(nb.w * nb.h, 1.0):
                    sub_overlaps.append(f"id={n.get('id')}")
            checks["subject_box_overlap"] = {"passed": not sub_overlaps, "overlapping": sub_overlaps}
            if sub_overlaps:
                d_errors.append(f"text overlaps background subject_box: {sub_overlaps[:4]}")
    else:
        checks["text_art_relationship"] = {"passed": True}

    # 6. aesthetics.py rules adapted for freehand (title_dominance, repeated_text, alignment)
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    aest_fails: list[str] = []
    # 6a. repeated_text (flag exact/standalone short tokens like duplicated phrases >= 4 chars, excluding standalone years 20xx)
    t_norms = [
        (n.get("id"), norm(str(n.get("text") or "")))
        for n in active_type
        if len(norm(str(n.get("text") or ""))) >= 4 and not re.fullmatch(r"20\d{2}", norm(str(n.get("text") or "")))
    ]
    for ida, na in t_norms:
        if any(ida != idb and len(nb) > len(na) and f" {na} " in f" {nb} " for idb, nb in t_norms):
            aest_fails.append(f"repeated_text(id={ida})")
            break
    # 6b. title_dominance (TITLE_LEAD_FAIL = 1.18)
    if len(sizes) >= 2:
        sorted_sz = sorted(sizes, reverse=True)
        next_smaller = [s for s in sorted_sz if s < sorted_sz[0] * 0.99]
        if next_smaller and (sorted_sz[0] / max(next_smaller[0], 1.0)) < 1.18:
            aest_fails.append(f"title_dominance({sorted_sz[0]:.0f}pt vs {next_smaller[0]:.0f}pt)")
    # 6c. alignment left-axes clustering (ignore centered blocks; max 4 left axes to allow 2-col metadata)
    cx_mid = canvas.width / 2.0
    lefts = sorted(
        _box_of(n).x for n in active_type
        if _box_of(n) is not None and abs(_box_of(n).cx - cx_mid) > 0.035 * canvas.width
    )
    axes: list[float] = []
    tol_ax = 0.008 * canvas.width
    for x in lefts:
        if not axes or x - axes[-1] > tol_ax:
            axes.append(x)
    if len(axes) > 4:
        aest_fails.append(f"alignment({len(axes)} left axes > 4)")
    checks["aesthetics_rules"] = {"passed": not aest_fails, "failures": aest_fails}
    if aest_fails:
        d_errors.append("aesthetics check failed: " + ", ".join(aest_fails))

    # 7. gradient-filled text contrast (when fill is not a 7-char #rrggbb)
    grad_fails: list[str] = []
    for n in active_type:
        fill = n.get("fill")
        b = _box_of(n)
        if not b or (isinstance(fill, str) and fill.startswith("#") and len(fill) == 7):
            continue
        x0, y0, x1, y1 = pixels.pixel_box(b, scale, img.size)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        import numpy as np
        crop_lum = pixels.lum_array(np.array(img.convert("RGB").crop((x0, y0, x1, y1)), dtype=float))
        lo, hi = float(np.percentile(crop_lum, 5)), float(np.percentile(crop_lum, 95))
        c_ratio = pixels.contrast_ratio(hi, lo)
        if c_ratio < 3.0:
            grad_fails.append(f"id={n.get('id')} ({c_ratio:.2f}:1 < 3.0:1)")
    checks["gradient_text_contrast"] = {"passed": not grad_fails, "failures": grad_fails}
    if grad_fails:
        d_errors.append(f"low gradient-text contrast: {grad_fails[:4]}")

    # 8. layout_adherence (only when layout_plan exists)
    if layout_plan and isinstance(layout_plan.get("zones"), dict):
        tol_x = 0.05 * canvas.width
        tol_y = 0.05 * canvas.height
        zone_boxes = []
        for zname, z in layout_plan["zones"].items():
            if isinstance(z, dict) and all(k in z for k in ("x", "y", "w", "h")) and zname not in ("whitespace", "hero_focus"):
                zone_boxes.append(Box(
                    x=float(z["x"]) / 100.0 * canvas.width - tol_x,
                    y=float(z["y"]) / 100.0 * canvas.height - tol_y,
                    w=float(z["w"]) / 100.0 * canvas.width + 2 * tol_x,
                    h=float(z["h"]) / 100.0 * canvas.height + 2 * tol_y,
                ))
        if zone_boxes:
            out_of_zone = []
            for n in active_type:
                nb = _box_of(n)
                if nb and not any(zb.contains(nb) or nb.intersection_area(zb) >= 0.75 * max(nb.w * nb.h, 1.0) for zb in zone_boxes):
                    out_of_zone.append(f"id={n.get('id')}")
            checks["layout_adherence"] = {"passed": not out_of_zone, "outside": out_of_zone}
            if out_of_zone:
                d_errors.append(f"text outside planned layout zones: {out_of_zone[:4]}")

    return checks, d_errors


def _evaluate_render(png: Path, svg: Path, brief: Brief, brand: BrandProfile, canvas: CanvasSpec,
                     info: dict[str, Any], *, has_bg_art: bool, design_direction: dict[str, Any] | None = None,
                     layout_plan: dict[str, Any] | None = None, bg_art_map: dict[str, Any] | None = None,
                     is_keyed_logo: bool = False) -> dict[str, Any]:
    """Run real measured checks on the exported PNG + SVG + VectorCraft doc_inspect."""
    img = Image.open(png).convert("RGB")
    scale = img.width / canvas.width
    nodes = _flatten_nodes(info)
    type_nodes = [n for n in nodes if n.get("kind") == "Type" and n.get("visible") is not False and _box_of(n) is not None]
    edge = 1.5 / 100.0 * min(canvas.width, canvas.height)

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Text overflow, minimum readable poster size, & margin checks on real VectorCraft bounds
    active_type = [
        n for n in type_nodes
        if not (str(n.get("fill", "")).lower() == "none" or (n.get("opacity") is not None and float(n["opacity"]) <= 0.35))
    ]
    overflows = [f"{n.get('name') or 'text'} (id={n.get('id')})" for n in type_nodes if n.get("overflow")]
    if overflows:
        errors.append(f"text overflow in: {overflows}")
    if canvas.height >= 1600:
        tiny_text = []
        for n in active_type:
            b = _box_of(n)
            sz = float(n.get("size") or (b.h * 0.7 if b else 0))
            if sz < 18.0:
                tiny_text.append(f"id={n.get('id')} {str(n.get('text') or '')[:24]!r} ({sz:.0f}pt < 18pt min)")
        if tiny_text:
            errors.append(f"text too small to read comfortably on poster (use >=20pt labels, 28-34pt body): {tiny_text[:4]}")
    margin_bad = []
    for n in active_type:
        b = _box_of(n)
        if b.x < edge - 0.5 or b.y < edge - 0.5 or b.right > canvas.width - edge + 0.5 or b.bottom > canvas.height - edge + 0.5:
            margin_bad.append(f"id={n.get('id')} ({b.x:.0f},{b.y:.0f}..{b.right:.0f},{b.bottom:.0f})")
    if margin_bad:
        errors.append(f"text within {edge:.0f}pt of canvas edge: {margin_bad[:4]}")

    if len(active_type) >= 4:
        min_ty = min(_box_of(n).y for n in active_type)
        max_ty = max(_box_of(n).bottom for n in active_type)
        sbox_raw = (bg_art_map or {}).get("subject_box")
        upper_subject = bool(sbox_raw and (sbox_raw[1] + sbox_raw[3] / 2.0) < 0.50 * canvas.height)
        if not upper_subject and ((max_ty - min_ty) < 0.48 * canvas.height or min_ty > 0.38 * canvas.height):
            errors.append(
                f"typography is crammed into one zone (y={min_ty:.0f}..{max_ty:.0f} on {canvas.height:.0f}pt canvas): "
                f"place headline/eyebrow in the upper zone (y <= 450) and spread highlights/details across middle and lower zones"
            )
    # 2. Text-vs-text rendered ink overlap & minimum gap (0.25 * smaller font size)
    def _ink_box(n: dict[str, Any]) -> Box:
        b = _box_of(n)
        txt = str(n.get("text") or "").strip()
        sz = float(n.get("size") or (b.h * 0.72))
        if not txt or "\n" in txt:
            return b
        try:
            f_path = pt._measurer._font_path(str(n.get("font") or "Barlow"), str(n.get("style") or "Regular"))
            if f_path:
                from PIL import ImageFont
                font = ImageFont.truetype(str(f_path), max(8, int(round(sz))))
                gb = font.getbbox(txt)
                gw, gh = float(gb[2] - gb[0]), float(gb[3] - gb[1])
                if gw > 1.0 and gh > 1.0:
                    # Anchor ink box horizontally to b (respecting justify) and vertically inside b
                    ix = b.x if b.w <= gw + 6.0 else b.x + max(0.0, (b.w - gw) * 0.5 if str(n.get("justify", "")).lower() == "center" else 0.0)
                    iy = b.y + max(0.0, (b.h - gh) * 0.35)
                    return Box(x=ix, y=iy, w=min(b.w, gw), h=min(b.h, gh))
        except Exception:
            pass
        return b

    overlaps = []
    for i, a in enumerate(active_type):
        if "intentional_overlap" in str(a.get("name") or "").lower():
            continue
        ba = _ink_box(a)
        sza = float(a.get("size") or (ba.h * 0.72))
        for c in active_type[i + 1:]:
            if "intentional_overlap" in str(c.get("name") or "").lower():
                continue
            bc = _ink_box(c)
            szc = float(c.get("size") or (bc.h * 0.72))
            area = ba.intersection_area(bc)
            if area > 0.0:
                overlaps.append(f"id={a.get('id')} & id={c.get('id')} (ink {area:.0f}pt²)")
            else:
                horiz_overlap = min(ba.right, bc.right) - max(ba.x, bc.x)
                if horiz_overlap > 4.0:
                    vgap = max(bc.y - ba.bottom, ba.y - bc.bottom)
                    min_req = 0.25 * min(sza, szc)
                    if 0.0 <= vgap < min_req:
                        overlaps.append(f"id={a.get('id')} & id={c.get('id')} (gap {vgap:.1f}pt < {min_req:.1f}pt)")
    if overlaps:
        errors.append(f"text overlap (delete duplicates with edit.clear or move with object.move): {overlaps[:4]}")

    # 3. Contrast under text
    low_contrast = []
    for n in active_type:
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
    for w in ("date", "time", "venue", "highlights", "register", "scan", "to", "contact", "details", "speakers", "speaker", "chief", "guest"):
        allowed_words.add(w)
    not_from_brief = [t for t in found_svg if any(wd not in allowed_words for wd in norm(t).split())]
    if not_from_brief:
        errors.append(f"invented/non-verbatim text in SVG: {not_from_brief[:4]}")

    ocr_lines = ocr.read_lines(img, scale=scale)
    ocr_corpus = " ".join(ln.text for ln in ocr_lines)
    joined_svg = norm(" ".join(found_svg))
    missing_svg = [
        t for field_name, t in brief.required_fields()
        if norm(t)
        and norm(t) not in joined_svg
        and not (field_name == "event_title" and ocr.verifiable(t) and ocr.match_score(t, ocr_corpus) >= 85)
    ]
    if missing_svg:
        errors.append(f"brief fields missing from SVG text: {missing_svg[:4]}")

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
            if lb.y > 0.25 * canvas.height:
                errors.append(f"institution logo sits too low (y={lb.y:.0f} > {0.25 * canvas.height:.0f}): anchor logo in the top header zone so top canvas is never left empty")
            logo_clear = Box(x=lb.x - clear_pt, y=lb.y - clear_pt, w=lb.w + 2 * clear_pt, h=lb.h + 2 * clear_pt)
            for n in active_type:
                nb = _box_of(n)
                if nb and nb.intersection_area(logo_clear) > 1.0:
                    errors.append(f"logo clear-space violation ({clear_pt:.0f}pt): text id={n.get('id')} overlaps logo zone (move text below y={lb.bottom + clear_pt:.0f})")
                    break
            # Check solid-field logo box seam (or contrast for keyed white-on-transparent logo)
            if is_keyed_logo:
                m_logo = pixels.text_contrast(img, lb, scale, (255, 255, 255))
                if m_logo["ratio"] is not None and m_logo["ratio"] < 3.0:
                    errors.append(f"keyed white logo contrast too low ({m_logo['ratio']:.2f}:1 < 3.0:1 against background)")
            else:
                first_logo_meta = next((v for v in brand.logos.values() if v.solid_field), None)
                plate_hex = _logo_plate_hex(ROOT / first_logo_meta.path) if first_logo_meta else None
                if plate_hex and lb.y > 4:
                    pr, pg, pb = pixels.hex_rgb(plate_hex)
                    plate_lum = pixels.rel_luminance((pr, pg, pb))
                    if plate_lum < 0.20:
                        ring_samples: list[tuple[int, int, int]] = []
                        lx0, ly0 = max(0, round(lb.x * scale) - 4), max(0, round(lb.y * scale) - 4)
                        lx1, ly1 = min(img.width - 1, round(lb.right * scale) + 4), min(img.height - 1, round(lb.bottom * scale) + 4)
                        for px_x in range(lx0, lx1, max(1, (lx1 - lx0) // 12)):
                            ring_samples.append(img.getpixel((px_x, ly1)))
                        for px_y in range(ly0, ly1, max(1, (ly1 - ly0) // 8)):
                            ring_samples.append(img.getpixel((lx1, px_y)))
                        if ring_samples:
                            mr = sorted(c[0] for c in ring_samples)[len(ring_samples) // 2]
                            mg = sorted(c[1] for c in ring_samples)[len(ring_samples) // 2]
                            mb = sorted(c[2] for c in ring_samples)[len(ring_samples) // 2]
                            out_lum = pixels.rel_luminance((mr, mg, mb))
                            delta = max(abs(mr - pr), abs(mg - pg), abs(mb - pb))
                            if out_lum < 0.20 and delta > 14:
                                errors.append(
                                    f"logo box seam visible ({plate_hex} logo over darker/tinted pixels rgb({mr},{mg},{mb})): "
                                    f"draw a full-width top header band filled with linear gradient from solid {plate_hex} "
                                    f"(offset 0.0..0.65, opacity 1.0) fading to opacity 0.0 (offset 1.0) behind the logo, "
                                    f"or place the logo on a crisp #ffffff header/card"
                                )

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
        for tn in active_type:
            tb = _box_of(tn)
            if tb and qb.intersection_area(tb) > 0.03 * min(qb.w * qb.h, tb.w * tb.h):
                errors.append(f"text overlaps foreground graphic/QR: text id={tn.get('id')} & graphic id={q.get('id')}")
                break

    # 7. Emptiness (strict on plain grounds, softened on generated art to allow intentional studio whitespace)
    emp = measure_emptiness(img, scale)
    if not has_bg_art and (emp.empty_fraction > 0.28 or emp.largest_fraction > 0.18 or emp.longest_band_fraction > 0.05):
        errors.append(f"plain-ground dead space too high: {emp.empty_fraction:.0%} empty, largest {emp.largest_fraction:.0%}, band {emp.longest_band_fraction:.0%}")
    elif has_bg_art:
        if emp.empty_fraction > 0.45 or emp.largest_fraction > 0.32 or emp.longest_band_fraction > 0.12:
            errors.append(f"poster has too much empty dead space ({emp.empty_fraction:.0%} empty, largest {emp.largest_fraction:.0%}, band {emp.longest_band_fraction:.0%}): enlarge display type, cutouts, or metadata blocks")
        elif emp.empty_fraction > 0.32 or emp.largest_fraction > 0.20:
            warnings.append(f"moderate whitespace ({emp.empty_fraction:.0%} empty, largest {emp.largest_fraction:.0%})")

    design_checks, design_errors = _evaluate_design_checks(
        img, scale, brief, canvas, nodes, active_type, logo_nodes,
        has_bg_art=has_bg_art, design_direction=design_direction, layout_plan=layout_plan, bg_art_map=bg_art_map,
    )

    return {
        "passed": not errors,
        "errors": errors,
        "design_errors": design_errors,
        "design_score": len(design_errors),
        "design_checks": design_checks,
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
    """Select TokenHarbor deepseek-v4.1-flash:free or NVIDIA NIM (when --provider nvidia)."""
    if provider == "nvidia" or (model and ("nvidia/" in model.lower() or "nemotron" in model.lower())):
        return TokenHarborLLM(
            model=model or "nvidia/nemotron-3.5-super-vl-120b-a12b",
            api_url="https://integrate.api.nvidia.com/v1/chat/completions",
            api_key_env="NVIDIA_API_KEY",
            provider_name="nvidia",
            default_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
            model_env="NVIDIA_MODEL",
        )
    return TokenHarborLLM(model=model or "deepseek-v4.1-flash:free")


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
    seed: int | None = None,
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
    creative_seed: int | None = None
    design_direction: dict[str, Any] = {}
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

    try:
        # ---- Phase 1: Art & asset prep decisions via multimodal LLM --------------------------------------------
        t_p1 = time.monotonic()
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
        phase_times["phase1_asset_plan_s"] = round(time.monotonic() - t_p1, 3)

        # ---- Phase 2: ComfyUI generation & local photo prep ---------------------------------------------------
        t_p2 = time.monotonic()
        ready_assets: dict[str, dict[str, Any]] = {}
        supplied_bgs = [item for item in inventory.values() if item.kind == AssetKind.background]
        supplied_bg_ids = {item.id for item in supplied_bgs}
        for aid, item in inventory.items():
            if aid in supplied_bg_ids:
                continue  # exposed through background_art with art_map calm rectangles
            ready_assets[aid] = {"path": str((ROOT / item.path).resolve()), "kind": item.kind.value,
                                 "label": item.label, "width": item.width, "height": item.height}

        for prep in asset_plan.photo_prep:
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
                notes.append(f"{item.id}: {fr.note}")
            if prep.cutout and item.kind in (AssetKind.headshot, AssetKind.photo):
                try:
                    rgba = cutout(cur_path, pad_pct=0.02)
                except ValueError as e:
                    notes.append(f"{item.id}: local matte cutout skipped ({e})")
                    continue
                dest = run_dir / "assets" / f"{item.id}__cutout.png"
                dest.parent.mkdir(parents=True, exist_ok=True)
                rgba.save(dest)
                cur_path = dest.resolve()
                ready_assets[item.id].update(path=str(cur_path), width=rgba.width, height=rgba.height, cutout=True)
                notes.append(f"{item.id}: local matte cutout created")

        gen = AssetGenerator(comfy, run_dir / "assets") if comfy is not None else None
        bg_path: Path | None = None
        bg_art_map: dict[str, Any] | None = None
        if gen is not None and asset_plan.background_art is not None:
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

        if bg_path is None and supplied_bgs:
            bg_item = supplied_bgs[0]
            bg_path = (ROOT / bg_item.path).resolve()
            bg_art_map = json.loads(pt.art_map(str(bg_path), canvas.width, canvas.height))
            notes.append(f"using pre-made backdrop {bg_item.id} -> {bg_item.path}")

        if gen is not None and asset_plan.hero_cutout is not None:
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
        phase_times["phase2_assets_s"] = round(time.monotonic() - t_p2, 3)

        # ---- Phase 2.5: High-temperature creative concept pitch (temperature=0.85) --------------------------
        t_p25 = time.monotonic()
        creative_seed, creative_options = _sample_creative_directions(seed)
        brand_info = json.loads(pt.brand_info(brand.key))
        for k, meta in brand_info.get("logos", {}).items():
            if meta.get("solid_field") and meta.get("path"):
                plate = _logo_plate_hex(Path(meta["path"]))
                if plate:
                    meta["plate_hex"] = plate
        canvas_info = json.loads(pt.canvas_info(fmt, brand.key))

        design_direction = {
            "chosen_archetype": creative_options[0]["archetype"]["id"],
            "chosen_motif": creative_options[0]["hero_motif"]["id"],
            "typography_voice": creative_options[0]["typography_voice"]["id"],
            "concept_name": creative_options[0]["color_harmony"]["id"],
            "color_harmony": creative_options[0]["color_harmony"],
            "archetype_guide": creative_options[0]["archetype"]["summary"],
            "motif_guide": creative_options[0]["hero_motif"]["summary"],
        }
        fonts_available = _available_fonts_summary()
        try:
            pitch_prompt = json.dumps({
                "canvas": canvas_info,
                "brand": {"name": brand_info["name"], "palette": brand_info["palette"], "forbidden_grounds": brand_info["forbidden_grounds"], "logos": brand_info["logos"]},
                "brief": brief.model_dump(exclude_none=True, exclude_defaults=True),
                "has_backdrop": bg_path is not None,
                "ready_assets": {k: {"kind": v.get("kind"), "width": v.get("width"), "height": v.get("height")} for k, v in ready_assets.items()},
                "fonts_available": fonts_available,
                "has_qr": bool(qr_assets),
                "creative_options": creative_options,
            }, ensure_ascii=False)
            pitched = llm.generate_json(CONCEPT_SYSTEM, pitch_prompt, temperature=0.85)
            if isinstance(pitched, dict) and pitched.get("chosen_archetype"):
                design_direction = pitched
                notes.append(f"creative pitch (seed={creative_seed}): {pitched.get('concept_name', '')} [{pitched.get('chosen_archetype')} + {pitched.get('chosen_motif')}]")
        except Exception as e:
            notes.append(f"creative pitch fallback (seed={creative_seed}, {str(e)[:100]})")
        finally:
            if hasattr(llm, "unload"):
                llm.unload()
        phase_times["phase2_5_pitch_s"] = round(time.monotonic() - t_p25, 3)

        # ---- Phase 3: VLM designs directly inside VectorCraft -------------------------------------------
        t_p3 = time.monotonic()
        snap_dir = run_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        snapshots: list[dict[str, Any]] = []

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
                if tool_name == "find_icon":
                    avail = _available_icons()
                    if not avail:
                        return ToolResult(json.dumps({"error": "no local icons found"}))
                    chosen = choose_icon(str(args.get("label") or ""), None, set(avail))
                    return ToolResult(json.dumps({"icon": chosen, "path": str(avail[chosen])}))
                if tool_name == "check_and_preview":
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
                            notes.append(f"auto-fixed tiny text ids {tiny_ids} to 20pt")
                            await vc.export(png_path, scale=canvas.export_scale)
                            await vc.export(svg_path, outlineText=False)
                            info = await vc.inspect()
                    last_checks = _evaluate_render(
                        png_path, svg_path, brief, brand, canvas, info,
                        has_bg_art=bg_path is not None, design_direction=design_direction, bg_art_map=bg_art_map,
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

            suggested_icons = _suggested_icons(brief)
            brief_payload = {
                "canvas": canvas_info,
                "brand": brand_info,
                "brief": brief.model_dump(exclude_none=True, exclude_defaults=True),
                "design_direction": design_direction,
                "creative_seed": creative_seed,
                "fonts_available": fonts_available,
                "background_art": ({"path": str(bg_path), "calm_rectangles": (bg_art_map or {}).get("calm_rectangles_lowest_cost_for_each_size"),
                                    "subject_center_pt": (bg_art_map or {}).get("subject_center_pt")} if bg_path else None),
                "assets": ready_assets,
                "icons": suggested_icons,
                "qr_svgs": qr_assets,
                "instruction": "Design the poster now in the open VectorCraft document following `design_direction`. Measure once in Turn 1, "
                               "build everything cleanly in Turn 2 (place background_art full-bleed if provided), then call check_and_preview() "
                               "to inspect checks and PNG aesthetics until passed.",
            }
            init_images = [bg_path] if bg_path else None
            loop_kwargs: dict[str, Any] = {"images": init_images, "max_turns": max_turns, "log_path": run_dir / "agent.log"}
            if hasattr(llm, "turn_logs"):
                loop_kwargs["stop_on_pass"] = True
                if time_cap_s is not None:
                    loop_kwargs["deadline_monotonic"] = t_run0 + time_cap_s
                    loop_kwargs["soft_deadline_monotonic"] = t_run0 + 0.70 * time_cap_s
                loop_kwargs["mutating_tools"] = {"vc_batch", "vc_command", "vc_draw_shape", "vc_draw_path", "vc_apply_effect"}
                loop_kwargs["forced_checkpoint_tool"] = "check_and_preview"
            final_text, counts = await llm.tool_loop(
                DESIGNER_SYSTEM,
                json.dumps(brief_payload, ensure_ascii=False),
                TOOLS,
                handle_tool,
                **loop_kwargs,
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
                    notes.append(f"restored best snapshot round {best_round} ({len(best['errors'])} errors, design_score={best['design_score']})")

            # Full export once at the end
            await vc.export(png_path, scale=canvas.export_scale)
            await vc.export(svg_path, outlineText=False)
            await vc.export(pdf_path)
            await vc.export(vcf_path)
            info = await vc.inspect()
            last_checks = _evaluate_render(png_path, svg_path, brief, brand, canvas, info, has_bg_art=bg_path is not None)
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
            "mode": "freehand",
            "model": llm.name,
            "creative_seed": creative_seed,
            "design_direction": design_direction,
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


def make_poster_freehand(*args, **kwargs) -> FreehandResult:
    return asyncio.run(make_poster_freehand_async(*args, **kwargs))
