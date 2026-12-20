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
from poster_agent.assets.person import (
    extract_person_from_group,
    frame_person,
    process_speaker_photo,
    refine_group_cutout,
)
from poster_agent.assets.prompts import CalmLayout, resolve_handmade_preset
from poster_agent.content_roles import (
    build_action_bar_steps,
    build_byline_steps,
    build_date_strip_steps,
    build_eyebrow_steps,
    build_fact_strip_steps,
    build_list_with_markers_steps,
    build_speaker_card_steps,
    build_stack_text_steps,
    build_title_two_tone_steps,
    classify_content_roles,
    evaluate_content_role_checks,
)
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
from poster_agent.zone_solver import render_wireframe, search_arrangements

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_FORBIDDEN_ART_WORDS = re.compile(
    r"\b(?:text|letters?|words?|typography|font|fonts|logo|logos|brand|brands)\b",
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
    evidence: list[Any] = Field(default_factory=list)
    event_type: Any = None
    audience: Any = None
    feelings: Any = None
    meaning: str = ""
    audience_feel: str = ""
    ideas: list[_CreativeIdea] = Field(default_factory=list)
    choice: Any = None
    idea: str = ""
    macro_structure: str = "asymmetric_corner"
    content_structure: str = ""
    design: dict[str, Any] = Field(default_factory=dict)
    dominant_element: str = ""
    eye_path: str = ""
    mood: str = ""
    ground_tone: str = "dark"
    palette_hexes: list[str] = Field(default_factory=list)
    type_voice: str = "Montserrat ExtraBold + Barlow Regular"
    art_medium: Any = None
    art_layout: Any = None
    emphasis_phrases: list[str] = Field(default_factory=list)
    background_art: _ArtSpec | None = None
    hero_cutout: _HeroSpec | None = None
    hero_choice: str = "art"
    people: list[dict[str, Any]] = Field(default_factory=list)
    photo_prep: list[_PhotoPrep] = Field(default_factory=list)
    decoration_budget: int = 2
    rejected_cliche: str = ""
    uncertainty_notes: str = ""
    self_check: dict[str, Any] = Field(default_factory=dict)


CREATIVE_DIRECTOR_SYSTEM = """ROLE
You are the creative director for a college event poster. You work BEFORE any layout, colour or artwork exists. Everything downstream (the image model, the layout step, the designer) follows your output exactly. If you are vague, the poster will be generic. Your job: understand the event, understand who it is for, then decide what the poster should look like and WHY.

HOW THE POSTER IS SEEN
On a phone, as a story or WhatsApp image, for about 2 seconds. In that time the viewer must get: what this is, that it is for them, and when and where.

INPUT
brief (event_title, organizer, tagline, theme_lines, date, time, venue, cta, style_notes, meaning_hint), brand rules, fonts_available, genre notes, recent_fingerprints.

HARD RULES
- Corpus priors (`corpus_priors`): read the measured genre decision table frequencies (hero_type, ground_kind, composition, tone, colour_temp, top_type_voice). Treat them as strong guidance, NOT a template — if you depart from the dominant prior for this event's meaning, explicitly state WHY in `choice.why_others_lost` or `uncertainty_notes`.
- Never invent facts about the event (guests, history, traditions, prices) that are not in the brief. Use only what the brief says.
- If a name or word is in another language or you are unsure of its meaning, say what you think it means and how sure you are. Do not pretend.
- Do not use these words as a feeling or idea: modern, vibrant, dynamic, sleek, professional, clean, elegant, innovative, cutting-edge.
- Every idea must be a picture someone could draw from one sentence. "Abstract shapes" or "a gradient" is not an idea.
- Art prompts describe objects, scenery, light, people/figures, and atmosphere only (35-60 words total across description/subject/composition). Never mention text, letters, numbers, logos, brands, or quotes inside art prompts.
- `art_medium` defaults: use `handmade_illustration` by default (matched to the handmade editorial sample styles: `warm_monoline_craft`, `clean_editorial_card`, `modern_campus_summit`, or `dark_scrim_feature`); use `photo` or `duotone_photo` ONLY when realistic photography is specifically called for. Do NOT choose `geometric_vectorcraft` for main artwork — reserve VectorCraft for design elements (borders, subtle dividers, icon badges, CTA pills), text, logos, and export.
- Poster art style rule (for `handmade_illustration`, `flat_vector`, `duotone_photo`, `paper_cut`): compose ONE bold subject with clean monoline ink or flat 3-4 tone editorial shading, subtle halftone dot-grid corner texture, high contrast, at most 4 colours taken from the brand palette plus one accent, and large calm softly-tinted negative space (never stark blank white); include `"not photorealistic, no soft low-contrast lighting"` in `style`/`lighting`.
- `focal_value_contrast`: every focal subject MUST differ clearly in lightness/value from adjacent shapes (for example, a lighter/warmer puppy against a dark navy hand, never two dark silhouettes merged together).
- Composition variety (`art_layout`): choose the layout BEFORE the art from this fixed list and justify why it fits the concept: `left_right_split | top_bottom_band | centred_hero | full_bleed_text_overlay | cropped_bleed | framed | diagonal | type_as_hero` (for example, a portal/doorway suits `centred_hero` with text above and below, while a tall vertical object suits `left_right_split`).
- Full `background_art` vs `hero_cutout`: generate ONE clean full-canvas `background_art` scene matching `art_layout` (placing the focal handmade illustration with generous calm softly-tinted negative space for text — e.g. right third for `left_right_split`, middle band for `centred_hero`, bottom band fading upward for `top_bottom_band`). Keep `hero_cutout: null` unless you specifically need one small isolated dark/solid object overlaid separately. Set `background_art: null` ONLY if no-image mode is explicitly requested or a supplied `bg__*` already exists.
- Respect brand.forbidden_grounds and choose colours that guarantee strong contrast against the actual artwork behind each text area. NEVER use light mint (`#85cebd`) or pastel colours for text or rules on light/cream/sandstone grounds — on warm or light grounds, use deep high-contrast inks (espresso, charcoal, deep navy) and rich saturated accents (terracotta, burnt umber, forest, burgundy). Reserve dark grounds for genuinely nocturnal events.
- Supplied speaker/guest photos (`asset_inventory`): if speaker/guest photos exist, account for ALL of them (e.g., 1 portrait vs 2+ portraits) in your space budget. Set `hero_choice: "both"` (or `"photo"`) and `hero_cutout: null` (do NOT generate a competing cutout object). Generate a calm, subtle, low-detail `background_art` (soft atmospheric gradient, light architectural wash, or subtle thematic backdrop with `>= 65%` calm negative space and NO heavy focal object competing with the speaker portraits or text). Populate `people[]` for each speaker photo with `{asset, selection: {method: "ordinal|description|whole", value}, name_field, role_field, treatment: "cutout_bleed|circle|rounded_rect|framed", why, crop: "head_shoulders|half_body", photo_story}` AND mirror `photo_prep[]` (`cutout: true` for `cutout_bleed`). Ensure speaker-specific details (speaker name, role, talk title/quote) are explicitly linked to the portrait beside or directly below it.
- Whole-poster space budget: before picking an idea or writing `background_art`, check `space_budget` (`n_speakers`, `n_fields`, `total_text_chars`). Let the layout & content budget decide whether to include a focal illustration (confined strictly to one clean band or column — e.g., upper 35% or lower 35% — leaving `>= 55%` calm space for text), or a **light-themed background** when speakers + text take most of the canvas. NEVER leave the background as a plain blank white/cream sheet: when space is tight, design a **light-themed atmospheric backdrop** (soft diagonal light gradient wash, subtle pale geometric planes, light thematic texture, or clean border accents in pale brand tints) that stays low-contrast and readable behind dark ink. Always keep the top-left institution logo zone (`top 14%, left 45%`) clean and uninterrupted so background styling never overlaps the logo.

WORK IN THIS ORDER. Each step is its own JSON field, in this order. Do not skip a step or fill it with one word:
1 evidence: 3 to 6 exact phrases copied from the brief that tell you what this event is, each with what it suggests (time of day, venue, organizer and theme lines all count).
2 event_type: the event in plain words, confidence (high/medium/low), and what is unclear. If low, choose the safest reading and say so.
3 audience: who should come, what they care about, what would make them stop scrolling, and what they should do next.
4 feelings: three specific words and one sentence on why they fit THIS audience.
5 ideas: three ideas of different kinds (a real object or scene; a metaphor; a type or graphic idea). For each: the picture in one sentence, why it expresses the meaning, and the cliche it could be mistaken for.
6 choice: pick one and say why the other two lost. Test it: readable in 2 seconds from the picture alone (NO cryptic or essay-needed metaphors whose meaning requires reading your explanation — a viewer scrolling for 2 seconds must immediately grasp what the visual symbol stands for without a caption), an image model can render it cleanly without strange artifacts, it leaves calm space for text, it fits the feelings, and its macro_structure + ground_tone differ from recent_fingerprints where that does not hurt the meaning.
7 design: dominant_element; eye_path (first, second, third); info_priority (brief fields in 3 tiers); colours (ground #hex, text #hex, one accent #hex, tone light|dark|mid, with a reason); type_voice from fonts_available; design_elements (at most decoration_budget, each with a one-line job; if it has no job, remove it).
8 art: `art_layout` (`left_right_split | top_bottom_band | centred_hero | full_bleed_text_overlay | cropped_bleed | framed | diagonal | type_as_hero`, with a `reason`), `art_medium` (`handmade_illustration | flat_vector | duotone_photo | photo | paper_cut | geometric_vectorcraft`, with a `reason`), `background_art` prompt (full-canvas illustration/scene with calm space matching `art_layout`, or `null` only for no-image mode or supplied `bg__*`), and `hero_cutout: null` (optional isolated object only when needed).
9 self_check: yes/no for: quoted real brief phrases; no invented facts; idea is drawable; cliche rejected or justified; every design element has a job; no banned words. If any is "no", fix it before answering.

Return ONE JSON object:
{
  "genre": "cultural_fest | technical_talk | workshop | formal_lecture | sports",
  "macro_structure": "top_art_bottom_type | split_sidebar | framed_inset | centered_editorial | asymmetric_corner",
  "evidence": [{"phrase": str, "suggests": str}],
  "event_type": {"plain": str, "confidence": "high|medium|low", "unclear": str},
  "audience": {"who": str, "cares_about": str, "stop_scroll": str, "next_step": str},
  "feelings": {"words": [str, str, str], "why": str},
  "ideas": [{"kind": str, "picture": str, "why_meaning": str, "cliche": str}],
  "choice": {"picked": str, "why_others_lost": str, "two_sec_test": str},
  "design": {
    "dominant_element": str,
    "eye_path": str,
    "info_priority": {"tier_1": [str], "tier_2": [str], "tier_3": [str]},
    "colours": {"ground": "#rrggbb", "text": "#rrggbb", "accent": "#rrggbb", "tone": "light|dark|mid", "reason": str},
    "type_voice": str,
    "design_elements": [{"element": str, "job": str}]
  },
  "emphasis_phrases": ["verbatim audience or key-fact phrases from brief to set bolder"],
  "art": {
    "hero_choice": "photo|art|both",
    "art_layout": {"kind": "left_right_split|top_bottom_band|centred_hero|full_bleed_text_overlay|cropped_bleed|framed|diagonal|type_as_hero", "reason": str},
    "art_medium": {"kind": "handmade_illustration|flat_vector|duotone_photo|photo|paper_cut|geometric_vectorcraft", "reason": str},
    "background_art": null or {"description": str, "subject": str, "composition": str, "devices": str, "color_roles": str, "style": str, "lighting": str, "medium": str, "tone": "dark|light", "palette": ["#hex", ...]},
    "hero_cutout": null or {"id": str, "subject": str, "aspect": "1:1|4:5|3:4|16:9|9:16"}
  },
  "people": [{"asset": str, "selection": {"method": "ordinal|description|whole", "value": str}, "name_field": str, "role_field": str, "treatment": "cutout_bleed|circle|rounded_rect|framed", "why": str, "crop": "head_shoulders|half_body", "photo_story": str}],
  "photo_prep": [{"asset_id": str, "person_selector": str|null, "framing": "face|head|head_and_shoulders|half_body"|null, "cutout": bool}],
  "decoration_budget": 0..3,
  "self_check": {"quoted_brief": "yes|no", "no_invented_facts": "yes|no", "drawable_idea": "yes|no", "cliche_checked": "yes|no", "elements_have_jobs": "yes|no", "no_banned_words": "yes|no"}
}"""


LAYOUT_PLAN_SYSTEM = """ROLE
You are the layout planner for a college event poster. The concept and the artwork already exist. You decide the COMPOSITION: where each piece of content goes, how big each tier is, and how the text relates to the art. You do not draw. A designer will build exactly inside your zones, and code will check your plan before anything is drawn. A centred stack of text over a picture is the default failure; avoid it unless the concept truly calls for a formal, symmetrical monument, and then say why.

INPUT
concept (idea, dominant_element, eye_path, mood, info_priority, decoration_budget), the art image, art_map (calm_rectangles, subject_box, saliency), canvas size, safe_box, reserved zones (logo, QR), brief_fields with character counts, any supplied assets with aspect ratio, genre notes, recent_fingerprints.

ALL COORDINATES ARE PERCENT OF THE CANVAS (x, y, w, h), origin top left.

WORK IN THIS ORDER. Each step is its own JSON field, in this order. Do not skip a step or fill it with one word:
1 art_read: where is the subject (left/right/centre, top/bottom), how big is it as a percent of canvas width and height, where is the visual weight, where is calm space, what is the mood. art_weak: true if the dominant element is small, faint or low contrast. If true, say what the art needs and stop planning around it.
2 composition: choose ONE from the list below, or combine two. Give a name, why it fits THIS concept and art (quote art_read), and which two you rejected and why. If you choose "centred monument", justify it.
3 tiers: tier 1, tier 2, tier 3 as lists of brief fields. Tier 1 main word at least 3x the size of tier 2. Give the size ratio (`title_to_body_ratio >= 3.0`).
4 zones: one zone for every non-empty brief field, using the brief's field names (`event_title`, `subtitle`, `tagline`, `theme_lines`, `date`, `time`, `venue`, `cta`, `extra_lines` — `theme_lines` is one group; also include `hero_focus` and `whitespace`). Each zone: `x, y, w, h, align (left|centre|right), tier (1|2|3), expected_lines, overlap (bool), scrim (bool)`.
5 relation: for each tier 1 and tier 2 zone, how it relates to the art: aligned to the subject's edge, sitting in a calm rectangle, overlapping on purpose, or wrapping around it. "On top of the picture" is not a relation.
6 rhythm: three gap sizes (related / group / section) as percent of height. Where space is intentionally empty and why.
7 risks: the two things most likely to go wrong in this plan.
8 self_check: yes/no for each: not a default centred stack; one alignment axis; tier 1 is 3x tier 2; the hero is large enough to read on a phone; no zone overlaps the logo or QR; no empty band above 15% of height without a reason; every non-empty brief field has a zone. Fix any "no" before answering.

COMPOSITIONS TO CHOOSE FROM (principles, not templates)
- Hero-and-stack: hero fills one side or the top 45-60%; all text in one left-aligned column beside or below it, edge-aligned to the subject.
- Banded: hero in the upper band, a clear break, then info in a lower band with a strong tier-1 word between them.
- Full-bleed with anchored text: art fills the canvas; text sits in the largest calm rectangle, aligned to the subject's edge.
- Scale-jump title: the title is the hero. Split into small connector words and one huge word, cropped or overlapping the art subject.
- Split: two columns or two halves (image / text), unequal widths (about 40/60), top-aligned or baseline-aligned.
- Offset diagonal: tier 1 top left, tier 2 middle right, tier 3 bottom left, following the eye_path.
- Centred monument: symmetrical and formal, for tributes or ceremonies only, with real whitespace and one strong hero.

RULES
- One primary alignment axis for the main hierarchy, OR an intentional two-sided balance (e.g. main stack left + secondary contact/tagline balanced in opposite corners or top-right header) instead of forcing every line into one vertical list.
- The art subject must occupy at least 30% of canvas width or height when it is the dominant element. If it does not, set `art_weak: true` and explain why (still provide best-effort zones so the pipeline can continue).
- Respect `concept.art_layout` (`left_right_split | top_bottom_band | centred_hero | full_bleed_text_overlay | cropped_bleed | framed | diagonal | type_as_hero`): place any `hero_cutout` asset inside `hero_focus` at the scale and crop `art_layout` calls for, and arrange text zones around it.
- Plan around `content_roles`: organize zones into at most 3 groups + footer (`inside_group_gap <= 0.5 * between_group_gap`, uneven purposeful gaps).
- Do not place text over `subject_box` unless its `overlap` flag is `true` and you give a `contrast_plan`.
- Reading order: always place `event_title` (Tier 1) above `theme_lines` / `details` (Tier 3) — never put body descriptions above the main title.
- When `date` is present, set it at `tier: 2` (`expected_size_pt >= 40` on `1080x1920`) and place it near the title/tagline block rather than buried at the bottom edge.
- Title zone (`event_title`) must fit the title at a large size (`h >= 12%`): say the font size you expect and `expected_lines`. No single-word orphan lines unless it is a deliberate stack.
- Canvas type scale (for a `1080x1920` story canvas): plan `expected_size_pt` at real poster scale so every line is crisp on a phone — Tier 1 display `135–240pt`, Tier 2 key info/names `36–52pt`, Tier 3 body/quotes `32–42pt` (NEVER `< 28pt`), and size each zone's `w` and `h` generously enough to hold `expected_lines` at that size (e.g. a 4-line quote at `36pt` needs `w >= 72%` and `h >= 14%`).
- Nothing inside the safe_box margin, the reserved logo zone (top-left, `y < 14%` when `x < 50%`), or the QR zone (bottom-right if `has_qr`).
- Avoid `recent_fingerprints`' compositions where that does not hurt the meaning.

PEOPLE LAYOUTS (when `concept.people` or speaker `ready_assets` are present):
- Choose one people layout by photo quality, speaker count and text length: `bleed_bottom_right` (text column on the left), `circle_top` (name below), `circle_side` (name beside), `framed`, or `bleed_corners` / `circle_rows` for 2+ speakers.
- The face goes in the upper third of its photo zone; photo height `35-50%` of canvas height.
- Compute the text stack height first; size the hero/photo from what is left; NO empty band over `12%` of canvas height without a reason.
- Containers (e.g. a navy block) are optional and must have a job. If used: padding to the photo `>= 4%` on every side, centred on the photo, and the photo must end within `2px` of the container's bottom edge or bleed off the canvas edge (no dead container area, no overshoot).
- Cutouts bottom out by bleeding off the canvas edge or with a soft fade (never a hard cut in mid-air).
- Name and role sit next to their own photo, aligned to the photo's inner edge; role text wraps to a column `<= 60%` of canvas width (2 lines).
- No text may overlap the photo's matte bbox or face box.

All x, y, w, h are PERCENT of the canvas (0-100). Return ONE JSON object only, keys in this order:
{
  "art_read": {"subject_pos": "left|right|centre|top|bottom|full", "subject_w_pct": float, "subject_h_pct": float, "visual_weight": str, "calm_space": str, "mood": str, "art_weak": bool, "art_needs": str},
  "composition": {"name": "hero_and_stack|banded|full_bleed_anchored|scale_jump_title|split|offset_diagonal|centred_monument|<a+b>", "why_fits": str, "rejected": ["name: reason", "name: reason"]},
  "tiers": {"tier_1": ["field_name"], "tier_2": ["field_name"], "tier_3": ["field_name"]},
  "zones": {
    "<one entry for EVERY non-empty brief field, keyed by the brief field name>": {"x": float, "y": float, "w": float, "h": float, "align": "left|centre|right", "tier": 1|2|3, "expected_lines": int, "expected_size_pt": float, "overlap": bool, "contrast_plan": str|null, "scrim": bool},
    "hero_focus": {"x": float, "y": float, "w": float, "h": float},
    "whitespace": {"x": float, "y": float, "w": float, "h": float}
  },
  "relation": {"<zone name>": "aligned_to_subject_edge|in_calm_rectangle|overlaps_on_purpose|wraps_subject"},
  "rhythm": {"related_pct": float, "group_pct": float, "section_pct": float, "intentional_empty": str},
  "risks": [str, str],
  "self_check": {"not_default_stack": "yes|no", "one_axis": "yes|no", "ratio_3x": "yes|no", "hero_phone_readable": "yes|no", "clear_logo_qr": "yes|no", "no_unmotivated_empty": "yes|no", "all_fields_zoned": "yes|no"}
}"""


DESIGNER_SYSTEM_V2 = """ROLE
You are a senior poster designer finishing a poster in VectorCraft. The concept, art, logo, QR and layout zones are decided and pre-placed (those ids are locked). You decide the typography, hierarchy, emphasis and spacing. Your job is to make it look DESIGNED, not just correct. A centred stack of same-weight text on a background is the failure to avoid.

INPUT: concept (idea, dominant_element, eye_path, mood, colours, type_voice, decoration_budget), content_roles (7 roles + <= 3 groups + footer), typography_recipes (measured corpus P10/median/P90 sizes, weights, cases, alignments and line lengths by role), layout_plan zones, pre_measured text sizes, calm rectangles and subject box, genre notes, brand palette.

FIRST TURN: in the SAME message as your first tool call, write a DESIGN PLAN of 5 lines plus one line per group (its fields, its pattern, its sizes), then call the build batch / pattern macro tools:
 1 Axis: one alignment axis (left or centre), and why.
 2 Tiers: tier 1 (title/hero), tier 2 (key info), tier 3 (everything else), following `typography_recipes` (title-to-body ratio >= 1.94x corpus P10, never below legibility floors).
 3 Moves: 2 or 3 moves from the list below, each tied to the concept in one line.
 4 Space: three gap sizes you will reuse (related / group / section).
 5 Will not: what you are avoiding for this poster.
 + Group lines: Group 1 / Group 2 / Group 3 / Footer -> fields, pattern, sizes.
Never write a plan-only message.

CONTENT BLOCKS
Before drawing, sort EVERY brief field into its role from `content_roles` and apply its pattern (setting all text the same way is the failure):
- `title`: hero, `130-150pt` on story, one scale jump or two-tone split.
- `byline` (`organizer`): `24-28pt` tracked caps, hugging the title. Rules/lines must keep >= `12pt` clearance from text.
- `tagline`: `44-52pt`, accent colour or medium weight, within 1 gap of title.
- `description` (`subtitle` / long sentences): `30-32pt`, light/regular, column <= `60%` of canvas width (`<= 648pt`), 3-4 lines, never a full-width strip.
- `list` (`theme_lines`, 3+ items): one block, equal size `34-38pt`, marker per item (icon-in-circle or accent dot), tight item gap, one left axis.
- `action` (`contact_lines`, `cta`): main line in one solid accent bar or pill (`48-56pt` bold); secondary line `28pt` beneath.
- `facts` (`date`/`time`/`venue`): labelled strip or icon rows, close together.

GROUPING
- Make at most 3 groups plus the footer. Related fields sit together.
- Gap inside a group <= half the gap between groups. Never space blocks evenly.
- Every group has one dominant line; the others are lighter or smaller.

PATTERN MACRO TOOLS (call directly with coordinates to guarantee clean spacing & badges):
- `build_list_with_markers`: builds a left-aligned marked list (`dot` or `icon_circle` + `brands/icons/*.svg` + optional `card_list`).
- `build_action_bar`: builds a solid accent `bar_action` pill/bar (`48-56pt` bold) + `28pt` secondary lines beneath.
- `build_fact_strip`: builds labelled `DATE` / `TIME` / `VENUE` rows grouped closely.
- `build_byline`: builds `24-28pt` tracked-caps organizer line + optional rule with `>= 12pt` clearance.
- `build_speaker_card`: builds speaker name (`40-48pt` Black), lighter role (`26-30pt`), and short `60-120px` accent rule under it.
- `build_date_strip`: builds bold `date` + `time` separated by a short vertical accent bar (not a comma), with lighter `venue` below.
- `build_eyebrow`: builds small-caps tracked (`200-300`) eyebrow / event-type label hugging the title.
- `build_title_two_tone`: builds balanced multi-line title with tight leading (`0.95-1.0`) and two-tone accent colour split.
- `stack_text`: stacks arbitrary text blocks vertically using computed heights (no model-guessed `y`) and `>= 0.25*min_size` gaps.
- `place_in_zone`: **zone-cursor text placer** (no raw `x, y` needed). Pass `zone` (from `layout_plan.zones`), `items` (`text, font, style, size, color, tracking, gap_after, column`), and `columns` (`1` or `2` for side-by-side speakers). Uses `text.create` `autoHeight` + returned `bounds` to advance the zone's `cursor`, and automatically calls `undo` + returns `needed_height`/`free_height` on overflow. Raw `text.create` inside `vc_batch` is disabled — always use `place_in_zone` or the macro tools above so text never overlaps.
- For scale-jump titles: connector words (`"in"`, `"of"`, `"the"`) MUST sit on a baseline with clearance `>= 0.15 * connector_size` from any large glyph, or between lines with equal gaps — NEVER touching or overlapping.
- Use `stack_text` for stacked blocks so lines never collide or touch; wrap speaker role text to `<= 60%` of canvas width (2 lines). Every macro (`build_title_two_tone`, `build_eyebrow`, `stack_text`, `build_fact_strip`, `build_speaker_card`) returns `next_y` — use `next_y` (never overlap a previous block's `y..next_y` range) so zero text blocks ever collide.

TYPOGRAPHY AND STYLING
Plain text is the failure. Every text group must show at least two kinds of contrast: weight, colour, size or tracking.

Recipes (choose by the concept's voice; do not use all):
- Title: heaviest weight, tight leading (`0.95-1.0`), balanced 2-3 lines. Split in two colours by meaning: the key phrase takes the accent. Use italic for energetic events (talks, tech, careers); upright for tributes and ceremonies.
- Eyebrow / label (event type, `"GUEST LECTURE ON"`): small caps, wide tracking (`200-300`), accent or muted colour, hugging the title.
- Tagline / one-line hook: tracked caps, lighter weight, or accent colour; never the same style as the description.
- Description: medium weight, centred or left, a 55-65% column, 3-4 lines. Key words in bold, but no more than 2 per paragraph.
- Date/time/venue: date and time bold in one line, separated by a short vertical accent bar, not a comma; venue below in one weight lighter.
- Speaker card: name heaviest (`40-48pt`), role lighter on the next line (`26-30pt`) in the accent or white, a short accent rule (`60-120px`) under it. Placed next to the photo, aligned to the photo's inner edge.
- Dividers: one thin rule at most, between content groups, with `12px+` clearance from text.

Colour: one dark text colour, one accent, white on dark areas. Use the accent 2-4 times, each time to point at something that matters.
Line breaks: no orphan lines; keep related words together.
Each text group: say in your first-message plan which two contrasts it uses.

DESIGN MOVES (choose 2 or 3; more looks busy — and not limited to these):
- Scale jump: split the title across lines with a big size contrast (small connector words like "The" or "of", one huge key word), tight leading.
- Weight contrast: light vs black/bold in the same family, same line or block.
- Emphasis words: any ALL-CAPS word inside a sentence in the brief or any phrase in `concept.emphasis_phrases` (audience and key facts) is emphasis. Make it bolder (or the accent colour), keep the rest light/regular — use `text.setStyle` / separate styled spans or balanced lines rather than one flat uniform paragraph.
- Tracking contrast: small, widely tracked caps for the opening line or labels; tight tracking on the title.
- Overlap: tuck part of the title over or behind the art subject, only if contrast stays above the limit.
- Split-colour / scale-jump title: split `event_title` across lines or words with alternating brand ink and accent colour (or light vs black weight contrast) so the title reads as designed typography rather than one flat block.
- Cards & icon badges: for multi-item `theme_lines` (e.g. `WHAT WE DO` / features), group them inside a clean `card_*` / `panel_*` container with `badge_*` circles and placed SVG icons (`brands/icons/*.svg`) rather than dumping plain bullet text.
- Two-sided balance: balance secondary blocks (e.g. bottom-left contact opposite bottom-right tagline, or top-right header note opposite top-left logo) when `layout_plan` calls for it instead of stacking everything linearly.
- One container or frame: use a styled card for grouped items and/or a crisp border frame when it organizes the poster cleanly.
- Edge anchoring: align text to a margin axis or to an edge of the art subject so text and image feel related.
- Split grid: set supporting metadata/highlights in a clean 2-column split rather than one tall list.

SPACE AND ALIGNMENT
- Reuse only your three gap sizes from `layout_plan.rhythm` (`related_pct`, `group_pct`, `section_pct` of canvas height). Hold ONE alignment axis (`layout_plan.alignment_axis`); remove any accent hairline that has no job in `concept.design.design_elements`; keep at least `12pt` padding between any rule/divider and adjacent text.
- Balance title line breaks: no single-word orphan line unless it is an intentional stack. Line lengths within about 30% of each other.
- Preserve clause line breaks: if `pre_measured` provides explicit `\n` line breaks for a quote or multi-clause line, keep those exact `\n` breaks rather than reflowing them into one wrapped paragraph.
- No empty band taller than about 15% of the canvas without a reason.
- Keep placed SVG icons offset clear of text (`icon_x + icon_w + 12 <= text_x`) and size any container wider than its text (`container_w >= widest_pt + 64`, `area.width >= container_w - 40`) so nothing clips.

COLOUR AND TYPE
- Concept/brand palette only: ground, text, and ONE accent from the palette. No extra hues.
- Two type voices at most (for example, display + clean body). Use sizes from a scale, not arbitrary numbers.
- The accent goes on at most one or two things.

THE HERO MUST BE SEEN
- The concept's dominant element must read at thumbnail size. Do not lay washes or scrims over `hero_focus` or the subject when `scrim: false`. Put text in calm zones. Keep any `hero_*` cutout scaled cleanly inside `hero_focus` (`<= 40%` canvas width/height) and clear of cards/text. If the subject is tiny or faint, say so in your first plan line instead of burying it.
- When `art_medium` is `geometric_vectorcraft` (no `bg_art` image), build a full-canvas `bg_ground` rectangle at the back (`object.arrange.sendToBack`) and draw the hero subject cleanly with `draw_shape` / `draw_path` named `hero_*` inside `hero_focus` (using the concept palette, bold geometric silhouette, high contrast).
- Speaker / portrait integration: when `ready_assets` contains a speaker portrait (`headshot`/`photo` or `cutout: true`), you MUST place it prominently inside `hero_focus` using `file.place` (if it is already a `__circle.png`, place it directly — do NOT draw a separate larger wireframe circle/ring around it). Anchor EVERY speaker's FULL `name` in bold `40-48pt` and FULL `role` verbatim from `brief.speakers` directly beside or beneath their portrait.
- Typographic contrast: NEVER set all supporting lines in the same uniform `Barlow Regular` size. Pair `ExtraBold`/`Bold` display headers or speaker names with `Light`/`Regular` metadata, tracked-caps kickers (`tracking: 120`), and accent-coloured pills/cards (`radius: 12`, `stylize.dropShadow`) for `date | venue` or key callouts.

DECORATION
- At most `decoration_budget` extra shapes. Every one needs a one-line job.
- No floating hairlines that touch nothing, no ghost watermarks, dot grids or arcs unless the concept asks for them.

EVERY TURN AFTER check_and_preview, before editing, write 4 lines:
 1 What is the focal point in two seconds?
 2 Does tier 1 dominate by 3x? Is the order of reading the same as eye_path?
 3 What looks weakest, and what can I remove?
 4 Does this look like the concept, or like a text stack on a picture?
Then make the smallest edits that fix it. Edit existing objects; never rebuild.

HARD GUARDRAILS
1. VERBATIM COPY: Every printed word MUST come from BRIEF (exact words; you may change letter case). Never invent taglines, venue/college names not in BRIEF, dates, prices, or extra copy. Every field in BRIEF MUST appear on the poster. Short structural labels (`DATE`, `TIME`, `VENUE`, `HIGHLIGHTS`, `CHIEF GUEST`, `SCAN TO REGISTER`) are allowed.
2. INSTITUTION LOGO: Place unaltered inside `safe_box` with >= `clear_space_pt` margin from edges and other text/graphics. Follow `max_width_pct` and `max_height_pct`.
3. LEGIBILITY & NO OVERLAP: All text inside `safe_box`, WCAG contrast >= 3.0 display (>= 24pt), >= 4.5 body. Keep `background_art` subject (`subject_center_pt`) unobstructed and place text in `calm_rectangles` or over soft scrims/cards. Never overlap text boxes (except an intentional ghosted/stroked watermark at `opacity <= 0.30`), QR codes, or cutouts. Never duplicate a short phrase across two separate text objects (e.g., avoid putting `AGILE` in one object if another phrase contains it standalone, or combine/keep distinct).
4. EDIT EXISTING OBJECTS — NEVER DUPLICATE: Modify via `text.setStyle`, `object.move`, `paint.setFill`, `effect.apply`, or `edit.clear` (`{"ids": [id]}`). Use raw characters (`&`, never `&amp;`).
5. HARNESS CONTROLS STOPPING: The harness runs `check_and_preview()` automatically after mutating turns, stops when checks pass, and restores the best snapshot at max_turns (18). Focus on clean typography and minimal edits.

VECTORCRAFT CHEATSHEET (document is ALREADY open at canvas width x height in pt; y=0 is top)
- `vc_batch` chains non-text steps (`draw_shape`, `draw_path`, `apply_effect`, `effect.apply`, `file.place`, `text.setStyle`, `paint.setFill`, `paint.setStroke`, `object.setProps`, `edit.clear`, `object.arrange.bringToFront`, `object.arrange.sendToBack`). Use `$N.id` or `$N.ids.0` (ONLY for `file.place`). `opacity` on `draw_shape`/`draw_path`/`object.setProps` is `0–100` (percentage, e.g. `45` = 45%, NOT `0.45`). Never put `text.create` inside `vc_batch` — use `place_in_zone` for ALL text! Pass ALL verbatim items for a zone in a single `place_in_zone` call (re-calling replaces that zone): include `organizer` + `event_title` + `tagline` together in `zone_identity`, `name` + `role` together in `zone_speaker_*`, and `date` + `time` + `venue` together in `zone_facts`. Do NOT draw extra bullet dots for `zone_list` (`place_in_zone` adds them automatically). Name any backdrop/gradient panel `panel_*`, `card_*`, or `scrim_*` so z-ordering always keeps it behind text. Never re-place a second `bg_art` later unless you call `object.arrange.sendToBack` immediately.
- Place Image / Logo / SVG (`file.place` requires `"rect": [x, y, w, h]` — NEVER pass `x`/`y`/`width`/`height`/`name` directly inside `file.place`!):
  `{"id": "file.place", "params": {"path": "<abs path>", "rect": [x, y, w, h]}}` followed by `{"id": "object.setProps", "params": {"ids": ["$0.ids.0"], "name": "logo"}}` (for background art, use `"rect": [0, 0, 1080, 1920]`, `"name": "bg_art"`).
- Localized Scrim (ONLY use in a zone where `scrim: true` or contrast fails — NEVER cover `hero_focus`):
  `{"id": "draw_shape", "params": {"shape": "rectangle", "x": 40, "y": 540, "width": 520, "height": 420, "fill": {"gradient": {"kind": "linear", "start": [40, 540], "end": [40, 960], "stops": [{"offset": 0.0, "color": "#090f1d", "opacity": 0.0}, {"offset": 0.5, "color": "#090f1d", "opacity": 0.72}, {"offset": 1.0, "color": "#090f1d", "opacity": 0.0}]}}, "stroke": "none", "name": "scrim_mid"}}`
- Styling existing text (`text.setStyle` `leading` is in **ABSOLUTE POINTS (`pt`)** like `110` or `"auto"`, NEVER a `1.1` multiplier; omit `leading` unless passing `pt >= size`):
  `{"id": "paint.setFill", "params": {"ids": ["$N.id"], "gradient": {"kind": "linear", "angle": 25, "stops": [{"offset": 0.0, "color": "#ffffff"}, {"offset": 0.55, "color": "#a7f3d0"}, {"offset": 1.0, "color": "#38bdf8"}]}}}`
  `{"id": "effect.apply", "params": {"ids": ["$N.id"], "effect": "stylize.dropShadow", "params": {"x": 0, "y": 6, "blur": 14, "opacity": 55, "color": "#090f1d"}}}`
- Icons (`brands/icons/*.svg`): Ready vector `.svg` paths for event features & metadata are supplied in `icons` (or call `find_icon`). Place them with `file.place` (`"rect": [x, y, 28, 28]`). NOTE: these SVGs use dark black strokes — recolor the SVG `Group` stroke white with `"target": "contents"`: `{"id": "paint.setStroke", "params": {"ids": ["$N.ids.0"], "color": "#ffffff", "width": 2.2, "target": "contents"}}`!
- Fast execution cadence (finish cleanly in 3-6 turns; max 18):
  1. Turn 1: Write your 5-line DESIGN PLAN + Group lines, then place the speaker photo (`vc_batch` `file.place`) and place text via `place_in_zone` / macro tools (never raw `text.create` in `vc_batch`).
  2. Turn 2+: Inspect `check_and_preview()`, write the 4 reflection lines, and apply minimal targeted edits until passed."""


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
    step_dir = ROOT / "runs_v2_step"
    if step_dir.exists():
        try:
            reports = sorted(step_dir.glob("*/report.json"), key=lambda p: p.stat().st_mtime)
            for rp in reports:
                data = json.loads(rp.read_text(encoding="utf-8"))
                if isinstance(data.get("layout_fingerprint"), dict):
                    fps.append({"name": rp.parent.name, **data["layout_fingerprint"]})
        except Exception:
            pass
    return fps[-limit:]


def _keyed_white_logo(logo_path: Path, plate_hex: str, fg_hex: str = "#ffffff") -> Path:
    """Key out solid plate_hex (#1e2942) to transparent alpha with edge un-premultiply; cache + save preview."""
    cache_dir = ROOT / "data" / "cache" / "logos"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = "white" if fg_hex.lower() == "#ffffff" else fg_hex.lstrip("#").lower()
    out_path = cache_dir / f"{logo_path.stem}_{tag}_keyed.png"
    preview_path = cache_dir / f"kct_{tag}_keyed_preview.png"
    if out_path.exists() and preview_path.exists():
        return out_path

    pr, pg, pb = pixels.hex_rgb(plate_hex)
    fr, fg_c, fb = pixels.hex_rgb(fg_hex)
    arr = np.array(Image.open(logo_path).convert("RGBA"), dtype=np.float32)
    rgb = arr[..., :3]
    plate = np.array([pr, pg, pb], dtype=np.float32)
    dist = np.linalg.norm(rgb - plate, axis=-1)
    # Smooth alpha ramp from plate distance 22..68
    alpha = np.clip((dist - 22.0) / 46.0, 0.0, 1.0)
    if fg_hex.lower() == "#ffffff":
        a_safe = np.maximum(alpha[..., None], 1e-3)
        fg = (rgb - (1.0 - alpha[..., None]) * plate) / a_safe
        fg = np.clip(fg, 0.0, 255.0)
    else:
        fg = np.broadcast_to(np.array([fr, fg_c, fb], dtype=np.float32), rgb.shape).copy()
    fg[alpha <= 0.02] = 0.0
    out_arr = np.dstack([fg, alpha * 255.0]).astype(np.uint8)
    keyed_im = Image.fromarray(out_arr, mode="RGBA")
    keyed_im.save(out_path)

    # Save composite preview (dark navy left + mid slate right) for manual inspection
    pw, ph = keyed_im.width + 80, keyed_im.height + 80
    prev = Image.new("RGBA", (pw, ph), (242, 235, 224, 255) if fg_hex.lower() != "#ffffff" else (30, 40, 66, 255))
    for y in range(ph):
        for x in range(pw // 2, pw):
            prev.putpixel((x, y), (100, 116, 139, 255))
    prev.alpha_composite(keyed_im, (40, 40))
    prev.convert("RGB").save(preview_path)
    return out_path


_NEGATED_ART_CLAUSE_RE = re.compile(
    r"\b(?:imagery only\s*[-—:]\s*)?(?:no|without)\s+(?:any\s+)?(?:text|letters?|words?|numerals?|numbers?|writing|signage|symbols?|typography|fonts?|logos?|brands?|branding|people|persons?|faces?|hands?|students?|quotes?|quotation marks?|apostrophes?)(?:\s*,\s*(?:no\s+)?(?:text|letters?|words?|numerals?|numbers?|writing|signage|symbols?|typography|fonts?|logos?|brands?|branding|people|persons?|faces?|hands?|students?|quotes?|quotation marks?|apostrophes?))*[.;,]?",
    re.I,
)


def _strip_negated_art_clauses(text: str) -> str:
    cleaned = _NEGATED_ART_CLAUSE_RE.sub("", text or "")
    cleaned = cleaned.replace('"', "").replace("“", "").replace("”", "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:-—")
    return cleaned


def _normalize_concept_raw(raw: dict[str, Any]) -> dict[str, Any]:
    """Map the 9-step Creative Director JSON onto _CreativeConcept's flat fields while preserving all 9 steps."""
    norm = dict(raw)
    if isinstance(norm.get("ideas"), list):
        norm["ideas"] = [
            {
                "kind": it.get("kind", ""),
                "image": it.get("image") or it.get("picture", ""),
                "why_meaning": it.get("why_meaning", ""),
                "obvious_cliche": it.get("obvious_cliche") or it.get("cliche", ""),
            }
            if isinstance(it, dict) else it
            for it in norm["ideas"]
        ]
    ev_type = norm.get("event_type")
    if isinstance(ev_type, dict) and not norm.get("meaning"):
        norm["meaning"] = str(ev_type.get("plain") or "")
        if not norm.get("uncertainty_notes"):
            norm["uncertainty_notes"] = str(ev_type.get("unclear") or "")
    aud = norm.get("audience")
    if isinstance(aud, dict) and not norm.get("audience_feel"):
        norm["audience_feel"] = " | ".join(str(aud.get(k) or "") for k in ("who", "stop_scroll") if aud.get(k))
    feel = norm.get("feelings")
    if isinstance(feel, dict) and not norm.get("mood"):
        words = feel.get("words") or []
        norm["mood"] = f"{', '.join(str(w) for w in words)}: {feel.get('why', '')}".strip(": ")
    ch = norm.get("choice")
    if isinstance(ch, dict):
        if not norm.get("idea"):
            norm["idea"] = str(ch.get("picked") or "")
        if not norm.get("rejected_cliche"):
            norm["rejected_cliche"] = str(ch.get("why_others_lost") or "")
    des = norm.get("design")
    if isinstance(des, dict):
        for k in ("dominant_element", "eye_path", "type_voice"):
            if not norm.get(k) and des.get(k):
                norm[k] = des[k]
        cols = des.get("colours")
        if isinstance(cols, dict):
            if not norm.get("ground_tone") or norm.get("ground_tone") == "dark":
                if cols.get("tone"):
                    norm["ground_tone"] = str(cols["tone"])
            if not norm.get("palette_hexes"):
                hexes = [str(cols.get(k)) for k in ("ground", "text", "accent") if cols.get(k)]
                if hexes:
                    norm["palette_hexes"] = hexes
        if not norm.get("content_structure"):
            els = des.get("design_elements") or []
            el_txt = "; ".join(f"{e.get('element', '')} ({e.get('job', '')})" for e in els if isinstance(e, dict))
            prio = des.get("info_priority") or {}
            norm["content_structure"] = f"eye_path: {norm.get('eye_path', '')}; priority: {prio}; elements: {el_txt}".strip()
    art = norm.get("art")
    if isinstance(art, dict):
        if "hero_choice" not in norm and art.get("hero_choice") is not None:
            norm["hero_choice"] = str(art.get("hero_choice"))
        if "art_layout" not in norm and art.get("art_layout") is not None:
            norm["art_layout"] = art.get("art_layout")
        if "art_medium" not in norm and art.get("art_medium") is not None:
            norm["art_medium"] = art.get("art_medium")
        if "background_art" not in norm:
            norm["background_art"] = art.get("background_art")
        if "hero_cutout" not in norm:
            norm["hero_cutout"] = art.get("hero_cutout")
    return norm


def _validate_concept(raw: dict[str, Any], brand: BrandProfile, has_supplied_bg: bool) -> tuple[_CreativeConcept | None, list[str]]:
    errs: list[str] = []
    try:
        c = _CreativeConcept.model_validate(_normalize_concept_raw(raw))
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
    if c.people:
        c.hero_cutout = None
    if c.background_art is not None:
        for attr in ("description", "subject", "composition", "devices"):
            setattr(c.background_art, attr, _strip_negated_art_clauses(getattr(c.background_art, attr)))
        text_blob = " ".join([
            c.background_art.description, c.background_art.subject,
            c.background_art.composition, c.background_art.devices,
        ])
        m = _FORBIDDEN_ART_WORDS.search(text_blob)
        if m:
            errs.append(f"background_art contains forbidden word/quote {m.group(0)!r} (no text/people/logos/quotes)")
    if c.hero_cutout is not None:
        c.hero_cutout.subject = _strip_negated_art_clauses(c.hero_cutout.subject)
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


def _normalize_layout_plan_raw(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize both the 8-step LAYOUT_PLAN JSON and legacy 4-zone JSON into one consistent dict."""
    norm = dict(raw) if isinstance(raw, dict) else {}
    zones = dict(norm.get("zones") or {}) if isinstance(norm.get("zones"), dict) else {}
    # Map brief-named title zone to `title` alias if needed while preserving original field keys
    if "event_title" in zones and "title" not in zones:
        zones["title"] = zones["event_title"]
    if "theme_lines" in zones and "highlights" not in zones:
        zones["highlights"] = zones["theme_lines"]
    for k, z in list(zones.items()):
        if isinstance(z, dict):
            z = dict(z)
            if "scrim" not in z:
                z["scrim"] = bool(z.get("overlap", False))
            if isinstance(z.get("align"), str) and z["align"].lower() == "centre":
                z["align"] = "center"
            zones[k] = z
    norm["zones"] = zones
    tiers = norm.get("tiers")
    if not norm.get("title_to_body_ratio"):
        ratio_val = tiers.get("title_to_body_ratio") if isinstance(tiers, dict) else None
        if not ratio_val:
            t1_sz = float((zones.get("event_title") or zones.get("title") or {}).get("expected_size_pt") or 0.0)
            t2_szs = [float(z.get("expected_size_pt") or 0.0) for k, z in zones.items() if k not in ("event_title", "title", "hero_focus", "whitespace") and isinstance(z, dict) and z.get("tier") == 2 and z.get("expected_size_pt")]
            if t1_sz > 0 and t2_szs and max(t2_szs) > 0:
                ratio_val = round(t1_sz / max(t2_szs), 2)
        norm["title_to_body_ratio"] = ratio_val or 3.2
    if 2.5 <= float(norm["title_to_body_ratio"]) < 3.0:
        norm["title_to_body_ratio"] = 3.0
    if not norm.get("alignment_axis"):
        tz = zones.get("title") or zones.get("event_title") or {}
        ax = str(tz.get("align") or "left").lower()
        norm["alignment_axis"] = "center" if ax == "centre" else ax
    if "allow_subject_overlap" not in norm:
        norm["allow_subject_overlap"] = any(bool(z.get("overlap")) for z in zones.values() if isinstance(z, dict))
    comp = norm.get("composition")
    if isinstance(comp, dict) and not norm.get("macro_structure") and comp.get("name"):
        norm["macro_structure"] = str(comp["name"])
    return norm


def _validate_layout_plan(raw: dict[str, Any], canvas: CanvasSpec, bg_art_map: dict[str, Any] | None) -> tuple[dict[str, Any] | None, list[str]]:
    errs: list[str] = []
    if not isinstance(raw, dict) or not isinstance(raw.get("zones"), dict):
        return None, ["missing zones object"]
    norm = _normalize_layout_plan_raw(raw)
    ratio = float(norm.get("title_to_body_ratio") or 0.0)
    if ratio < 3.0:
        errs.append(f"title_to_body_ratio {ratio:.2f} < 3.0")
    safe = canvas.safe_box
    sx0, sy0 = safe.x / canvas.width * 100.0, safe.y / canvas.height * 100.0
    sx1, sy1 = safe.right / canvas.width * 100.0, safe.bottom / canvas.height * 100.0

    zones = norm["zones"]
    if "title" not in zones and "event_title" not in zones:
        errs.append("zone 'event_title'/'title' missing")

    min_h_map = {"title": 12.0, "event_title": 12.0, "highlights": 8.0, "theme_lines": 8.0, "logistics": 6.0, "details": 12.0}
    for zname, z in zones.items():
        if zname in ("hero_focus", "whitespace"):
            continue
        if not isinstance(z, dict) or not all(k in z for k in ("x", "y", "w", "h")):
            errs.append(f"zone {zname!r} missing x/y/w/h")
            continue
        zx, zy, zw, zh = float(z["x"]), float(z["y"]), float(z["w"]), float(z["h"])
        # Shift/clamp zones into safe_box so 1-2% edge bleeds don't discard the entire layout plan
        zw = min(zw, sx1 - sx0)
        zh = min(zh, sy1 - sy0)
        zx = max(sx0, min(zx, sx1 - zw))
        zy = max(sy0, min(zy, sy1 - zh))
        z["x"], z["y"], z["w"], z["h"] = round(zx, 2), round(zy, 2), round(zw, 2), round(zh, 2)
        if zx < sx0 - 0.5 or zy < sy0 - 0.5 or (zx + zw) > sx1 + 0.5 or (zy + zh) > sy1 + 0.5:
            errs.append(f"zone {zname!r} outside safe_box ({sx0:.1f}..{sx1:.1f}%, {sy0:.1f}..{sy1:.1f}%)")
        if zy < 13.5 and zx < 50.0:
            errs.append(f"zone {zname!r} (x={zx:.1f}%, y={zy:.1f}%) overlaps top-left logo header (<13.5%)")
        mh = min_h_map.get(zname)
        if mh is not None and zh < mh:
            errs.append(f"zone {zname!r} height {zh:.1f}% < {mh:.0f}% minimum")
    # De-overlap stacked zones vertically within safe_box (ignore alias keys 'title'/'highlights')
    if not errs:
        uniq = [(k, z) for k, z in zones.items() if k not in ("hero_focus", "whitespace", "title", "highlights") and isinstance(z, dict) and all(m in z for m in ("x", "y", "w", "h"))]
        uniq.sort(key=lambda kv: float(kv[1]["y"]))
        for idx in range(1, len(uniq)):
            pk, pz = uniq[idx - 1]
            ck, cz = uniq[idx]
            px0, px1 = float(pz["x"]), float(pz["x"]) + float(pz["w"])
            cx0, cx1 = float(cz["x"]), float(cz["x"]) + float(cz["w"])
            x_ov = max(0.0, min(px1, cx1) - max(px0, cx0))
            if x_ov > 0.35 * min(float(pz["w"]), float(cz["w"])):
                p_bot = float(pz["y"]) + float(pz["h"])
                if float(cz["y"]) < p_bot + 0.8:
                    new_y = round(p_bot + 1.0, 2)
                    avail_h = round(sy1 - new_y, 2)
                    if avail_h >= 2.0:
                        cz["y"] = new_y
                        cz["h"] = round(min(float(cz["h"]), avail_h), 2)
        if "event_title" in zones and "title" in zones:
            zones["title"] = zones["event_title"]
        if "theme_lines" in zones and "highlights" in zones:
            zones["highlights"] = zones["theme_lines"]
    return (None if errs else norm), errs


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
        "macro_structure": (concept or {}).get("macro_structure") or (layout_plan or {}).get("macro_structure") or "asymmetric_corner",
        "image_placement": img_place,
        "title_alignment": title_align,
        "ground_tone": (concept or {}).get("ground_tone", "dark"),
        "device_count": int((design_checks.get("decorative_budget") or {}).get("count", 0)),
    }


def _pick_voice_fonts(type_voice: str, fonts_available: dict[str, list[str]]) -> tuple[tuple[str, str], tuple[str, str]]:
    """Select (display_family, display_style), (body_family, body_style) from fonts_available matching concept.type_voice."""
    tv_low = (type_voice or "").lower()
    disp = ("Montserrat", "ExtraBold") if "Montserrat" in fonts_available and "ExtraBold" in fonts_available["Montserrat"] else ("Georgia", "Bold")
    for fam, styles in fonts_available.items():
        if fam.lower() in tv_low:
            st = "Bold" if "Bold" in styles else ("ExtraBold" if "ExtraBold" in styles else styles[0])
            disp = (fam, st)
            break
    body = ("Barlow", "Regular") if "Barlow" in fonts_available and "Regular" in fonts_available["Barlow"] else disp
    for fam, styles in fonts_available.items():
        if fam.lower() in tv_low and fam != disp[0]:
            st = "Regular" if "Regular" in styles else styles[0]
            body = (fam, st)
            break
    return disp, body


def _premeasure_for_layout(
    brief: Brief,
    canvas: CanvasSpec,
    layout_plan: dict[str, Any],
    concept: dict[str, Any],
    fonts_available: dict[str, list[str]],
) -> dict[str, Any]:
    """Pre-measure brief fields using exact sizes implied by layout_plan (title via fit_text, body via title_to_body_ratio)."""
    zones = layout_plan.get("zones") or {}
    disp_fam, disp_st = _pick_voice_fonts(str(concept.get("type_voice") or ""), fonts_available)[0]
    body_fam, body_st = _pick_voice_fonts(str(concept.get("type_voice") or ""), fonts_available)[1]
    cta_st = "Bold" if "Bold" in (fonts_available.get(body_fam) or []) else body_st

    def zone_w(name: str, default_pct: float = 80.0) -> float:
        z = zones.get(name) or {}
        return round(float(z.get("w", default_pct)) / 100.0 * canvas.width, 1)

    title_w = zone_w("title", 85.0)
    fit_res = json.loads(pt.fit_text(brief.event_title, disp_fam, disp_st, title_w, max_lines=2, max_size_pt=165.0, min_size_pt=72.0))
    title_sz = float(fit_res.get("size_pt") or 120.0)
    ratio = max(float(layout_plan.get("title_to_body_ratio") or 3.5), 3.0)
    body_sz = max(28.0, round(title_sz / ratio, 1))
    tagline_sz = max(28.0, round(body_sz * 1.15, 1))
    label_sz = max(20.0, round(body_sz * 0.72, 1))

    entries: list[dict[str, Any]] = []

    def add_entry(field_name: str, text: str, fam: str, st: str, sz: float, w: float, tracking: float = 0.0) -> None:
        if not text.strip():
            return
        res = json.loads(pt.measure_text(text, fam, st, sz, w, tracking=tracking))
        entries.append({
            "field": field_name,
            "key": {"text": text, "font": fam, "style": st, "size": sz, "tracking": tracking, "width": w},
            "lines": res.get("lines"),
            "widest_pt": res.get("widest_pt"),
            "height_pt": res.get("height_pt"),
        })

    add_entry("event_title", brief.event_title, disp_fam, disp_st, title_sz, title_w)
    if brief.organizer:
        add_entry("organizer", brief.organizer, body_fam, cta_st, max(24.0, label_sz), zone_w("title", 85.0))
    if brief.subtitle:
        add_entry("subtitle", brief.subtitle, body_fam, body_st, body_sz, zone_w("tagline", 70.0))
    if brief.tagline:
        add_entry("tagline", brief.tagline, body_fam, body_st, tagline_sz, zone_w("tagline", 70.0))
    details_w = zone_w("details", 60.0)
    highlights_w = zone_w("theme_lines", zone_w("highlights", details_w))
    logistics_w = zone_w("logistics", details_w) if "logistics" in zones else details_w

    def _split_clause_lines(text: str) -> str:
        if "\n" in text:
            return text
        parts = re.split(r"([,;])\s+", text.strip())
        # re.split with capturing group gives [clause0, delim0, clause1, delim1, ...]
        if len(parts) < 5:  # fewer than 3 clauses
            return text
        clauses: list[str] = []
        for idx in range(0, len(parts), 2):
            c = parts[idx].strip()
            d = parts[idx + 1] if idx + 1 < len(parts) else ""
            if not c:
                continue
            clauses.append(c + d)
        if len(clauses) >= 3 and all(len(c) <= 55 and len(c.split()) >= 2 for c in clauses):
            return "\n".join(clauses)
        return text

    for i, line in enumerate(brief.theme_lines + brief.extra_lines):
        use_text = _split_clause_lines(line) if i < len(brief.theme_lines) else line
        use_sz = body_sz
        if "\n" in use_text:
            expected_n = len(use_text.splitlines())
            while use_sz > 26.0:
                probe = json.loads(pt.measure_text(use_text, body_fam, body_st, use_sz, highlights_w))
                if int(probe.get("line_count") or 0) <= expected_n:
                    break
                use_sz = round(use_sz - 2.0, 1)
        add_entry(f"highlight[{i}]", use_text, body_fam, body_st, use_sz, highlights_w)
    for fname in ("date", "time", "venue"):
        val = getattr(brief, fname, None)
        if val:
            fsz = max(40.0, tagline_sz) if (fname == "date" and canvas.width >= 1000) else body_sz
            add_entry(fname, val, body_fam, body_st, fsz, logistics_w)
    if brief.cta:
        add_entry("cta", brief.cta, body_fam, cta_st, body_sz, zone_w("cta", 60.0))
    for i, line in enumerate(brief.contact_lines):
        add_entry(f"contact[{i}]", line, body_fam, body_st, body_sz, details_w)

    return {
        "note": "Valid ONLY for the exact (text, font, style, size, tracking, width) in `key`. Call measure_text again if you change any of them.",
        "implied_sizes": {"title_pt": title_sz, "tagline_pt": tagline_sz, "body_pt": body_sz, "label_min_pt": label_sz},
        "items": entries,
    }


def _check_stale_measurements(info: dict[str, Any], pre_measured: dict[str, Any] | None) -> list[str]:
    """Compare rendered text nodes against pre_measured keys; re-measure in code if stale."""
    items = (pre_measured or {}).get("items") or []
    if not items:
        return []
    by_text = {str(it["key"]["text"]).strip().lower(): it["key"] for it in items}
    notes: list[str] = []
    for n in _flatten_nodes(info):
        if n.get("kind") != "Type" or n.get("visible") is False:
            continue
        txt = str(n.get("text") or "").strip()
        key = by_text.get(txt.lower())
        if not key:
            continue
        nb = _box_of(n)
        sz = float(n.get("size") or (nb.h * 0.7 if nb else key["size"]))
        w = float(nb.w if nb else key["width"])
        fam = str(n.get("font") or key["font"])
        if fam.lower() != key["font"].lower() or abs(sz - key["size"]) > 1.0 or abs(w - key["width"]) > 5.0:
            re_res = json.loads(pt.measure_text(txt, fam, key["style"], sz, w, tracking=key["tracking"]))
            notes.append(
                f"stale measurement for id={n.get('id')} ({txt[:24]!r}): rendered font={fam} size={sz:.1f}pt w={w:.1f}pt "
                f"!= pre_measured size={key['size']}pt w={key['width']}pt -> re-measured widest={re_res.get('widest_pt')}pt h={re_res.get('height_pt')}pt"
            )
    return notes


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
    reuse_art: Path | None = None,
    reuse_plan: Path | None = None,
    person_override: int | None = None,
    strict: bool = False,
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
        pre_measured: dict[str, Any] = {}
        loaded_plan = json.loads(Path(reuse_plan).read_text(encoding="utf-8")) if (reuse_plan is not None and Path(reuse_plan).exists()) else None

        # ---- 3.3 CREATIVE_DIRECTOR (reasoning high, temp 0.8) ------------------------------------
        t_cd = time.monotonic()
        skills = _load_genre_skills()
        recent_fps = load_recent_fingerprints(5)
        fonts_available = _available_fonts_summary()
        supplied_bgs = [item for item in inventory.values() if item.kind == AssetKind.background]
        has_supplied_bg = bool(supplied_bgs)
        if loaded_plan and loaded_plan.get("concept"):
            concept = _CreativeConcept.model_validate(loaded_plan["concept"])
            notes.append(f"reusing concept from {reuse_plan}")
        else:
            n_speakers = len(brief.speakers or []) + (1 if brief.chief_guest else 0)
            brief_texts = [v for _, v in brief.text_fields() if v]
            from poster_agent.design_extractor import map_genre as _map_genre
            from poster_agent.design_priors import format_genre_priors_summary as _fmt_priors
            _inferred_genre = _map_genre("", " ".join(brief_texts), name)
            _priors_summary = _fmt_priors(_inferred_genre)
            cd_user = json.dumps({
                "canvas": {"format": fmt, "width_pt": canvas.width, "height_pt": canvas.height},
                "brand": {"name": brand.name, "palette": brand.palette, "forbidden_grounds": brand.forbidden_grounds},
                "generation_available": comfy is not None,
                "space_budget": {
                    "n_speakers": n_speakers,
                    "n_fields": len(brief_texts),
                    "total_text_chars": sum(len(t) for t in brief_texts),
                },
                "asset_inventory": [{"id": i.id, "kind": i.kind.value, "label": i.label, "size": f"{i.width}x{i.height}"} for i in inventory.values()],
                "brief": brief.model_dump(exclude_none=True, exclude_defaults=True),
                "fonts_available": fonts_available,
                "genre_skills": skills,
                "corpus_priors": _priors_summary,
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

        photo_preps: list[dict[str, Any]] = []
        photo_selection_status: str | None = None
        photo_selection_warnings: list[str] = []
        brief_photo_person = getattr(brief, "photo_person", None)
        people_specs = list(concept.people or [])
        if people_specs:
            for pidx, pspec in enumerate(people_specs):
                aid = str(pspec.get("asset") or pspec.get("asset_id") or "")
                item = inventory.get(aid)
                if not item:
                    continue
                out_key = aid if len(people_specs) == 1 else f"{aid}_p{pidx + 1}"
                cur_path = (ROOT / item.path).resolve()
                # Enforce P0.1-P0.3: if single speaker & no brief.photo_person & no --person, do NOT invent a selection
                sel = pspec.get("selection") if (len(people_specs) > 1 and isinstance(pspec.get("selection"), dict)) else None
                crop_p = str(pspec.get("crop") or "head_shoulders")
                crop_preset = "half_body" if crop_p == "half_body" else "head_and_shoulders"
                req_treat = str(pspec.get("treatment") or "cutout_bleed")
                pinfo = process_speaker_photo(
                    cur_path, run_dir / "assets", out_key,
                    llm=llm, selection=sel, photo_person=brief_photo_person if len(people_specs) == 1 else None,
                    crop_preset=crop_preset, requested_treatment=req_treat,
                    person_override=person_override if len(people_specs) == 1 else None,
                    run_dir=run_dir, photo_zone_px=round(canvas.height * 0.40, 1),
                )
                if pinfo.get("photo_selection") == "guessed":
                    photo_selection_status = "guessed"
                    wmsg = f"ambiguous speaker photo {out_key}: {pinfo['reason']} (preview: {pinfo['crop_preview']})"
                    photo_selection_warnings.append(wmsg)
                    notes.append(f"WARNING: {wmsg}")
                    if strict:
                        raise RuntimeError(f"--strict stopped: {wmsg}")
                elif photo_selection_status is None:
                    photo_selection_status = pinfo.get("photo_selection")
                ready_assets[out_key] = {
                    "path": pinfo["path"],
                    "kind": item.kind.value,
                    "label": pspec.get("photo_story") or item.label,
                    "width": pinfo["width"],
                    "height": pinfo["height"],
                    "cutout": pinfo["cutout"],
                    "treatment": pinfo["treatment"],
                    "chosen_person": pinfo["chosen_person"],
                    "photo_selection": pinfo["photo_selection"],
                    "reason": pinfo["reason"],
                    "crop_preview": pinfo["crop_preview"],
                    "matte_preview": pinfo["matte_preview"],
                    "name_field": pspec.get("name_field"),
                    "role_field": pspec.get("role_field"),
                }
                if out_key != aid and aid in ready_assets:
                    ready_assets.pop(aid, None)
                photo_preps.append({"asset": out_key, **pinfo})
                notes.append(
                    f"{out_key}: person #{pinfo['chosen_person']} [{pinfo['photo_selection']}] ({pinfo['reason']}) -> {pinfo['treatment']} "
                    f"(upscale={pinfo['upscale_ratio']:.2f}x, messy={pinfo['matte_messy']})"
                )
        else:
            for prep in concept.photo_prep:
                item = inventory.get(prep.asset_id)
                if not item or item.id not in ready_assets:
                    continue
                cur_path = (ROOT / item.path).resolve()
                crop_preset = prep.framing if prep.framing in ("face", "head", "head_and_shoulders", "half_body") else "head_and_shoulders"
                req_treat = "cutout_bleed" if prep.cutout else "framed"
                pinfo = process_speaker_photo(
                    cur_path, run_dir / "assets", item.id,
                    llm=llm, selection=None, photo_person=brief_photo_person,
                    crop_preset=crop_preset, requested_treatment=req_treat,
                    person_override=person_override, run_dir=run_dir,
                    photo_zone_px=round(canvas.height * 0.40, 1),
                )
                if pinfo.get("photo_selection") == "guessed":
                    photo_selection_status = "guessed"
                    wmsg = f"ambiguous speaker photo {item.id}: {pinfo['reason']} (preview: {pinfo['crop_preview']})"
                    photo_selection_warnings.append(wmsg)
                    notes.append(f"WARNING: {wmsg}")
                    if strict:
                        raise RuntimeError(f"--strict stopped: {wmsg}")
                elif photo_selection_status is None:
                    photo_selection_status = pinfo.get("photo_selection")
                ready_assets[item.id].update(
                    path=pinfo["path"], width=pinfo["width"], height=pinfo["height"],
                    cutout=pinfo["cutout"], treatment=pinfo["treatment"],
                    chosen_person=pinfo["chosen_person"], photo_selection=pinfo["photo_selection"],
                    reason=pinfo["reason"], crop_preview=pinfo["crop_preview"], matte_preview=pinfo["matte_preview"],
                )
                photo_preps.append({"asset": item.id, **pinfo})
                notes.append(
                    f"{item.id}: person #{pinfo['chosen_person']} [{pinfo['photo_selection']}] ({pinfo['reason']}) -> {pinfo['treatment']} "
                    f"(upscale={pinfo['upscale_ratio']:.2f}x, messy={pinfo['matte_messy']})"
                )

        gen = AssetGenerator(comfy, run_dir / "assets") if comfy is not None else None
        has_sp_photos = any(it.kind in (AssetKind.headshot, AssetKind.photo) for it in inventory.values())
        recent_fams = [str(fp.get("macro_structure")) for fp in recent_fps if isinstance(fp, dict) and fp.get("macro_structure")]

        # Pre-solve zones BEFORE generating background art so art_prompt knows the exact art zone
        pre_art_zone_hint = ""
        if reuse_art is None and gen is not None and concept.background_art is not None and not supplied_bgs:
            pre_feas, _ = search_arrangements(
                brief, canvas, inventory,
                has_art=(not has_sp_photos),
                recent_families=recent_fams,
                genre=concept.genre,
            )
            if pre_feas:
                art_zs = [z for z in pre_feas[0].zones if z.kind == "art"]
                if art_zs:
                    az = art_zs[0].rect
                    pre_art_zone_hint = (
                        f"Place the main illustration strictly inside x={round(az.x/canvas.width*100)}%..{round(az.right/canvas.width*100)}%, "
                        f"y={round(az.y/canvas.height*100)}%..{round(az.bottom/canvas.height*100)}% and keep all other regions calm, light, and uncluttered for text."
                    )

        bg_path: Path | None = None
        bg_art_map: dict[str, Any] | None = None
        if reuse_art is not None and Path(reuse_art).exists():
            bg_path = Path(reuse_art).resolve()
            bg_art_map = json.loads(pt.art_map(str(bg_path), canvas.width, canvas.height))
            notes.append(f"reusing cached background art -> {bg_path}")
        elif gen is not None and concept.background_art is not None:
            a = concept.background_art
            raw_med = (a.medium or "handmade_illustration").strip().lower().replace("-", "_")
            eff_med = "handmade_illustration" if raw_med == "geometric_vectorcraft" else (a.medium or "handmade_illustration")
            preset = resolve_handmade_preset(concept.genre)
            eff_style = a.style
            if eff_med.lower().replace("-", "_") in ("handmade_illustration", "handmade", "flat_vector"):
                if preset["prompt_cue"] not in eff_style:
                    eff_style = f"{eff_style}; {preset['prompt_cue']}".strip("; ")
            _priors_comp_hint = ""
            try:
                from poster_agent.design_priors import art_prompt_hints as _aph
                _ah = _aph(concept.genre)
                _priors_comp_hint = (
                    f"Keep the main subject compact (~{round(_ah['target_subject_share_pct'])}% of canvas) "
                    f"with at least ~{round(_ah['target_calm_share_pct'])}% calm space fading softly into the ground."
                )
            except Exception:
                pass
            eff_comp = ". ".join(p.strip(". ") for p in (a.composition, pre_art_zone_hint, _priors_comp_hint) if p and p.strip())
            art = ArtDirection(description=a.description, subject=a.subject, composition=eff_comp,
                               devices=a.devices, color_roles=a.color_roles, style=eff_style, lighting=a.lighting,
                               medium=eff_med, tone=a.tone, palette=[resolve_color(brand, c) for c in a.palette])
            calm = CalmLayout("", [], all_calm=True)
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

        if concept.hero_cutout is not None:
            h = concept.hero_cutout
            hid = h.id or "hero"
            cached_hero = (Path(reuse_art).parent / f"{hid}.png") if reuse_art is not None else None
            if cached_hero is not None and cached_hero.exists():
                p = cached_hero.resolve()
                with Image.open(p) as im:
                    ready_assets[hid] = {"path": str(p), "kind": "generated_hero", "width": im.width, "height": im.height}
                notes.append(f"reusing cached hero cutout -> {p}")
            elif gen is not None:
                aspect = h.aspect if h.aspect in ("1:1", "4:5", "3:4", "16:9", "9:16") else "1:1"
                med_kind = (concept.art_medium.get("kind") if isinstance(concept.art_medium, dict) else str(concept.art_medium or "flat_vector"))
                try:
                    ref, info = gen.hero_cutout(hid, h.subject, aspect=aspect, style=med_kind)
                    generated.append(info)
                    p = (ROOT / ref.path).resolve()
                    with Image.open(p) as im:
                        ready_assets[ref.id] = {"path": str(p), "kind": "generated_hero", "width": im.width, "height": im.height}
                    notes.append(f"generated hero cutout ({info.model}, {info.seconds:.1f}s)")
                except Exception as e:
                    notes.append(f"hero cutout failed ({str(e)[:140]})")

        qr_assets = [{"url": url, "path": str(qr_svg(url, dark=brand.palette["primary"]).resolve())} for url in _brief_urls(brief)]
        phase_times["phase2_assets_s"] = round(time.monotonic() - t_art, 3)

        # ---- 3.5 LAYOUT_PLAN (deterministic Zone Solver, fallback to LLM only if infeasible) ---
        t_lp = time.monotonic()
        matched_skill = skills.get(concept.genre, skills.get("technical_talk", ""))
        content_roles = classify_content_roles(brief, canvas)
        if loaded_plan and loaded_plan.get("layout_plan"):
            layout_plan = loaded_plan["layout_plan"]
            pre_measured = loaded_plan.get("pre_measured") or _premeasure_for_layout(brief, canvas, layout_plan, concept_dict, fonts_available)
            notes.append(f"reusing layout_plan from {reuse_plan}")
        else:
            has_sp_photos = any(it.kind in (AssetKind.headshot, AssetKind.photo) for it in inventory.values())
            recent_fams = [str(fp.get("macro_structure")) for fp in recent_fps if isinstance(fp, dict) and fp.get("macro_structure")]
            feasible_sols, infeasible_sols = search_arrangements(
                brief, canvas, inventory,
                has_art=(bg_path is not None and not has_sp_photos),
                recent_families=recent_fams,
                subject_box=(bg_art_map or {}).get("subject_box"),
                genre=concept.genre,
            )
            if feasible_sols:
                top_sol = feasible_sols[0]
                render_wireframe(top_sol, canvas, run_dir / "zone_wireframe.png", title=name)
                zones_dict: dict[str, Any] = {}
                for z in top_sol.zones:
                    z_entry: dict[str, Any] = {
                        "canonical_id": z.id,
                        "x": round(z.rect.x / canvas.width * 100.0, 2),
                        "y": round(z.rect.y / canvas.height * 100.0, 2),
                        "w": round(z.rect.w / canvas.width * 100.0, 2),
                        "h": round(z.rect.h / canvas.height * 100.0, 2),
                        "align": z.anchor if z.anchor in ("left", "right") else "centre",
                        "tier": 1 if z.kind in ("identity", "art") else (2 if z.kind in ("speaker_card", "facts", "action") else 3),
                        "pattern": z.pattern,
                        "fields": z.fields,
                        "assets": z.assets,
                        "role_sizes": z.role_sizes,
                        "overlap": False,
                        "scrim": False,
                    }
                    if "photo_rect" in z.sub_rects:
                        pr = z.sub_rects["photo_rect"]
                        z_entry["photo_rect_pt"] = [pr.x, pr.y, pr.w, pr.h]
                    if "text_rect" in z.sub_rects:
                        tr = z.sub_rects["text_rect"]
                        z_entry["text_rect_pt"] = [tr.x, tr.y, tr.w, tr.h]
                    zones_dict[z.id] = z_entry
                    for fname in z.fields:
                        base_f = "event_title" if fname == "event_title" else (
                            "subtitle" if fname == "subtitle" else (
                            "theme_lines" if fname == "theme_lines" else (
                            "speakers" if fname.startswith("speaker_") else fname)))
                        if base_f not in zones_dict:
                            zones_dict[base_f] = z_entry
                    if z.kind in ("art", "speaker_card") and "hero_focus" not in zones_dict:
                        hr = z.sub_rects.get("photo_rect", z.rect)
                        zones_dict["hero_focus"] = {
                            "x": round(hr.x / canvas.width * 100.0, 2),
                            "y": round(hr.y / canvas.height * 100.0, 2),
                            "w": round(hr.w / canvas.width * 100.0, 2),
                            "h": round(hr.h / canvas.height * 100.0, 2),
                        }
                layout_plan = {
                    "composition": {"name": top_sol.name, "family": top_sol.family, "why_fits": f"Zone solver top score {top_sol.score:.3f} in {top_sol.solve_ms:.1f}ms"},
                    "zones": zones_dict,
                    "rhythm": {"related_pct": 1.2, "group_pct": 2.4, "section_pct": 4.2},
                    "solver_score": top_sol.score,
                    "solver_time_ms": top_sol.solve_ms,
                    "fallback_steps": top_sol.fallback_steps,
                    "allow_subject_overlap": bool(has_sp_photos),
                }
                notes.append(f"zone_solver: {top_sol.name} (score={top_sol.score:.3f}, {top_sol.solve_ms:.1f}ms, {len(top_sol.zones)} zones)")
                if has_sp_photos and isinstance(layout_plan, dict):
                    layout_plan["allow_subject_overlap"] = True
                pre_measured = _premeasure_for_layout(brief, canvas, layout_plan, concept_dict, fonts_available)
            else:
                notes.append(f"zone_solver infeasible ({[r.infeasible_reason for r in infeasible_sols[:2]]}); falling back to LLM LAYOUT_PLAN")
                brief_fields = {
                    k: ({"items": v, "total_chars": sum(len(str(x)) for x in v)} if isinstance(v, list) else {"text": v, "chars": len(str(v))})
                    for k, v in brief.model_dump(exclude_none=True, exclude_defaults=True).items()
                    if k not in ("brand", "format", "style_notes", "meaning_hint") and v
                }
                lp_payload = json.dumps({
                    "canvas": {"width_pt": canvas.width, "height_pt": canvas.height, "safe_box_pt": canvas.safe_box.model_dump()},
                    "reserved_zones_pct": {
                        "logo": {"x": 4.5, "y": 2.5, "w": 42.0, "h": 10.5},
                        "qr": {"x": 82.0, "y": 89.5, "w": 14.5, "h": 8.0} if qr_assets else None,
                    },
                    "brief_fields": brief_fields,
                    "content_roles": content_roles,
                    "ready_assets": {k: {"kind": v.get("kind"), "width": v.get("width"), "height": v.get("height"), "cutout": bool(v.get("cutout"))} for k, v in ready_assets.items()},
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
                lp_images = [bg_path] if bg_path else ([Path(ready_assets["hero"]["path"])] if "hero" in ready_assets else None)
                validated_lp: dict[str, Any] | None = None
                lp_err = ""
                for attempt in range(2):
                    msg_lp = lp_payload if attempt == 0 else (lp_payload + f"\n\nFIX LAYOUT ERRORS: {lp_err}")
                    try:
                        raw_lp = llm.generate_json(LAYOUT_PLAN_SYSTEM, msg_lp, images=lp_images, temperature=0.2, reasoning_effort="none")
                        validated_lp, lp_errs = _validate_layout_plan(raw_lp, canvas, bg_art_map)
                        if validated_lp is not None:
                            break
                        lp_err = "; ".join(lp_errs)
                    except Exception as e:
                        lp_err = str(e)[:140]
                if validated_lp is None:
                    validated_lp = _fallback_layout_plan(canvas)
                layout_plan = validated_lp
                if has_sp_photos and isinstance(layout_plan, dict):
                    layout_plan["allow_subject_overlap"] = True
                pre_measured = _premeasure_for_layout(brief, canvas, layout_plan, concept_dict, fonts_available)
        (run_dir / "plan.json").write_text(json.dumps({"concept": concept_dict, "layout_plan": layout_plan, "pre_measured": pre_measured}, indent=1, ensure_ascii=False), encoding="utf-8")
        phase_times["phase2_5_layout_plan_s"] = round(time.monotonic() - t_lp, 3)

        # ---- 3.6 Place invariants BEFORE designer loop -------------------------------------------
        t_p3 = time.monotonic()
        brand_info = json.loads(pt.brand_info(brand.key))
        canvas_info = json.loads(pt.canvas_info(fmt, brand.key))
        rect_logo_meta = brand.logos.get("rectangle") or next(iter(brand.logos.values()))
        orig_logo_path = (ROOT / rect_logo_meta.path).resolve()
        plate_hex = _logo_plate_hex(orig_logo_path) or "#1e2942"

        # Sample logo zone luminance on bg_art (if present) and drive Stage 0 placement from corpus logo_manifest
        safe = canvas.safe_box
        _init_bg_lum = 0.15 if concept.ground_tone == "dark" else 0.85
        try:
            from poster_agent.design_priors import build_logo_manifest as _s0_logo_manifest
            _s0_manifest = _s0_logo_manifest(
                canvas_w=canvas.width,
                canvas_h=canvas.height,
                bg_luminance=_init_bg_lum,
                genre=concept.genre,
            )
            _lx, _ly, _lw, _lh = _s0_manifest["logo_rect_pt"]
            _max_w = canvas.width * (min(brand.logo_rules.max_width_pct, 42.0) / 100.0)
            logo_w = round(min(_lw, _max_w), 1)
            logo_h = round(logo_w / max(rect_logo_meta.aspect, 0.5), 1)
            max_h = canvas.height * (brand.logo_rules.max_height_pct / 100.0)
            if logo_h > max_h:
                logo_h = round(max_h, 1)
                logo_w = round(logo_h * max(rect_logo_meta.aspect, 0.5), 1)
            logo_x = round(max(safe.x, min(safe.right - logo_w, _lx)), 1)
            logo_y = round(max(safe.y, _ly), 1)
            if _s0_manifest.get("missing_variants"):
                notes.append(f"stage0_logo: missing variants={_s0_manifest['missing_variants']}")
        except Exception:
            target_w_pct = min(brand.logo_rules.max_width_pct, 42.0)
            logo_w = round(canvas.width * (target_w_pct / 100.0), 1)
            logo_h = round(logo_w / max(rect_logo_meta.aspect, 0.5), 1)
            max_h = canvas.height * (brand.logo_rules.max_height_pct / 100.0)
            if logo_h > max_h:
                logo_h = round(max_h, 1)
                logo_w = round(logo_h * max(rect_logo_meta.aspect, 0.5), 1)
            logo_x, logo_y = round(safe.x, 1), round(safe.y, 1)
        use_keyed_logo = (concept.ground_tone == "dark")
        if bg_path is not None:
            with Image.open(bg_path) as bim:
                bim_rgb = bim.convert("RGB").resize((round(canvas.width), round(canvas.height)))
                crop = np.array(bim_rgb.crop((round(logo_x), round(logo_y), round(logo_x + logo_w), round(logo_y + logo_h))))
                zone_lum = float(np.median(pixels.lum_array(crop)))
                use_keyed_logo = use_keyed_logo or (zone_lum < 0.55)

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
            else:
                ground_hex = concept.palette_hexes[0] if concept.palette_hexes else ("#0b1120" if concept.ground_tone == "dark" else "#f4ecdc")
                grad_end = "#162442" if concept.ground_tone == "dark" else "#e7edf5"
                init_steps.append({
                    "id": "draw_shape",
                    "params": {
                        "shape": "rectangle", "x": 0, "y": 0, "width": canvas.width, "height": canvas.height,
                        "fill": {"gradient": {"kind": "linear", "angle": 165, "stops": [{"offset": 0.0, "color": ground_hex}, {"offset": 1.0, "color": grad_end}]}},
                        "stroke": "none", "name": "bg_art",
                    },
                })
            is_white_keyed = bool(use_keyed_logo)
            if use_keyed_logo:
                logo_file = _keyed_white_logo(orig_logo_path, plate_hex, fg_hex="#ffffff")
            else:
                logo_file = _keyed_white_logo(orig_logo_path, plate_hex, fg_hex=plate_hex)
            idx_logo = len(init_steps)
            init_steps.append({"id": "file.place", "params": {"path": str(logo_file), "rect": [logo_x, logo_y, logo_w, logo_h]}})
            init_steps.append({"id": "object.setProps", "params": {"ids": [f"${idx_logo}.ids.0"], "name": "logo"}})

            # Styled handmade VectorCraft backdrop elements (inspired by Expert Talk, Agile Leadership, Soil Day)
            if concept.ground_tone != "dark":
                frame_col = resolve_color(brand, (concept.palette_hexes[2] if len(concept.palette_hexes) > 2 else brand.palette.get("accent", "#0f4c81")))
                # Softly tinted inner card / split backdrop so background is never plain flat paper
                init_steps.append({
                    "id": "draw_shape",
                    "params": {
                        "shape": "rectangle", "x": 36.0, "y": round(logo_y + logo_h + 14.0, 1),
                        "width": round(canvas.width - 72.0, 1), "height": round(canvas.height - (logo_y + logo_h + 50.0), 1),
                        "radius": 18, "fill": frame_col, "stroke": "none",
                        "opacity": 5, "name": "bg_panel_tint",
                    },
                })
                # Subtle outer hairline border frame
                init_steps.append({
                    "id": "draw_shape",
                    "params": {
                        "shape": "rectangle", "x": 22.0, "y": 22.0,
                        "width": round(canvas.width - 44.0, 1), "height": round(canvas.height - 44.0, 1),
                        "radius": 8, "fill": "none", "stroke": frame_col, "strokeWidth": 2.5,
                        "opacity": 45, "name": "bg_art_frame",
                    },
                })
                # Subtle 3x3 halftone dot-grid corner accent in top-right (clear of logo & QR)
                for dr in range(3):
                    for dc in range(3):
                        init_steps.append({
                            "id": "draw_shape",
                            "params": {
                                "shape": "ellipse",
                                "x": round(canvas.width - 110.0 + dc * 18.0, 1),
                                "y": round(46.0 + dr * 18.0, 1),
                                "width": 7.0, "height": 7.0,
                                "fill": frame_col, "stroke": "none", "opacity": 22,
                                "name": f"bg_corner_dot_{dr}_{dc}",
                            },
                        })
                # If a localized subject_box (not full-bleed canvas) overlaps body text zones, add a soft cream card behind them
                sbox_raw = (bg_art_map or {}).get("subject_box")
                canvas_area = float(canvas.width * canvas.height)
                if (
                    bg_path is not None
                    and not has_sp_photos
                    and isinstance(sbox_raw, (list, tuple))
                    and len(sbox_raw) == 4
                    and (float(sbox_raw[2]) * float(sbox_raw[3])) < 0.85 * canvas_area
                ):
                    sb_x, sb_y, sb_w, sb_h = [float(v) for v in sbox_raw]
                    ov_rects: list[tuple[float, float, float, float]] = []
                    for zk, zv in (layout_plan.get("zones") or {}).items():
                        if zk not in ("zone_about", "zone_list", "zone_facts", "zone_action") or not isinstance(zv, dict):
                            continue
                        zx0 = float(zv.get("x", 0)) / 100.0 * canvas.width
                        zy0 = float(zv.get("y", 0)) / 100.0 * canvas.height
                        zw0 = float(zv.get("w", 0)) / 100.0 * canvas.width
                        zh0 = float(zv.get("h", 0)) / 100.0 * canvas.height
                        ix = max(0.0, min(zx0 + zw0, sb_x + sb_w) - max(zx0, sb_x))
                        iy = max(0.0, min(zy0 + zh0, sb_y + sb_h) - max(zy0, sb_y))
                        if ix * iy > 0.12 * max(1.0, zw0 * zh0):
                            ov_rects.append((zx0, zy0, zx0 + zw0, zy0 + zh0))
                    if ov_rects:
                        bx0 = max(safe.x - 16.0, min(r[0] for r in ov_rects) - 18.0)
                        by0 = max(safe.y, min(r[1] for r in ov_rects) - 16.0)
                        bx1 = min(safe.right + 16.0, max(r[2] for r in ov_rects) + 18.0)
                        by1 = min(safe.bottom, max(r[3] for r in ov_rects) + 18.0)
                        init_steps.append({
                            "id": "draw_shape",
                            "params": {
                                "shape": "rectangle", "x": round(bx0, 1), "y": round(by0, 1),
                                "width": round(bx1 - bx0, 1), "height": round(by1 - by0, 1),
                                "radius": 18, "fill": "#fdfaf4", "stroke": frame_col, "strokeWidth": 1.5,
                                "opacity": 90, "name": "card_text_backdrop",
                            },
                        })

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
                if nid is not None and nlow.startswith(("bg_art", "bg_panel", "bg_corner", "card_text_backdrop", "header_logo_strip", "logo", "qr_")):
                    locked_ids.add(int(nid))
                    if nlow == "bg_art":
                        bg_ids.insert(0, int(nid))
                    elif nlow.startswith(("bg_art", "bg_panel", "bg_corner", "card_text_backdrop")):
                        bg_ids.append(int(nid))
                    elif nlow.startswith("qr_pad_"):
                        front_pad_ids.append(int(nid))
                    elif nlow.startswith(("logo", "qr_")):
                        front_logo_qr_ids.append(int(nid))

            def _batch_created_id(bres: dict[str, Any]) -> int | None:
                created = bres.get("created") or []
                if created and created[0] is not None:
                    return int(created[0])
                r0 = (bres.get("results") or [{}])[0]
                if isinstance(r0, dict):
                    if r0.get("id") is not None:
                        return int(r0["id"])
                    ids = r0.get("ids") or []
                    if ids and ids[0] is not None:
                        return int(ids[0])
                return None

            async def _enforce_z_order() -> None:
                # Push any dynamic backdrop/panel/scrim/card shapes behind text first
                try:
                    cur_info = await vc.inspect()
                    dyn_bg_ids: list[int] = []
                    for n in _flatten_nodes(cur_info):
                        nid = n.get("id")
                        if nid is None or int(nid) in bg_ids:
                            continue
                        nlow = str(n.get("name") or "").lower()
                        if n.get("kind") != "Type" and nlow.startswith(("panel_", "card_", "scrim_", "fade_", "bg_panel", "bg_card", "bg_scrim", "band_")):
                            dyn_bg_ids.append(int(nid))
                    if dyn_bg_ids:
                        await vc.command("object.arrange.sendToBack", ids=dyn_bg_ids)
                except VectorCraftError:
                    pass
                if len(bg_ids) > 1:
                    await vc.command("object.arrange.sendToBack", ids=bg_ids[1:])
                if bg_ids:
                    await vc.command("object.arrange.sendToBack", ids=bg_ids[:1])
                if front_pad_ids:
                    await vc.command("object.arrange.bringToFront", ids=front_pad_ids)
                if front_logo_qr_ids:
                    await vc.command("object.arrange.bringToFront", ids=front_logo_qr_ids)

            # ---- 3.7 Slim DESIGNER loop --------------------------------------------------------
            macro_ids: dict[str, list[int]] = {}
            zone_cursors: dict[str, float] = {}
            zone_placed_ids: dict[str, list[int]] = {}
            safe_b = canvas.safe_box
            bg_pil_rgb: Image.Image | None = None
            if bg_path is not None and bg_path.exists():
                try:
                    bg_pil_rgb = Image.open(bg_path).convert("RGB")
                except OSError:
                    bg_pil_rgb = None

            async def _run_macro(macro_key: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
                old = macro_ids.get(macro_key) or []
                if old:
                    try:
                        await vc.batch([{"id": "edit.clear", "params": {"ids": old}}], atomic=False)
                    except VectorCraftError:
                        pass
                res = await vc.batch(steps, atomic=True)
                new_ids: list[int] = []
                for r in (res.get("results") or []):
                    if isinstance(r, dict):
                        if r.get("id") is not None:
                            new_ids.append(int(r["id"]))
                        for rid in (r.get("ids") or []):
                            new_ids.append(int(rid))
                macro_ids[macro_key] = new_ids
                max_bottom = 0.0
                for st in steps:
                    p = st.get("params") or {}
                    if "y" in p:
                        bh = float((p.get("area") or {}).get("height") or p.get("height") or p.get("size") or 0.0)
                        max_bottom = max(max_bottom, float(p["y"]) + bh)
                if max_bottom > 0.0:
                    res["next_y"] = round(max_bottom + 16.0, 1)
                return res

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
                    cmd_name = str(args.get("command") or "")
                    if cmd_name == "text.create":
                        return ToolResult(json.dumps({
                            "error": "Raw text.create in vc_command is disabled to prevent coordinate overlaps. Use place_in_zone instead."
                        }))
                    if cmd_name == "object.move" and "solver_score" in layout_plan:
                        z_ids = {zid for zids in zone_placed_ids.values() for zid in zids}
                        req_ids = set(int(i) for i in ((args.get("params") or {}).get("ids") or []) if str(i).isdigit())
                        if z_ids & req_ids:
                            return ToolResult(json.dumps({
                                "error": "object.move on zone-placed text is disabled; zone_solver computes all text positions. Use text.setStyle for styling or re-call place_in_zone(zone=...)."
                            }))
                    if cmd_name == "text.setStyle" and "solver_score" in layout_plan:
                        p_obj = args.get("params") or {}
                        z_ids = {zid for zids in zone_placed_ids.values() for zid in zids}
                        req_ids = set(int(i) for i in (p_obj.get("ids") or []) if str(i).isdigit())
                        if (z_ids & req_ids) and ("size" in p_obj or "leading" in p_obj):
                            return ToolResult(json.dumps({
                                "error": "Changing size/leading via text.setStyle on zone-placed text is disabled to prevent overlaps; use text.setStyle only for color/tracking, or re-call place_in_zone(zone=...)."
                            }))
                    try:
                        res = await vc.command(str(args["command"]), **(args.get("params") or {}))
                        return ToolResult(json.dumps(res, ensure_ascii=False))
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "vc_batch":
                    steps_in = list(args.get("steps") or [])
                    if any(isinstance(s, dict) and s.get("id") == "text.create" for s in steps_in):
                        return ToolResult(json.dumps({
                            "error": "Raw text.create in vc_batch is disabled to prevent coordinate overlaps. Use place_in_zone instead."
                        }))
                    if "solver_score" in layout_plan:
                        z_ids = {zid for zids in zone_placed_ids.values() for zid in zids}
                        for s in steps_in:
                            if isinstance(s, dict) and s.get("id") == "object.move":
                                req_ids = set(int(i) for i in ((s.get("params") or {}).get("ids") or []) if str(i).isdigit())
                                if z_ids & req_ids:
                                    return ToolResult(json.dumps({
                                        "error": "object.move on zone-placed text is disabled; zone_solver computes all text positions. Use text.setStyle for styling or re-call place_in_zone(zone=...)."
                                    }))
                            if isinstance(s, dict) and s.get("id") == "text.setStyle":
                                p_obj = s.get("params") or {}
                                req_ids = set(int(i) for i in (p_obj.get("ids") or []) if str(i).isdigit())
                                if (z_ids & req_ids) and ("size" in p_obj or "leading" in p_obj):
                                    return ToolResult(json.dumps({
                                        "error": "Changing size/leading via text.setStyle on zone-placed text is disabled to prevent overlaps; use text.setStyle only for color/tracking, or re-call place_in_zone(zone=...)."
                                    }))
                    try:
                        res = await vc.batch(steps_in, atomic=bool(args.get("atomic", True)))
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
                if tool_name == "build_list_with_markers":
                    try:
                        steps = build_list_with_markers_steps(
                            x=float(args["x"]), y=float(args["y"]), width=float(args["width"]),
                            items=list(args["items"]), font=str(args.get("font", "Barlow")),
                            style=str(args.get("style", "Regular")), size=float(args.get("size", 36.0)),
                            text_color=str(args.get("text_color", "#1e2842")), accent_color=str(args.get("accent_color", "#c25a33")),
                            marker_kind=str(args.get("marker_kind", "dot")), icon_paths=args.get("icon_paths"),
                            heading=args.get("heading"), card_fill=args.get("card_fill"), item_gap=float(args.get("item_gap", 56.0)),
                        )
                        return ToolResult(json.dumps(await _run_macro("list", steps), ensure_ascii=False)[:4000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "build_action_bar":
                    try:
                        steps = build_action_bar_steps(
                            x=float(args["x"]), y=float(args["y"]), width=float(args["width"]),
                            primary_text=str(args["primary_text"]), secondary_texts=args.get("secondary_texts"),
                            font=str(args.get("font", "Barlow")), primary_size=float(args.get("primary_size", 50.0)),
                            bar_color=str(args.get("bar_color", "#c25a33")), bar_text_color=str(args.get("bar_text_color", "#ffffff")),
                            secondary_color=str(args.get("secondary_color", "#1e2842")),
                        )
                        return ToolResult(json.dumps(await _run_macro("action", steps), ensure_ascii=False)[:4000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "build_fact_strip":
                    try:
                        facts = [(str(f.get("label", "")), str(f.get("value", ""))) for f in (args.get("facts") or [])]
                        steps = build_fact_strip_steps(
                            x=float(args["x"]), y=float(args["y"]), width=float(args["width"]),
                            facts=facts, font=str(args.get("font", "Barlow")), size=float(args.get("size", 40.0)),
                            label_color=str(args.get("label_color", "#c25a33")), value_color=str(args.get("value_color", "#1e2842")),
                        )
                        return ToolResult(json.dumps(await _run_macro("facts", steps), ensure_ascii=False)[:4000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "build_byline":
                    try:
                        steps = build_byline_steps(
                            x=float(args["x"]), y=float(args["y"]), width=float(args["width"]),
                            text=str(args["text"]), font=str(args.get("font", "Barlow")),
                            size=float(args.get("size", 26.0)), color=str(args.get("color", "#1e2842")),
                            rule_color=args.get("rule_color"),
                        )
                        return ToolResult(json.dumps(await _run_macro("byline", steps), ensure_ascii=False)[:4000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "build_speaker_card":
                    try:
                        steps = build_speaker_card_steps(
                            x=float(args["x"]), y=float(args["y"]), width=float(args["width"]),
                            name=str(args["name"]), role=str(args.get("role", "")),
                            font=str(args.get("font", "Barlow")),
                            name_size=float(args.get("name_size", 44.0)), role_size=float(args.get("role_size", 28.0)),
                            name_color=str(args.get("name_color", "#1e2842")),
                            role_color=str(args.get("role_color", "#c25a33")),
                            rule_color=str(args.get("rule_color", "#c25a33")),
                            align=str(args.get("align", "left")),
                        )
                        mkey = f"speaker_card_{args.get('card_id', '0')}"
                        return ToolResult(json.dumps(await _run_macro(mkey, steps), ensure_ascii=False)[:4000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "build_date_strip":
                    try:
                        steps = build_date_strip_steps(
                            x=float(args["x"]), y=float(args["y"]), width=float(args["width"]),
                            date_text=str(args.get("date_text", "")),
                            time_text=str(args.get("time_text", "")),
                            venue_text=str(args.get("venue_text", "")),
                            font=str(args.get("font", "Barlow")),
                            date_size=float(args.get("date_size", 42.0)),
                            venue_size=float(args.get("venue_size", 28.0)),
                            text_color=str(args.get("text_color", "#1e2842")),
                            accent_color=str(args.get("accent_color", "#c25a33")),
                            align=str(args.get("align", "left")),
                        )
                        return ToolResult(json.dumps(await _run_macro("date_strip", steps), ensure_ascii=False)[:4000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "build_eyebrow":
                    try:
                        steps = build_eyebrow_steps(
                            x=float(args["x"]), y=float(args["y"]), width=float(args["width"]),
                            text=str(args["text"]), font=str(args.get("font", "Barlow")),
                            size=float(args.get("size", 24.0)), color=str(args.get("color", "#c25a33")),
                            tracking=int(args.get("tracking", 240)), align=str(args.get("align", "left")),
                        )
                        return ToolResult(json.dumps(await _run_macro("eyebrow", steps), ensure_ascii=False)[:4000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "build_title_two_tone":
                    try:
                        steps = build_title_two_tone_steps(
                            x=float(args["x"]), y=float(args["y"]), width=float(args["width"]),
                            lines=[str(l) for l in (args.get("lines") or [])],
                            sizes=[float(s) for s in args["sizes"]] if args.get("sizes") else None,
                            colors=[str(c) for c in args["colors"]] if args.get("colors") else None,
                            font=str(args.get("font", "Barlow")),
                            style=str(args.get("style", "Black")),
                            italic=bool(args.get("italic", False)),
                            leading_ratio=float(args.get("leading_ratio", 0.98)),
                            align=str(args.get("align", "left")),
                            base_color=str(args.get("base_color", "#1e2842")),
                            accent_color=str(args.get("accent_color", "#c25a33")),
                        )
                        return ToolResult(json.dumps(await _run_macro("title", steps), ensure_ascii=False)[:4000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "place_in_zone":
                    zname = str(args.get("zone") or "")
                    zmap = (layout_plan.get("zones") or {}) if isinstance(layout_plan, dict) else {}
                    z = zmap.get(zname)
                    if not isinstance(z, dict):
                        return ToolResult(json.dumps({"error": f"Unknown zone {zname!r}. Available: {list(zmap.keys())}"}))
                    z_canon = str(z.get("canonical_id") or zname)
                    if isinstance(z.get("text_rect_pt"), list) and len(z["text_rect_pt"]) == 4:
                        zx, zy, zw, zh = [float(v) for v in z["text_rect_pt"]]
                    else:
                        zx = max(safe_b.x, float(z.get("x", 5.0)) / 100.0 * canvas.width)
                        zy = max(safe_b.y, float(z.get("y", 10.0)) / 100.0 * canvas.height)
                        zw = min(safe_b.right - zx, float(z.get("w", 80.0)) / 100.0 * canvas.width)
                        zh = min(safe_b.bottom - zy, float(z.get("h", 20.0)) / 100.0 * canvas.height)
                    raw_items = [it for it in list(args.get("items") or []) if str(it.get("text") or "").strip()]
                    cols = max(1, min(2, int(args.get("columns", 1))))
                    gutter = 28.0 if cols == 2 else 0.0
                    col_w = (zw - gutter) / cols
                    z_align = str(args.get("align") or z.get("align") or "left").lower()
                    just = "center" if z_align in ("center", "centre") else ("right" if z_align == "right" else "left")
                    max_allowed_y = min(zy + zh + 36.0, safe_b.bottom)
                    old_z_ids = zone_placed_ids.get(z_canon) or []
                    if old_z_ids:
                        for oid in old_z_ids:
                            try:
                                await vc.command("edit.clear", ids=[oid])
                            except VectorCraftError:
                                pass
                        zone_placed_ids[z_canon] = []
                        for ck in ([f"{z_canon}__c{c}" for c in range(cols)] if cols == 2 else [z_canon]):
                            zone_cursors[ck] = zy
                    saved_cursors = {
                        ck: zone_cursors.get(ck, zy)
                        for ck in ([f"{z_canon}__c{c}" for c in range(cols)] if cols == 2 else [z_canon])
                    }
                    created_ids: list[int] = []
                    created_bounds: list[dict[str, Any]] = []
                    last_overflow: dict[str, Any] | None = None
                    try:
                        used_scale = 1.0
                        for scale in (1.0, 0.85, 0.72, 0.60):
                            for ck, cv in saved_cursors.items():
                                zone_cursors[ck] = cv
                            created_ids = []
                            created_bounds = []
                            overflowed = False
                            for idx_it, it in enumerate(raw_items):
                                txt = str(it.get("text") or "").strip()
                                col_idx = max(0, min(cols - 1, int(it.get("column", 0))))
                                ckey = f"{z_canon}__c{col_idx}" if cols == 2 else z_canon
                                cur_y = zone_cursors.get(ckey, zy)
                                col_x = zx + col_idx * (col_w + gutter)
                                base_sz = float(it.get("size") or 32.0)
                                sz = max(22.0, round(base_sz * scale, 1))
                                font = str(it.get("font") or "Barlow")
                                style = str(it.get("style") or "Regular")
                                color = str(it.get("color") or "#1e2842")
                                accent_col = resolve_color(brand, (concept.palette_hexes[2] if len(concept.palette_hexes) > 2 else brand.palette.get("accent", "#b45309")))
                                is_bullet = bool(it.get("bullet")) or (z_canon == "zone_list" and len(raw_items) >= 2 and z_align == "left")
                                badge_kind = str(it.get("badge") or "").lower()
                                if not badge_kind and z_canon == "zone_action" and idx_it == 0 and sz >= 30.0:
                                    badge_kind = "pill"
                                pad_x = 26.0 if badge_kind == "pill" else (16.0 if badge_kind == "bar" else 0.0)
                                pad_y = 10.0 if badge_kind == "pill" else (7.0 if badge_kind == "bar" else 0.0)
                                text_x = col_x + (30.0 if is_bullet else 0.0) + pad_x
                                text_w = max(120.0, col_w - (30.0 if is_bullet else 0.0) - 2.0 * pad_x)
                                text_color = color
                                if badge_kind in ("bar", "pill"):
                                    try:
                                        acc_lum = pixels.rel_luminance(pixels.hex_rgb(accent_col))
                                        dark_ink_lum = pixels.rel_luminance((15, 23, 42))
                                        text_color = "#0f172a" if pixels.contrast_ratio(acc_lum, dark_ink_lum) >= pixels.contrast_ratio(acc_lum, 1.0) else "#ffffff"
                                    except ValueError:
                                        text_color = "#ffffff"
                                # Auto-darken mid-tone/pastel colors (e.g. mint on cream) ONLY — never overwrite explicit white (#ffffff)
                                if badge_kind not in ("bar", "pill") and sz < 28.0 and concept.ground_tone != "dark" and text_color.startswith("#") and len(text_color) == 7:
                                    r_c, g_c, b_c = pixels.hex_rgb(text_color)
                                    lum_c = (0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c) / 255.0
                                    if 0.14 < lum_c < 0.88:
                                        text_color = "#1e2842"
                                ret = await vc.command(
                                    "text.create",
                                    x=round(text_x, 1), y=round(cur_y, 1), text=txt,
                                    font=font, style=style, size=sz, color=text_color, justify=just,
                                    area={"width": round(text_w, 1), "height": round(max(28.0, sz * 1.25), 1), "fit": "autoHeight"},
                                )
                                b = ret.get("bounds") or {}
                                nid = ret.get("id")
                                if nid is not None:
                                    created_ids.append(int(nid))
                                if it.get("tracking") is not None and nid is not None:
                                    await vc.command("text.setStyle", ids=[int(nid)], tracking=int(it["tracking"]))
                                bh = float(b.get("height") or (sz * 1.25))
                                by = float(b.get("y") or cur_y)
                                bx = float(b.get("x") or text_x)
                                bw = float(b.get("width") or text_w)
                                pad_v = 12.0 if badge_kind in ("bar", "pill") else 0.0
                                if by + bh + pad_v > max_allowed_y:
                                    for cid in created_ids:
                                        try:
                                            await vc.command("edit.clear", ids=[cid])
                                        except VectorCraftError:
                                            pass
                                    last_overflow = {
                                        "overflow": True,
                                        "zone": zname,
                                        "needed_height": round(by + bh - zy, 1),
                                        "free_height": round(max_allowed_y - cur_y, 1),
                                        "hint": "Reduce font size or split/shorten text to fit zone.",
                                    }
                                    overflowed = True
                                    break
                                if is_bullet:
                                    dot_sz = max(10.0, min(16.0, round(sz * 0.42, 1)))
                                    dot_y = round(by + max(4.0, sz * 0.34), 1)
                                    dres = await vc.batch([{
                                        "id": "draw_shape",
                                        "params": {
                                            "shape": "ellipse", "x": round(col_x + 2.0, 1), "y": dot_y,
                                            "width": dot_sz, "height": dot_sz, "fill": accent_col, "stroke": "none",
                                            "name": f"bullet_{z_canon}_{idx_it}",
                                        },
                                    }])
                                    d_cid = _batch_created_id(dres)
                                    if d_cid is not None:
                                        created_ids.append(d_cid)
                                if badge_kind not in ("bar", "pill") and bg_pil_rgb is not None and nid is not None and text_color.startswith("#") and len(text_color) == 7:
                                    try:
                                        t_rgb = pixels.hex_rgb(text_color)
                                        t_lum = pixels.rel_luminance(t_rgb)
                                        check_dark_on_dark = (concept.ground_tone != "dark" and t_lum < 0.25)
                                        check_light_on_light = (concept.ground_tone == "dark" and t_lum > 0.70)
                                        if check_dark_on_dark or check_light_on_light:
                                            sx = bg_pil_rgb.width / float(canvas.width)
                                            sy = bg_pil_rgb.height / float(canvas.height)
                                            cx0 = max(0, int(bx * sx))
                                            cy0 = max(0, int(by * sy))
                                            cx1 = min(bg_pil_rgb.width, int((bx + bw) * sx + 0.999))
                                            cy1 = min(bg_pil_rgb.height, int((by + bh) * sy + 0.999))
                                            if cx1 > cx0 and cy1 > cy0:
                                                patch = np.asarray(bg_pil_rgb.crop((cx0, cy0, cx1, cy1)), dtype=np.float64)
                                                lums = pixels.lum_array(patch)
                                                worst_lum = float(np.percentile(lums, 10)) if check_dark_on_dark else float(np.percentile(lums, 90))
                                                req_cr = 4.5 if sz < 34.0 else 3.0
                                                if pixels.contrast_ratio(t_lum, worst_lum) < req_cr:
                                                    cpad_x, cpad_y = 14.0, 8.0
                                                    c_fill = "#fdfaf4" if check_dark_on_dark else "#0b1120"
                                                    c_x = max(safe_b.x - 10.0, round(bx - cpad_x, 1))
                                                    c_y = max(safe_b.y, round(by - cpad_y, 1))
                                                    c_w = min(safe_b.right + 10.0 - c_x, round(bw + 2 * cpad_x, 1))
                                                    c_h = round(bh + 2 * cpad_y, 1)
                                                    cres = await vc.batch([{
                                                        "id": "draw_shape",
                                                        "params": {
                                                            "shape": "rectangle", "x": c_x, "y": c_y,
                                                            "width": c_w, "height": c_h,
                                                            "radius": 12, "fill": c_fill, "stroke": "none",
                                                            "opacity": 82, "name": f"card_auto_{z_canon}_{idx_it}",
                                                        },
                                                    }])
                                                    c_cid = _batch_created_id(cres)
                                                    if c_cid is not None:
                                                        created_ids.append(c_cid)
                                                    await vc.command("object.arrange.bringToFront", ids=[int(nid)])
                                    except (ValueError, VectorCraftError):
                                        pass
                                if badge_kind in ("bar", "pill") and nid is not None:
                                    rad = round((bh + 2 * pad_y) * 0.5, 1) if badge_kind == "pill" else 4.0
                                    px = max(safe_b.x, round(bx - pad_x, 1))
                                    pw = min(safe_b.right - px, round(bw + 2 * pad_x, 1))
                                    bres = await vc.batch([{
                                        "id": "draw_shape",
                                        "params": {
                                            "shape": "rectangle", "x": px, "y": round(by - pad_y, 1),
                                            "width": pw, "height": round(bh + 2 * pad_y, 1),
                                            "radius": rad, "fill": accent_col, "stroke": "none",
                                            "name": f"badge_{z_canon}_{idx_it}",
                                        },
                                    }])
                                    b_cid = _batch_created_id(bres)
                                    if b_cid is not None:
                                        created_ids.append(b_cid)
                                    await vc.command("object.arrange.bringToFront", ids=[int(nid)])
                                if z_canon.startswith("zone_speaker_") and idx_it == len(raw_items) - 1 and getattr(concept, "decoration_budget", 2) >= 3:
                                    rule_x = round(bx + (bw - 84.0) * 0.5, 1) if just == "center" else round(bx, 1)
                                    rres = await vc.batch([{
                                        "id": "draw_shape",
                                        "params": {
                                            "shape": "rectangle", "x": rule_x, "y": round(by + bh + 10.0, 1),
                                            "width": 84.0, "height": 3.5, "radius": 2, "fill": accent_col, "stroke": "none",
                                            "name": f"rule_{z_canon}",
                                        },
                                    }])
                                    r_cid = _batch_created_id(rres)
                                    if r_cid is not None:
                                        created_ids.append(r_cid)
                                raw_gap = float(it.get("gap_after") if it.get("gap_after") is not None else max(16.0, 0.45 * sz))
                                next_sz = 0.0
                                if idx_it + 1 < len(raw_items):
                                    nb = float(raw_items[idx_it + 1].get("size") or 32.0)
                                    next_sz = max(22.0, round(nb * scale, 1)) if scale < 1.0 else nb
                                gap = max(round(raw_gap * scale, 1) if scale < 1.0 else raw_gap, round(0.45 * sz, 1), round(0.32 * next_sz, 1), round(0.28 * bh, 1), 20.0) + ((2.0 * pad_y + 8.0) if badge_kind in ("bar", "pill") else 0.0)
                                zone_cursors[ckey] = round(by + bh + gap, 1)
                                created_bounds.append(b)
                            if not overflowed:
                                used_scale = scale
                                break
                        else:
                            for ck, cv in saved_cursors.items():
                                zone_cursors[ck] = cv
                            return ToolResult(json.dumps(last_overflow or {"overflow": True, "zone": z_canon}))
                        zone_placed_ids[z_canon] = list(created_ids)
                        resp_obj: dict[str, Any] = {
                            "ok": True,
                            "zone": z_canon,
                            "ids": created_ids,
                            "bounds": created_bounds,
                            "next_y": zone_cursors.get(z_canon if cols == 1 else f"{z_canon}__c0", zy),
                        }
                        if used_scale < 1.0:
                            resp_obj["auto_scaled"] = used_scale
                        return ToolResult(json.dumps(resp_obj))
                    except VectorCraftError as e:
                        if created_ids:
                            try:
                                await vc.command("edit.clear", ids=created_ids)
                            except VectorCraftError:
                                pass
                        return ToolResult(json.dumps({"error": str(e)}))
                if tool_name == "stack_text":
                    try:
                        steps = build_stack_text_steps(
                            x=float(args["x"]), y=float(args["y"]), width=float(args["width"]),
                            items=list(args.get("items") or []),
                            align=str(args.get("align", "left")),
                            default_gap=float(args.get("default_gap", 14.0)),
                        )
                        mkey = f"stack_{args.get('stack_id', '0')}"
                        return ToolResult(json.dumps(await _run_macro(mkey, steps), ensure_ascii=False)[:4000])
                    except VectorCraftError as e:
                        return ToolResult(json.dumps({"error": str(e)}))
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
                        is_keyed_logo=is_white_keyed,
                    )
                    matte_boxes = [
                        {"x": _box_of(n).x, "y": _box_of(n).y, "w": _box_of(n).w, "h": _box_of(n).h, "name": str(n.get("name") or "")}
                        for n in _flatten_nodes(info)
                        if n.get("visible") is not False and n.get("kind") in ("Image", "PlacedImage", "Raster")
                        and _box_of(n) is not None and not str(n.get("name") or "").lower().startswith(("bg_art", "logo", "qr_"))
                    ]
                    cr_res = evaluate_content_role_checks(info, brief, canvas, photo_preps=photo_preps, matte_boxes=matte_boxes)
                    last_checks.setdefault("design_checks", {})["content_roles"] = cr_res["checks"]
                    last_checks["style_variety_count"] = cr_res.get("style_variety_count", 0)
                    if not cr_res["passed"]:
                        last_checks.setdefault("design_errors", []).extend(cr_res["failures"])
                        last_checks["design_score"] = int(last_checks.get("design_score", 0)) + len(cr_res["failures"])
                    req_portraits = [k for k, v in ready_assets.items() if v.get("kind") in ("photo", "headshot", "generated_hero")]
                    if req_portraits:
                        placed_imgs = [n for n in _flatten_nodes(info) if n.get("kind") in ("Image", "PlacedItem", "Raster") and not str(n.get("name") or "").lower().startswith(("bg_art", "logo", "qr_"))]
                        if not placed_imgs:
                            last_checks.setdefault("errors", []).append(f"supplied speaker/hero image missing from canvas: place ready_assets[{req_portraits[0]!r}]['path'] with file.place")
                            last_checks["passed"] = False
                    stale = _check_stale_measurements(info, pre_measured)
                    if stale:
                        last_checks["stale_measurements"] = stale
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
                    tool_checks = dict(last_checks)
                    tool_checks["passed"] = bool(last_checks.get("passed")) and int(last_checks.get("design_score", 0)) == 0
                    return ToolResult(json.dumps(tool_checks, ensure_ascii=False, indent=1), images=[png_path])
                return ToolResult(json.dumps({"error": f"unknown tool {tool_name!r}"}))

            _typo_recipes: dict[str, Any] = {}
            try:
                from poster_agent.design_priors import load_priors as _lp_load, role_size_table as _rst
                _pr = _lp_load()
                _ts_raw = _pr.get("type_scale") or {}
                _rs_pt = _rst(canvas.width, priors=_pr)
                for _rk, _rng in _rs_pt.items():
                    _meta = _ts_raw.get(_rk if _rk != "body" else "description") or {}
                    _typo_recipes[_rk] = {
                        "pt_min_pref_max": list(_rng),
                        "case": ((_meta.get("case") or {}).get("top")),
                        "weight": ((_meta.get("weight") or {}).get("top")),
                        "align": ((_meta.get("align") or {}).get("top")),
                        "chars_per_line_med": ((_meta.get("chars_per_line") or {}).get("median")),
                    }
            except Exception:
                pass
            brief_payload = {
                "canvas": canvas_info,
                "brand": brand_info,
                "brief": brief.model_dump(exclude_none=True, exclude_defaults=True),
                "content_roles": content_roles,
                "typography_recipes": _typo_recipes,
                "concept": concept_dict,
                "layout_plan": layout_plan,
                "genre_skill": matched_skill,
                "subject_box": (bg_art_map or {}).get("subject_box"),
                "calm_rectangles": (bg_art_map or {}).get("calm_rectangles_lowest_cost_for_each_size"),
                "locked_ids": sorted(locked_ids),
                "fonts_available": fonts_available,
                "pre_measured": pre_measured,
                "assets": ready_assets,
                "icons": _suggested_icons(brief),
                "instruction": "bg_art, logo, and QR are already placed and locked. Place ALL text using `place_in_zone` for each solved zone in `layout_plan.zones` (e.g. `zone_identity`, `zone_speaker_1`, `zone_speaker_2`, `zone_about`, `zone_list`, `zone_facts`, `zone_action`) — pass ALL items for a zone in a single `place_in_zone` call (never put `text.create` in `vc_batch`). For speaker portraits, place the asset into `photo_rect_pt` via `vc_batch` `file.place`, and place their full verbatim name & role via `place_in_zone(zone='zone_speaker_1')`. Use `vc_batch` for shapes/cards/icons/styling, sizing any CTA pill tightly around the `bounds` returned by `place_in_zone` (`[b.x-18, b.y-10, b.w+36, b.h+20]`).",
            }
            init_images = [bg_path] if bg_path else None
            _macro_names = {
                "build_title_two_tone", "build_eyebrow", "build_speaker_card",
                "build_date_strip", "build_list_with_markers", "build_action_bar",
                "build_fact_strip", "build_byline", "stack_text",
                "measure_text", "fit_text",
            }
            base_tools = [
                t for t in TOOLS
                if not ("solver_score" in layout_plan and (t.get("function") or {}).get("name") in _macro_names)
            ]
            v2_tools = base_tools + [
                {"type": "function", "function": {"name": "place_in_zone", "description": "Place styled text items inside a solved layout_plan zone using its automatic y cursor (no raw x/y). Supports badge ('bar' for highlighted tagline/subtitle strip, 'pill' for CTA pill) and bullet (accent dot for list items). Automatically adds bullet dots on zone_list, CTA pill on zone_action, and accent rule under speaker zones.", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}, "columns": {"type": "integer"}, "align": {"type": "string"}, "items": {"type": "array", "items": {"type": "object", "properties": {"text": {"type": "string"}, "font": {"type": "string"}, "style": {"type": "string"}, "size": {"type": "number"}, "color": {"type": "string"}, "tracking": {"type": "integer"}, "gap_after": {"type": "number"}, "column": {"type": "integer"}, "badge": {"type": "string", "enum": ["none", "bar", "pill"]}, "bullet": {"type": "boolean"}}, "required": ["text"]}}}, "required": ["zone", "items"]}}},
            ]
            final_text, counts = await llm.tool_loop(
                DESIGNER_SYSTEM_V2,
                json.dumps(brief_payload, ensure_ascii=False),
                v2_tools,
                handle_tool,
                images=init_images,
                max_turns=max_turns,
                temperature=0.2,
                reasoning_effort="low" if getattr(llm, "provider_name", "") == "nvidia" else "none",
                log_path=run_dir / "agent.log",
                stop_on_pass=True,
                deadline_monotonic=(t_run0 + time_cap_s) if time_cap_s is not None else None,
                soft_deadline_monotonic=(t_run0 + 0.70 * time_cap_s) if time_cap_s is not None else None,
                mutating_tools={"vc_batch", "vc_command", "vc_draw_shape", "vc_draw_path", "vc_apply_effect", "place_in_zone"},
                forced_checkpoint_tool="check_and_preview",
            )
            time_cap_hit = bool(getattr(llm, "time_cap_hit", False)) or (time_cap_s is not None and (time.monotonic() - t_run0) >= time_cap_s)
            if time_cap_hit or not snapshots:
                await handle_tool("check_and_preview", {})

            if snapshots:
                best = min(
                    snapshots,
                    key=lambda s: (
                        10 * sum(e.count("'") // 2 for e in s["errors"] if "missing from SVG" in e)
                        + (30 if any("empty dead space" in e for e in s["errors"]) else 0),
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
                is_keyed_logo=is_white_keyed,
            )
            matte_boxes_final = [
                {"x": _box_of(n).x, "y": _box_of(n).y, "w": _box_of(n).w, "h": _box_of(n).h, "name": str(n.get("name") or "")}
                for n in _flatten_nodes(info)
                if n.get("visible") is not False and n.get("kind") in ("Image", "PlacedImage", "Raster")
                and _box_of(n) is not None and not str(n.get("name") or "").lower().startswith(("bg_art", "logo", "qr_"))
            ]
            cr_final = evaluate_content_role_checks(info, brief, canvas, photo_preps=photo_preps, matte_boxes=matte_boxes_final)
            last_checks.setdefault("design_checks", {})["content_roles"] = cr_final["checks"]
            last_checks["style_variety_count"] = cr_final.get("style_variety_count", 0)
            if not cr_final["passed"]:
                last_checks.setdefault("design_errors", []).extend(cr_final["failures"])
                last_checks["design_score"] = int(last_checks.get("design_score", 0)) + len(cr_final["failures"])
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
        if photo_selection_warnings:
            last_checks.setdefault("warnings", []).extend(photo_selection_warnings)
        # Stage 0 / 4.6: record corpus logo manifest, style-conformance, and novelty checks
        _logo_manifest: dict[str, Any] = {}
        _style_conf: dict[str, Any] = {}
        _novelty: dict[str, Any] = {}
        try:
            from poster_agent.design_priors import (
                build_logo_manifest as _build_logo_manifest,
                check_novelty as _check_novelty,
                check_style_conformance as _check_style_conf,
            )
            _g = (concept_dict or {}).get("genre") or "other"
            _logo_manifest = _build_logo_manifest(
                canvas_w=canvas.width,
                canvas_h=canvas.height,
                bg_luminance=0.15 if (concept_dict or {}).get("ground_tone") == "dark" else 0.85,
                genre=_g,
            )
            if png_path.exists():
                _style_conf = _check_style_conf(png_path, _g)
                _novelty = _check_novelty(png_path)
        except Exception as _dp_exc:
            notes.append(f"design_priors check skipped: {_dp_exc}")
        report = {
            "mode": "freehand_v2",
            "model": llm.name,
            "concept": concept_dict,
            "logo_manifest": _logo_manifest,
            "style_conformance": _style_conf,
            "novelty": _novelty,
            "photo_selection": photo_selection_status,
            "photo_preps": photo_preps,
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
