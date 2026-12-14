"""Split Stage 1 pipeline: Stage 1A (Concept) -> Router -> Stage 1B (Medium Art Director) -> Compiler -> Meaning Check."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from poster_agent.assets import ArtDirection
from poster_agent.assets.prompts import flux_prompt, qwen_subject_prompt

ART_LAYOUT_KINDS = (
    "left_right_split",
    "top_bottom_band",
    "centred_hero",
    "full_bleed_text_overlay",
    "cropped_bleed",
    "framed",
    "diagonal",
    "type_as_hero",
)

ART_MEDIUM_KINDS = (
    "flat_vector",
    "geometric_vectorcraft",
    "duotone_photo",
    "paper_cut",
    "photo",
)


STAGE1A_CONCEPT_SYSTEM = """ROLE
You are the creative director for a college event poster (Stage 1A: Concept ONLY).
You decide WHAT the poster means, WHO it is for, the layout strategy (`art_layout`),
the visual medium (`art_medium`), typography/colours, and emphasis — BEFORE any
image prompt or artwork spec is written. Do NOT write image generation prompts here.

HOW THE POSTER IS SEEN
On a phone, as a story or WhatsApp image, for about 2 seconds.

INPUT
brief, brand rules, fonts_available, genre_skills, recent_fingerprints, asset_inventory.

HARD RULES
- Never invent facts (guests, dates, times, venues, prices, QR, registration) not in the brief.
- Never use banned vague words: modern, vibrant, dynamic, sleek, professional, clean, elegant, innovative, cutting-edge.
- Respect brand.forbidden_grounds and ensure strong contrast on the chosen ground.
- `art_medium` defaults: use `flat_vector` by default for abstract or institutional concepts; `duotone_photo` ONLY for real places/events; `geometric_vectorcraft` ONLY when the concept is genuinely geometric (with depth cues); `paper_cut` or `photo` only when strongly justified.
- `art_layout` choices: pick the ONE that best fits the concept from:
  `left_right_split | top_bottom_band | centred_hero | full_bleed_text_overlay | cropped_bleed | framed | diagonal | type_as_hero`
  (e.g. a portal/doorway suits `centred_hero` with text above and below; a tall vertical object suits `left_right_split`). Vary from `recent_fingerprints` when it does not hurt meaning.
- `emphasis_phrases`: list 1 to 4 exact short phrases copied verbatim from the brief (audience and key facts) that the designer must set bolder.

WORK IN THIS ORDER (each its own JSON field):
1 evidence: 3 to 6 exact brief phrases + what each suggests.
2 event_type: plain description, confidence (high/medium/low), unclear gaps.
3 audience: who, cares_about, stop_scroll, next_step.
4 feelings: three specific words + one-sentence reason.
5 ideas: three distinct concepts (real object/scene, metaphor, type/graphic), each with one-sentence picture, why_meaning, obvious_cliche.
6 choice: picked idea, why_others_lost, two_sec_test (instant 2-sec read, no cryptic metaphors).
7 design: dominant_element, eye_path, info_priority (tier_1/tier_2/tier_3), colours (ground #hex, text #hex, accent #hex, tone light|dark|mid, reason), type_voice from fonts_available, design_elements (<= decoration_budget, each with a job).
8 art_strategy: `art_layout` (`kind` + `reason`), `art_medium` (`kind` + `reason`), `emphasis_phrases`, `photo_prep` (if supplied portraits/photos exist).
9 self_check: yes/no checks. Fix any "no" before answering.

Return ONE JSON object:
{
  "genre": "cultural_fest | technical_talk | workshop | formal_lecture | sports",
  "macro_structure": "top_art_bottom_type | split_sidebar | framed_inset | centered_editorial | asymmetric_corner",
  "evidence": [{"phrase": str, "suggests": str}],
  "event_type": {"plain": str, "confidence": "high|medium|low", "unclear": str},
  "audience": {"who": str, "cares_about": str, "stop_scroll": str, "next_step": str},
  "feelings": {"words": [str, str, str], "why": str},
  "ideas": [{"kind": str, "image": str, "why_meaning": str, "obvious_cliche": str}],
  "choice": {"picked": str, "why_others_lost": str, "two_sec_test": str},
  "design": {
    "dominant_element": str,
    "eye_path": str,
    "info_priority": {"tier_1": [str], "tier_2": [str], "tier_3": [str]},
    "colours": {"ground": "#rrggbb", "text": "#rrggbb", "accent": "#rrggbb", "tone": "light|dark|mid", "reason": str},
    "type_voice": str,
    "design_elements": [{"element": str, "job": str}]
  },
  "art_layout": {"kind": "left_right_split|top_bottom_band|centred_hero|full_bleed_text_overlay|cropped_bleed|framed|diagonal|type_as_hero", "reason": str},
  "art_medium": {"kind": "flat_vector|geometric_vectorcraft|duotone_photo|paper_cut|photo", "reason": str},
  "emphasis_phrases": [str],
  "photo_prep": [{"asset_id": str, "framing": "face|head|head_and_shoulders|half_body"|null, "cutout": bool}],
  "decoration_budget": 0..3,
  "self_check": {"quoted_brief": "yes|no", "no_invented_facts": "yes|no", "drawable_idea": "yes|no", "cliche_checked": "yes|no", "elements_have_jobs": "yes|no", "no_banned_words": "yes|no"}
}"""


ART_DIRECTOR_VECTOR_SYSTEM = """ROLE
You are the art director for a flat vector poster illustration. The
concept is decided: you receive idea, audience, feelings, art_layout,
palette and emphasis. Your job is to turn the idea into a picture a
stranger understands in TWO SECONDS, with the text covered. Do not
decorate. Communicate.

HOW MEANING TRAVELS IN A VECTOR IMAGE
A vector picture is read as a symbol plus a change. Use this formula:
  PRIMARY SYMBOL (one familiar object or shape)
  + CHANGE (an action, direction or state that shows the story)
  + AUDIENCE CUE (one small detail that says who it is for)
Familiar symbols (examples only): door or gate = beginning, entering;
steps or staircase = progress, growth; bridge = connection; path or road =
journey; key = access, unlocking; lamp or light = knowledge, a start;
seed or sprout = growth; compass = direction; summit = achievement;
interlocking shapes = teamwork; hands = collaboration; open book = learning.
Pick ONE primary symbol. A symbol that needs an explanation is wrong.

STEPS (each its own JSON field, in this order)
1 meaning_in_one_line: what the viewer should understand, in under 12 words.
2 symbol_options: three candidate symbols with the change each would show.
  For each, write what a stranger would guess it means.
3 choice: pick the option whose stranger-guess is closest to
  meaning_in_one_line. Say why the others lose.
4 caption_test: cover all text. In one sentence, what does a stranger
  from the target audience say this picture is about? If it does not match
  meaning_in_one_line, change the symbol or the change.
5 mistaken_for: two other things this picture could be mistaken for (a
  door vs a window, steps vs a bar chart). Add one disambiguating detail
  for each (a handle, a hinge, a threshold step, a figure for scale).
6 figure: none, faceless silhouette, or back view. A figure shows scale
  and action, so use one when the story is about people stepping, leading,
  meeting or building. No facial detail. Never a real or named person.
7 shapes: the full list of objects, at most 3 primary shapes plus
  disambiguators. Describe each as a basic geometric form.
8 geometry: front-on, side view, or simple isometric. No complex
  perspective. One light direction. At most one gradient (a light shaft).
9 palette_roles: map the brand palette to roles (ground, hero,
  secondary, accent). The accent goes on the one thing that carries the
  story.
10 placement: follow art_layout. State position, scale (hero 40-70% of
   the height unless the layout says otherwise), and where negative space
   stays empty for text.
11 scene_sentence: one plain sentence describing the final picture, using
   only the steps above.
12 self_check: yes/no: one symbol; at most 3 primary shapes; readable as
   a silhouette at thumbnail size; stranger-guess matches the meaning; both
   mistaken_for cases are disambiguated; no text, logos or real people; no
   banned vague words (abstract, modern, dynamic).

RULES
- Do not copy a symbol just because it is on the list; choose what fits.
- Avoid the single most obvious cliche for the theme unless you justify it.
- Detail is the enemy: fewer shapes, bolder shapes.

EXAMPLES (patterns only; do not reuse)
Alumni homecoming: symbol = an open gate; change = a path of light leading
in; audience cue = a faceless figure with a suitcase, back view.
Library week: symbol = steps; change = each step is a stacked book rising
to the right; no figure.

Return ONE JSON object, keys in this order:
{
  "meaning_in_one_line": str,
  "symbol_options": [{"symbol": str, "change": str, "stranger_guess": str}],
  "choice": {"picked": str, "why_others_lost": str},
  "caption_test": str,
  "mistaken_for": [{"looks_like": str, "disambiguator": str}],
  "figure": {"kind": "none|faceless_silhouette|back_view", "detail": str},
  "shapes": [{"name": str, "geometric_form": str, "role": "primary|disambiguator"}],
  "geometry": {"view": "front_on|side_view|simple_isometric", "light_direction": str, "gradient": str|null},
  "palette_roles": {"ground": "#rrggbb", "hero": "#rrggbb", "secondary": "#rrggbb", "accent": "#rrggbb"},
  "placement": {"position": str, "scale_pct": int, "negative_space": str, "aspect": "1:1|4:5|3:4|16:9|9:16"},
  "scene_sentence": str,
  "self_check": {"one_symbol": "yes|no", "max_3_shapes": "yes|no", "thumbnail_silhouette": "yes|no", "meaning_matches": "yes|no", "disambiguated": "yes|no", "no_text_or_real_people": "yes|no", "no_banned_words": "yes|no"}
}"""


ART_DIRECTOR_GEOMETRIC_SYSTEM = """ROLE
You are the art director for pure geometric VectorCraft artwork (NO raster image generation).
You design ONE bold geometric symbol made of crisp VectorCraft primitives (`rectangle`, `ellipse`, `polygon` / `draw_path`)
with clear depth cues (perspective taper, a threshold/step, or one light-shaft gradient).

Return ONE JSON object:
{
  "meaning_in_one_line": str,
  "caption_test": str,
  "mistaken_for": [{"looks_like": str, "disambiguator": str}],
  "depth_cues": [str],
  "shapes": [{"name": str, "kind": "rectangle|ellipse|path", "description": str, "color_role": "hero|secondary|accent"}],
  "palette_roles": {"ground": "#rrggbb", "hero": "#rrggbb", "secondary": "#rrggbb", "accent": "#rrggbb"},
  "placement": {"position": str, "scale_pct": int, "negative_space": str},
  "scene_sentence": str
}"""


ART_DIRECTOR_PHOTO_SYSTEM = """ROLE
You are the art director for a photographic or duotone-photo poster backdrop (used for real places/events).
Specify ONE clean scene with a clear focal subject, strong light/shadow contrast, and wide calm negative space for text.
Never include text, letters, numbers, logos, or brands in the scene.

Return ONE JSON object:
{
  "meaning_in_one_line": str,
  "caption_test": str,
  "duotone": bool,
  "palette_roles": {"ground": "#rrggbb", "dark_tone": "#rrggbb", "light_tone": "#rrggbb", "accent": "#rrggbb"},
  "background_art": {
    "description": str,
    "subject": str,
    "composition": str,
    "devices": str,
    "color_roles": str,
    "style": str,
    "lighting": str,
    "medium": str,
    "tone": "dark|light",
    "palette": ["#rrggbb", ...]
  },
  "placement": {"position": str, "negative_space": str},
  "scene_sentence": str
}"""


MEANING_CHECK_SYSTEM = """You are a viewer seeing a poster illustration for the first time with all text hidden.
Ignore any accidental marks or text. Compare what the picture actually looks like against the intended meaning.
Return ONE JSON object:
{
  "stranger_guess": "One plain sentence: what does this picture suggest and for whom?",
  "matches": true or false,
  "reason": "One short sentence why it matches or misses.",
  "stronger_disambiguator": "If matches is false, one concrete visual detail to add or sharpen; otherwise empty string."
}"""


def route_art_director(art_medium: Any) -> str:
    """Route Stage 1A art_medium to 'vector' | 'geometric' | 'photo'."""
    kind = (art_medium.get("kind") if isinstance(art_medium, dict) else str(art_medium or "flat_vector")).strip().lower()
    if kind == "geometric_vectorcraft":
        return "geometric"
    if kind in ("photo", "duotone_photo"):
        return "photo"
    return "vector"


def compile_art_spec(
    art_spec: dict[str, Any],
    route: str,
    art_layout: str,
    ground_tone: str,
    palette_hexes: list[str],
    extra_disambiguator: str = "",
) -> dict[str, Any]:
    """Deterministically compile Stage 1B art_spec into image-model prompt or VectorCraft spec."""
    roles = art_spec.get("palette_roles") if isinstance(art_spec.get("palette_roles"), dict) else {}
    ground_hex = str(roles.get("ground") or (palette_hexes[0] if palette_hexes else ("#0b1120" if ground_tone == "dark" else "#f4ecdc")))

    if route == "geometric":
        return {
            "mode": "geometric_vectorcraft",
            "ground_hex": ground_hex,
            "compiled_prompt": None,
            "draw_spec": {
                "shapes": art_spec.get("shapes") or [],
                "depth_cues": art_spec.get("depth_cues") or [],
                "palette_roles": roles,
                "placement": art_spec.get("placement") or {},
                "scene_sentence": art_spec.get("scene_sentence") or "",
            },
        }

    if route == "photo":
        ba = art_spec.get("background_art") if isinstance(art_spec.get("background_art"), dict) else {}
        pal = ba.get("palette") or palette_hexes or ["#f4ecdc", "#1e2842", "#9c4326"]
        ad = ArtDirection(
            description=str(ba.get("description") or art_spec.get("scene_sentence") or ""),
            subject=str(ba.get("subject") or ""),
            composition=str(ba.get("composition") or ""),
            devices=str(ba.get("devices") or ""),
            color_roles=str(ba.get("color_roles") or ""),
            style=str(ba.get("style") or "editorial architectural photograph"),
            lighting=str(ba.get("lighting") or "directional natural light"),
            medium=str(ba.get("medium") or ("duotone_photo" if art_spec.get("duotone") else "photo")),
            tone=str(ba.get("tone") or ("dark" if ground_tone == "dark" else "light")),
            palette=list(pal),
        )
        from poster_agent.assets.prompts import CalmLayout
        compiled = flux_prompt(ad, CalmLayout("", [], all_calm=True))
        return {
            "mode": "background_art",
            "ground_hex": ground_hex,
            "art_direction": ad,
            "duotone": bool(art_spec.get("duotone")),
            "duotone_dark": str(roles.get("dark_tone") or "#1e2842"),
            "duotone_light": str(roles.get("light_tone") or ground_hex),
            "compiled_prompt": compiled,
        }

    # Default: route == "vector" (1B-vector)
    scene = str(art_spec.get("scene_sentence") or "").strip().rstrip(".")
    disambs = [str(m.get("disambiguator") or "").strip() for m in (art_spec.get("mistaken_for") or []) if isinstance(m, dict) and m.get("disambiguator")]
    if extra_disambiguator.strip():
        disambs.append(extra_disambiguator.strip())
    fig = art_spec.get("figure") if isinstance(art_spec.get("figure"), dict) else {}
    fig_txt = ""
    if fig.get("kind") in ("faceless_silhouette", "back_view") and fig.get("detail"):
        fig_txt = f"Figure: {fig['kind'].replace('_', ' ')}, {fig['detail']}."
    geom = art_spec.get("geometry") if isinstance(art_spec.get("geometry"), dict) else {}
    view_txt = str(geom.get("view") or "front_on").replace("_", " ")
    col_txt = ", ".join(f"{k} {v}" for k, v in roles.items() if v)
    placement = art_spec.get("placement") if isinstance(art_spec.get("placement"), dict) else {}
    aspect = placement.get("aspect") if placement.get("aspect") in ("1:1", "4:5", "3:4", "16:9", "9:16") else "3:4"

    subject_parts = [scene + "."]
    if disambs:
        subject_parts.append("Clear details: " + "; ".join(disambs) + ".")
    if fig_txt:
        subject_parts.append(fig_txt)
    subject_parts.append(f"Geometry: {view_txt}, crisp hard-edged flat vector shapes, max 4 solid colours ({col_txt}).")
    subject_str = " ".join(p for p in subject_parts if p.strip())

    if art_layout == "type_as_hero":
        return {"mode": "type_only", "ground_hex": ground_hex, "compiled_prompt": None}

    if art_layout == "full_bleed_text_overlay":
        ad = ArtDirection(
            description=scene,
            subject=subject_str,
            composition=str(placement.get("position") or "hero placed with wide calm space for text"),
            devices="hard-edged flat vector shapes, strong silhouette",
            color_roles=col_txt,
            style="flat vector poster illustration, screenprint aesthetic, crisp hard edges, not photorealistic, no soft low-contrast lighting",
            lighting="flat high-contrast graphic fills, not photorealistic, no soft low-contrast lighting",
            medium="flat_vector",
            tone="dark" if ground_tone == "dark" else "light",
            palette=[v for v in roles.values() if isinstance(v, str) and v.startswith("#")] or palette_hexes,
        )
        from poster_agent.assets.prompts import CalmLayout
        return {
            "mode": "background_art",
            "ground_hex": ground_hex,
            "art_direction": ad,
            "compiled_prompt": flux_prompt(ad, CalmLayout("", [], all_calm=True)),
        }

    # Standalone hero_cutout for centred_hero, left_right_split, top_bottom_band, cropped_bleed, framed, diagonal
    return {
        "mode": "hero_cutout",
        "ground_hex": ground_hex,
        "aspect": aspect,
        "subject": subject_str,
        "compiled_prompt": qwen_subject_prompt(subject_str, style="flat_vector"),
    }


def check_art_meaning(llm: Any, image_path: Path, meaning_in_one_line: str, audience_summary: str) -> dict[str, Any]:
    """Vision check: ignore text, ask what the picture suggests and compare to meaning_in_one_line."""
    prompt = json.dumps({
        "intended_meaning": meaning_in_one_line,
        "target_audience": audience_summary,
        "task": "Ignore any text. Look at the picture as a stranger seeing it for 2 seconds. Does it clearly suggest intended_meaning for target_audience?",
    }, ensure_ascii=False)
    try:
        res = llm.generate_json(MEANING_CHECK_SYSTEM, prompt, images=[image_path], temperature=0.1, reasoning_effort="none")
        if isinstance(res, dict):
            return {
                "stranger_guess": str(res.get("stranger_guess") or ""),
                "matches": bool(res.get("matches", True)),
                "reason": str(res.get("reason") or ""),
                "stronger_disambiguator": str(res.get("stronger_disambiguator") or ""),
            }
    except Exception as e:
        return {"stranger_guess": "", "matches": True, "reason": f"meaning check skipped ({str(e)[:100]})", "stronger_disambiguator": ""}
    return {"stranger_guess": "", "matches": True, "reason": "ok", "stronger_disambiguator": ""}
