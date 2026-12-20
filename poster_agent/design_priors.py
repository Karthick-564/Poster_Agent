"""Machine-readable consumer for corpus-derived design priors (data/design_priors.json).

Provides:
  - Stage 0: build_logo_manifest() — locked top logo zone + partner row + missing variant report
  - Stage 1: format_genre_priors_summary() — compact frequency summary for concept planner
  - Stage 1B: art_prompt_hints() — background calm-space & subject-share hints
  - Stage 2: role_size_table(), composition_weights(), gap_margin_ranges()
  - Stage 4.6: check_style_conformance(), check_novelty()
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from poster_agent.design_extractor import extract_poster, feature_vector

ROOT = Path(__file__).resolve().parent.parent
PRIORS_PATH = ROOT / "data/design_priors.json"

_CACHE: dict[str, Any] | None = None


def load_priors(path: Path | None = None) -> dict[str, Any]:
    global _CACHE
    target = path or PRIORS_PATH
    if path is None and _CACHE is not None:
        return _CACHE
    if not target.exists():
        return {}
    data = json.loads(target.read_text(encoding="utf-8"))
    if path is None:
        _CACHE = data
    return data


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ---- Stage 0: Logo Manifest & Locked Logo Zone --------------------------------------------------

def build_logo_manifest(
    *,
    canvas_w: float,
    canvas_h: float,
    bg_luminance: float = 0.85,
    genre: str = "other",
    has_partners: bool = False,
    brand_logo_files: dict[str, str] | None = None,
    priors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Stage 0 logo zone rect and variant selection from corpus priors."""
    p = priors if priors is not None else load_priors()
    lt = (p.get("logo_table") or {})
    ov = lt.get("overall") or {}
    w_pct = float((ov.get("width_pct") or {}).get("median") or 32.0)
    h_pct = float((ov.get("height_pct") or {}).get("median") or 6.5)
    top_pct = float((ov.get("top_margin_pct") or {}).get("median") or 3.5)
    left_pct = float((ov.get("left_margin_pct") or {}).get("median") or 4.5)
    gap_pct = float((p.get("universal_stats", {}).get("logo.gap_to_next_pct") or {}).get("median") or 3.0)
    align_top = ((ov.get("alignment") or {}).get("top") or "left")

    # Conditional colour mode by background luminance
    is_dark = bg_luminance < 0.45
    cond_key = "on_dark_bg" if is_dark else "on_light_bg"
    cond = lt.get(cond_key) or {}
    preferred_mode = ((cond.get("color_mode") or {}).get("top")) or ("white_knockout" if is_dark else "colored")
    preferred_variant = ((cond.get("variant") or {}).get("top")) or "crest_lockup"

    w_pt = round(_clamp(w_pct, 22.0, 48.0) / 100.0 * canvas_w, 1)
    h_pt = round(_clamp(h_pct, 4.0, 11.0) / 100.0 * canvas_h, 1)
    y_pt = round(_clamp(top_pct, 2.0, 6.0) / 100.0 * canvas_h, 1)
    if align_top == "center":
        x_pt = round((canvas_w - w_pt) * 0.5, 1)
    elif align_top == "right":
        x_pt = round(canvas_w - w_pt - _clamp(left_pct, 3.0, 8.0) / 100.0 * canvas_w, 1)
    else:
        x_pt = round(_clamp(left_pct, 3.0, 8.0) / 100.0 * canvas_w, 1)

    gap_pt = round(_clamp(gap_pct, 1.8, 5.5) / 100.0 * canvas_h, 1)
    # Header strip if learned dark/solid top band rule applies
    strip_share = float(ov.get("header_strip_share_pct") or 0.0)
    strip_h_pct = float((ov.get("header_strip_height_pct") or {}).get("median") or 0.0)
    use_header_strip = is_dark and strip_share >= 15.0 and strip_h_pct >= 4.0
    zone_bottom = max(y_pt + h_pt + gap_pt, (strip_h_pct / 100.0 * canvas_h + gap_pt) if use_header_strip else 0.0)

    # Check missing brand variants honestly
    available = brand_logo_files or {}
    missing_variants: list[str] = []
    if is_dark and "white_knockout" not in available:
        missing_variants.append("white_knockout (using keyed fallback)")
    if preferred_variant == "wordmark_institutions" and "wordmark_institutions" not in available:
        missing_variants.append("wordmark_institutions (using crest lockup fallback)")

    return {
        "genre": genre,
        "logo_rect_pt": [x_pt, y_pt, w_pt, h_pt],
        "alignment": align_top,
        "preferred_variant": preferred_variant,
        "preferred_color_mode": preferred_mode,
        "use_header_strip": use_header_strip,
        "header_strip_height_pt": round(strip_h_pct / 100.0 * canvas_h, 1) if use_header_strip else 0.0,
        "partner_row": bool(has_partners),
        "remaining_top_y_pt": round(zone_bottom, 1),
        "remaining_height_pt": round(max(100.0, canvas_h - zone_bottom), 1),
        "missing_variants": missing_variants,
    }


# ---- Stage 1: Compact Priors Summary for Concept Planner ---------------------------------------

def format_genre_priors_summary(genre: str, priors: dict[str, Any] | None = None) -> str:
    p = priors if priors is not None else load_priors()
    dt = (p.get("decision_table") or {}).get(genre)
    if not dt or dt.get("n", 0) == 0:
        return f"Corpus priors ({genre}): no samples yet; use universal judgement and explain choices."
    conf = dt.get("confidence", "low")
    hero_str = ", ".join(f"{k}:{round(v * 100)}%" for k, v in list((dt.get("hero_type") or {}).items())[:3])
    ground_str = ", ".join(f"{k}:{round(v * 100)}%" for k, v in list((dt.get("ground_kind") or {}).items())[:3])
    comp_str = ", ".join(f"{k}:{round(v * 100)}%" for k, v in list((dt.get("composition_class") or {}).items())[:3])
    tone_str = ", ".join(f"{k}:{round(v * 100)}%" for k, v in list((dt.get("tone") or {}).items())[:3])
    temp_str = ", ".join(f"{k}:{round(v * 100)}%" for k, v in list((dt.get("colour_temp") or {}).items())[:3])
    return (
        f"CORPUS PRIORS for {genre} (n={dt['n']}, confidence={conf}; guidance, NOT a template — state why if you depart):\n"
        f"- hero_type: {hero_str}\n"
        f"- ground_kind: {ground_str}\n"
        f"- composition: {comp_str}\n"
        f"- tone: {tone_str} | colour_temp: {temp_str} | top_type_voice: {dt.get('top_type_voice') or 'any'}"
    )


# ---- Stage 1B: Art Prompt Hints -----------------------------------------------------------------

def art_prompt_hints(genre: str, priors: dict[str, Any] | None = None) -> dict[str, Any]:
    p = priors if priors is not None else load_priors()
    gp = (p.get("genre_priors") or {}).get(genre) or {}
    gm = gp.get("metrics") or {}
    uv = p.get("universal_stats") or {}

    def _med(k: str, fallback: float) -> float:
        return float((gm.get(k) or uv.get(k) or {}).get("median") or fallback)

    return {
        "target_subject_share_pct": round(_med("background.subject_share_pct", 38.0), 1),
        "target_calm_share_pct": round(_med("background.largest_calm_share_pct", 35.0), 1),
        "target_edge_density": round(_med("background.edge_density", 0.035), 4),
        "target_brand_palette_distance": round(_med("background.brand_palette_distance", 55.0), 1),
    }


# ---- Stage 2: Layout Role Size Table & Composition Weights -------------------------------------

def role_size_table(canvas_w: float = 1080.0, priors: dict[str, Any] | None = None) -> dict[str, tuple[float, float, float]]:
    """Return {role: (min_pt, pref_pt, max_pt)} from corpus P10/median/P90, floored by legibility."""
    p = priors if priors is not None else load_priors()
    ts = p.get("type_scale") or {}
    floors = ((p.get("meta") or {}).get("legibility_floors_pt_1080") or {"body": 20.0, "label": 18.0, "title": 56.0})
    scale = canvas_w / 1080.0
    out: dict[str, tuple[float, float, float]] = {}
    role_map = {
        "title": ("title", floors.get("title", 56.0)),
        "tagline": ("tagline", 24.0),
        "eyebrow": ("eyebrow", floors.get("label", 18.0)),
        "speaker_name": ("speaker_name", 26.0),
        "speaker_role": ("speaker_role", floors.get("body", 20.0)),
        "body": ("description", floors.get("body", 20.0)),
        "list": ("list", floors.get("body", 20.0)),
        "date": ("date", 24.0),
        "time": ("time", floors.get("body", 20.0)),
        "venue": ("venue", floors.get("body", 20.0)),
        "cta": ("cta", 22.0),
        "contact": ("contact", floors.get("body", 20.0)),
        "label": ("footer", floors.get("label", 18.0)),
    }
    for out_role, (src_role, fl) in role_map.items():
        st = (ts.get(src_role) or {}).get("eq_pt_1080")
        if not st:
            continue
        p10 = max(fl, float(st["p10"])) * scale
        med = max(p10, float(st["median"]) * scale)
        p90 = max(med, float(st["p90"]) * scale)
        out[out_role] = (round(p10, 1), round(med, 1), round(p90, 1))
    return out


def composition_weights(genre: str, priors: dict[str, Any] | None = None) -> dict[str, float]:
    p = priors if priors is not None else load_priors()
    dt = (p.get("decision_table") or {}).get(genre) or {}
    return dict(dt.get("composition_class") or {})


def gap_margin_ranges(priors: dict[str, Any] | None = None) -> dict[str, dict[str, float]]:
    p = priors if priors is not None else load_priors()
    uv = p.get("universal_stats") or {}
    keys = (
        "composition.inter_group_gap_pct",
        "composition.intra_group_gap_pct",
        "composition.margins_pct.top",
        "composition.margins_pct.bottom",
        "composition.margins_pct.left",
        "composition.margins_pct.right",
        "composition.whitespace_share_pct",
    )
    return {k: uv[k] for k in keys if k in uv}


# ---- Stage 4.6: Style-Conformance & Novelty Checks ---------------------------------------------

def _get_nested(d: dict[str, Any], path: str) -> float | None:
    cur: Any = d
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    if isinstance(cur, (int, float)) and not isinstance(cur, bool):
        return float(cur)
    return None


def check_style_conformance(
    poster_path: Path,
    genre: str,
    *,
    priors: dict[str, Any] | None = None,
    extracted: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract features from our output and flag metrics outside corpus P10..P90 for its genre."""
    p = priors if priors is not None else load_priors()
    rec = extracted if extracted is not None else extract_poster(poster_path)
    gp = (p.get("genre_priors") or {}).get(genre) or {}
    use_genre = gp.get("n", 0) >= 3
    ranges = (gp.get("metrics") or {}) if use_genre else (p.get("universal_stats") or {})
    uv = p.get("universal_stats") or {}

    metrics_to_check = [
        "logo.width_pct",
        "logo.top_margin_pct",
        "type.title_pt_1080",
        "type.title_to_body_ratio",
        "type.avg_text_contrast",
        "type.num_axes",
        "background.edge_density",
        "background.largest_calm_share_pct",
        "composition.whitespace_share_pct",
        "composition.max_empty_band_pct",
        "composition.margins_pct.left",
        "composition.inter_group_gap_pct",
    ]
    out_of_range: list[dict[str, Any]] = []
    checked = 0
    for m in metrics_to_check:
        val = _get_nested(rec, m)
        st = ranges.get(m) or uv.get(m)
        if val is None or not st:
            continue
        checked += 1
        lo, hi = float(st["p10"]), float(st["p90"])
        if val < lo or val > hi:
            out_of_range.append({
                "metric": m,
                "value": round(val, 3),
                "p10": lo,
                "p90": hi,
                "median": float(st["median"]),
                "direction": "low" if val < lo else "high",
            })
    return {
        "scope": f"genre={genre}" if use_genre else "universal",
        "checked": checked,
        "in_range": checked - len(out_of_range),
        "conformance_pct": round((checked - len(out_of_range)) / max(1, checked) * 100.0, 1),
        "passed": len(out_of_range) <= 3,
        "deviations": out_of_range,
    }


def check_novelty(
    poster_path: Path,
    *,
    priors: dict[str, Any] | None = None,
    extracted: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ensure nearest handmade poster distance exceeds corpus P10 NN threshold (not copying)."""
    p = priors if priors is not None else load_priors()
    nvs = p.get("novelty_vectors") or []
    if not nvs:
        return {"passed": True, "nearest_id": None, "distance": None, "threshold": None}
    rec = extracted if extracted is not None else extract_poster(poster_path)
    vec = feature_vector(rec)
    thresh = float((p.get("meta") or {}).get("novelty_nn_p10_threshold") or 0.15)
    best_id, best_dist = None, float("inf")
    for nv in nvs:
        d = float(np.linalg.norm(vec - np.array(nv["vec"], dtype=np.float64)))
        if d < best_dist:
            best_dist = d
            best_id = nv["id"]
    return {
        "passed": best_dist >= thresh,
        "nearest_id": best_id,
        "distance": round(best_dist, 4),
        "threshold": thresh,
    }
