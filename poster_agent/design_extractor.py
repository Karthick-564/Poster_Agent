"""Reusable deterministic design feature extractor for poster images.

Runs identically on:
  - the handmade poster corpus (data/samples/designer_posters/ + catalog_posters/)
  - our own generated posters (for Style-Conformance, Novelty, and Phase 5 comparisons)

All geometry is normalised to % of canvas width/height (0..100).
Type sizes are normalised to cap-height % of canvas width and equivalent pt on a 1080-wide canvas.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from poster_agent.checks.pixels import contrast_ratio, hex_rgb, lum_array, rel_luminance

ROOT = Path(__file__).resolve().parent.parent
BRAND_PALETTE_HEX = [
    "#1e2842",  # KCT deep navy
    "#0e2a5c",  # institutional royal navy
    "#0a5bb5",  # KCLAS blue
    "#85cebd",  # KCT mint
    "#0099b8",  # teal cyan
    "#c25a33",  # terracotta accent
    "#ffffff",  # white
    "#f5efe4",  # warm paper cream
]
BRAND_PALETTE_RGB = np.array([hex_rgb(h) for h in BRAND_PALETTE_HEX], dtype=np.float64)

GENRE_CANON = [
    "cultural_fest",
    "technical_talk",
    "speaker_lecture",
    "workshop",
    "tribute",
    "sports",
    "admission_announcement",
    "other",
]

DATE_RE = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s*[-–]?\s*\d{0,2}\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|20\d{2})\b",
    re.I,
)
TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|noon|hrs)\b", re.I)
CTA_RE = re.compile(r"\b(?:register|enroll|apply|scan|join\s+us|tinyurl|bit\.ly|www\.|\.ac\.in|\.com|http|qr)\b", re.I)
CONTACT_RE = re.compile(r"(?:\+?\d[\d\s\-]{7,}\d|@[\w.\-]+\.\w+|contact|call|email|tel|teams:)", re.I)
VENUE_RE = re.compile(r"\b(?:hall|theatre|theater|auditorium|seminar|campus|ground|stadium|block|room|lab|arena|court|online|ms\s+teams|zoom|pavilion|amphitheatre|coimbatore|chennai|london)\b", re.I)
EYEBROW_RE = re.compile(r"\b(?:presents|organizes|organises|school\s+of|department\s+of|dept\.?\s+of|centre\s+for|center\s+for|office\s+of|forum\s+of|club|association|cell|in\s+association\s+with|felicitates|commemorating|celebrating)\b", re.I)
SPEAKER_ROLE_RE = re.compile(r"\b(?:director|founder|professor|prof\.|dr\.|dean|scientist|engineer|ceo|cto|manager|lead|president|chair|head|awardee|master|associate|former|officer|architect|coach|speaker|guest|resource\s+person)\b", re.I)
TITLE_PREFIX_RE = re.compile(r"\b(?:dr\.|mr\.|ms\.|mrs\.|prof\.|shri|padma)\s+[A-Z]", re.I)


def rgb_to_hex(rgb) -> str:
    r, g, b = [max(0, min(255, int(round(float(v))))) for v in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def colour_temperature(rgb) -> str:
    r, g, b = [float(v) for v in rgb[:3]]
    diff = r - b
    if diff > 18:
        return "warm"
    if diff < -18:
        return "cool"
    return "neutral"


def map_genre(raw_type: str = "", text: str = "", filename: str = "") -> str:
    """Map catalog type / filename / OCR text to one of the 8 canonical genres."""
    blob = f"{raw_type} {filename} {text[:400]}".lower()
    if any(k in blob for k in ("tribute", "apj", "kalam", "anniversary", "memorial", "may day", "ugadi", "vinayagar", "pongal", "republic day", "independence day", "festival greeting", "greeting", "condolence", "remembrance", "birth anniversary")):
        if any(k in blob for k in ("tribute", "apj", "kalam", "memorial", "birth anniversary", "remembrance", "condolence")):
            return "tribute"
    if any(k in blob for k in ("sport", "athlet", "walkathon", "marathon", "football", "cricket", "badminton", "volleyball", "chess", "match", "tournament", "run", "fitness", "sports science")):
        if "admission" not in raw_type.lower() and "programme" not in raw_type.lower():
            return "sports"
    if any(k in blob for k in ("admission", "programme", "program", "courses", "diploma", "b.sc", "m.sc", "b.e", "m.e", "masters", "enroll", "apply now", "naac", "placement", "hiring", "recruitment")):
        return "admission_announcement"
    if any(k in blob for k in ("workshop", "bootcamp", "hands-on", "training", "ros for", "certified", "sprint", "orientation", "masterclass", "lab session")):
        return "workshop"
    if any(k in blob for k in ("cultural", "fest", "music", "dance", "band", "symphonic", "koothu", "sangamam", "vasantotsav", "aarambh", "yugam", "dusk", "dawn", "art", "craft", "weave", "film", "theatre", "swagatham", "book fest", "koffee", "weaves", "reunion", "annual day", "felicitation")):
        return "cultural_fest"
    if any(k in blob for k in ("guest lecture", "expert talk", "lecture", "keynote", "chief guest", "fireside", "panel", "talk", "conversation", "address", "distinguished")):
        if any(k in blob for k in ("ai", "robot", "drone", "quantum", "data", "tech", "software", "cloud", "cyber", "iot", "engineering", "energy", "ev", "electric", "aerospace", "deftech", "startup")):
            return "technical_talk"
        return "speaker_lecture"
    if any(k in blob for k in ("conclave", "symposium", "summit", "conference", "hackathon", "challenge", "launch", "robotics", "ai ", "quantum", "tech", "innovation", "forum", "research")):
        return "technical_talk"
    if any(k in blob for k in ("tribute", "greeting", "wishes", "ugadi", "vinayagar", "may day", "pongal", "diwali", "holi", "christmas", "eid")):
        return "tribute"
    return "other"


def _load_bgr_scaled(path: Path, max_dim: int = 1080) -> tuple[np.ndarray, tuple[int, int]]:
    """Return (bgr_scaled, (orig_w, orig_h)). Safely handles huge images via PIL draft."""
    with Image.open(path) as im:
        orig_w, orig_h = im.size
        im_work = im.copy()
        im_work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rgb = np.array(im_work.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, (orig_w, orig_h)


def _load_brand_logo_templates() -> list[dict[str, Any]]:
    templates: list[dict[str, Any]] = []
    logo_paths = [
        ("kct_rectangle", "crest_lockup", ROOT / "brands/kct/logos/rectangle.png"),
        ("kct_quadrangle", "plate", ROOT / "brands/kct/logos/quadrangle.png"),
        ("kclas_primary_en", "crest_lockup", ROOT / "brands/kclas/logos/primary_en.png"),
        ("kctbs_primary_en", "crest_lockup", ROOT / "brands/kctbs/logos/primary_en.png"),
    ]
    for name, variant, p in logo_paths:
        if not p.exists():
            continue
        im = Image.open(p).convert("RGBA")
        arr = np.array(im)
        # Composite onto white for grayscale edge template
        alpha = arr[:, :, 3:4] / 255.0
        comp = (arr[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
        gray = cv2.cvtColor(comp, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        templates.append({"name": name, "variant": variant, "gray": gray, "edges": edges, "aspect": im.width / max(1, im.height)})
    return templates


_LOGO_TEMPLATES_CACHE: list[dict[str, Any]] | None = None
_OCR_CACHE: Any = None


def _get_logo_templates() -> list[dict[str, Any]]:
    global _LOGO_TEMPLATES_CACHE
    if _LOGO_TEMPLATES_CACHE is None:
        _LOGO_TEMPLATES_CACHE = _load_brand_logo_templates()
    return _LOGO_TEMPLATES_CACHE


def _get_ocr():
    global _OCR_CACHE
    if _OCR_CACHE is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_CACHE = RapidOCR()
    return _OCR_CACHE


def _run_ocr(bgr: np.ndarray, cache_path: Path | None = None) -> list[dict[str, Any]]:
    if cache_path is not None and cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    H, W = bgr.shape[:2]
    ocr = _get_ocr()
    raw, _ = ocr(bgr)
    items: list[dict[str, Any]] = []
    if raw:
        for row in raw:
            pts, text, conf = row[0], str(row[1]).strip(), float(row[2])
            if not text or conf < 0.35:
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            x0, y0, x1, y1 = max(0.0, min(xs)), max(0.0, min(ys)), min(float(W), max(xs)), min(float(H), max(ys))
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                continue
            items.append({
                "text": text,
                "conf": round(conf, 3),
                "box": [round(x0 / W * 100, 2), round(y0 / H * 100, 2), round((x1 - x0) / W * 100, 2), round((y1 - y0) / H * 100, 2)],
            })
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return items


# ---- 1A. LOGOS ----------------------------------------------------------------------------------

def extract_logos(bgr: np.ndarray, ocr_items: list[dict[str, Any]]) -> dict[str, Any]:
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    img_edges = cv2.Canny(gray, 60, 160)

    # Check top 22% and bottom 18% bands for brand template matches
    best = {"score": 0.0, "name": "unknown", "variant": "unknown", "box": None}
    for tmpl in _get_logo_templates():
        asp = tmpl["aspect"]
        for w_frac in (0.14, 0.20, 0.26, 0.32, 0.38, 0.44):
            tw = int(W * w_frac)
            th = max(8, int(tw / max(0.4, asp)))
            if th > int(H * 0.24) or tw >= W - 4:
                continue
            t_ed = cv2.resize(tmpl["edges"], (tw, th), interpolation=cv2.INTER_AREA)
            for band_y0, band_y1 in ((0, int(H * 0.24)), (max(0, int(H * 0.80)), H)):
                roi = img_edges[band_y0:band_y1, :]
                if roi.shape[0] <= th or roi.shape[1] <= tw:
                    continue
                res = cv2.matchTemplate(roi, t_ed, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val > best["score"]:
                    bx, by = max_loc[0], band_y0 + max_loc[1]
                    best = {
                        "score": float(max_val),
                        "name": tmpl["name"],
                        "variant": tmpl["variant"],
                        "box": [round(bx / W * 100, 2), round(by / H * 100, 2), round(tw / W * 100, 2), round(th / H * 100, 2)],
                    }

    # Heuristic fallback: detect "KUMARAGURU" / "INSTITUTIONS" / "KCLAS" / "KCT" wordmark via OCR
    logo_ocr_boxes = [
        it for it in ocr_items
        if it["box"][1] < 22.0 and re.search(r"\b(?:kumaraguru|institutions|kclas|kctbs|kct|kgeo|kciiri)\b", it["text"], re.I)
    ]
    detected_box = None
    variant = "none"
    match_conf = round(best["score"], 3)
    if best["score"] >= 0.28 and best["box"] is not None:
        detected_box = best["box"]
        variant = best["variant"]
    elif logo_ocr_boxes:
        x0 = min(it["box"][0] for it in logo_ocr_boxes)
        y0 = min(it["box"][1] for it in logo_ocr_boxes)
        x1 = max(it["box"][0] + it["box"][2] for it in logo_ocr_boxes)
        y1 = max(it["box"][1] + it["box"][3] for it in logo_ocr_boxes)
        detected_box = [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]
        joined = " ".join(it["text"].lower() for it in logo_ocr_boxes)
        variant = "wordmark_institutions" if "institutions" in joined else "crest_lockup"
        match_conf = 0.65

    # Detect header strip (full-width solid bar in top 15%)
    top_strip_h = 0.0
    top_strip_hex = None
    top_row_rgb = np.median(bgr[0:max(2, int(H * 0.015)), :, ::-1].reshape(-1, 3), axis=0)
    mid_rgb = np.median(bgr[int(H * 0.30):int(H * 0.45), :, ::-1].reshape(-1, 3), axis=0)
    if float(np.linalg.norm(top_row_rgb - mid_rgb)) > 40.0:
        for y in range(2, int(H * 0.16)):
            row = bgr[y, int(W * 0.08):int(W * 0.92), ::-1]
            if float(np.std(row)) < 22.0 and float(np.linalg.norm(np.median(row, axis=0) - top_row_rgb)) < 28.0:
                top_strip_h = y / H * 100.0
            else:
                break
        if top_strip_h >= 4.0:
            top_strip_hex = rgb_to_hex(top_row_rgb)
        else:
            top_strip_h = 0.0

    # Sample area behind logo + color mode
    color_mode = "unknown"
    bg_lum = 1.0
    bg_hex = "#ffffff"
    align = "unknown"
    gap_to_next = 0.0
    clear_space_ratio = 0.0
    partner_row = False

    if detected_box is not None:
        lx, ly, lw, lh = detected_box
        cx = lx + lw * 0.5
        align = "left" if cx < 38.0 else ("right" if cx > 62.0 else "center")
        px0, py0 = max(0, int(lx / 100 * W)), max(0, int(ly / 100 * H))
        px1, py1 = min(W, int((lx + lw) / 100 * W)), min(H, int((ly + lh) / 100 * H))
        # Border ring outside logo box for background luminance
        ring_pad = max(4, int(min(W, H) * 0.015))
        rx0, ry0 = max(0, px0 - ring_pad), max(0, py0 - ring_pad)
        rx1, ry1 = min(W, px1 + ring_pad), min(H, py1 + ring_pad)
        outer = bgr[ry0:ry1, rx0:rx1, ::-1].copy()
        if outer.size > 0:
            mask = np.ones(outer.shape[:2], dtype=bool)
            mask[max(0, py0 - ry0):max(0, py1 - ry0), max(0, px0 - rx0):max(0, px1 - rx0)] = False
            ring_px = outer[mask] if np.any(mask) else outer.reshape(-1, 3)
            bg_rgb = np.median(ring_px, axis=0)
            bg_lum = round(rel_luminance(bg_rgb), 3)
            bg_hex = rgb_to_hex(bg_rgb)
        inside = bgr[py0:py1, px0:px1, ::-1]
        if inside.size > 0:
            in_lums = lum_array(inside)
            in_med = float(np.median(in_lums))
            in_hi = float(np.percentile(in_lums, 92))
            if in_med > 0.88 and bg_lum < 0.78:
                color_mode = "on_plate"
            elif bg_lum < 0.40 and in_hi > 0.82:
                color_mode = "white_knockout"
            else:
                color_mode = "colored"

        # Gap to next OCR element below logo
        below = [it["box"][1] for it in ocr_items if it["box"][1] > ly + lh + 0.5]
        if below:
            gap_to_next = round(min(below) - (ly + lh), 2)
        min_edge = min(lx, ly, max(0.0, 100.0 - (lx + lw)))
        clear_space_ratio = round(min_edge / max(1.0, min(lw, lh)), 2)

        # Partner logo heuristic: multiple OCR tokens side-by-side at top or bottom strip
        same_band = [it for it in ocr_items if abs(it["box"][1] - ly) < 4.5 and it["box"][0] > lx + lw + 6.0]
        if len(same_band) >= 1 and ly < 16.0:
            partner_row = True

    return {
        "detected": detected_box is not None,
        "matched_asset": best["name"] if best["score"] >= 0.28 else "none",
        "variant": variant,
        "confidence": match_conf,
        "box_pct": detected_box,
        "width_pct": detected_box[2] if detected_box else None,
        "height_pct": detected_box[3] if detected_box else None,
        "top_margin_pct": detected_box[1] if detected_box else None,
        "left_margin_pct": detected_box[0] if detected_box else None,
        "right_margin_pct": round(100.0 - (detected_box[0] + detected_box[2]), 2) if detected_box else None,
        "alignment": align,
        "color_mode": color_mode,
        "bg_luminance": bg_lum,
        "bg_hex": bg_hex,
        "header_strip_height_pct": round(top_strip_h, 2),
        "header_strip_color": top_strip_hex,
        "gap_to_next_pct": gap_to_next,
        "clear_space_ratio": clear_space_ratio,
        "partner_row": partner_row,
    }


# ---- 1B. TEXT / TYPE ----------------------------------------------------------------------------

def _font_candidates() -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for d in (ROOT / "brands/fonts", ROOT / "data/fonts_dl"):
        if d.exists():
            for p in sorted(d.glob("*.ttf")):
                out.append((p.stem, p))
    return out


_FONT_CANDIDATES_CACHE: list[tuple[str, Path]] | None = None


def _identify_font(crop_gray: np.ndarray, text: str) -> tuple[str, float]:
    global _FONT_CANDIDATES_CACHE
    if _FONT_CANDIDATES_CACHE is None:
        _FONT_CANDIDATES_CACHE = _font_candidates()
    if not _FONT_CANDIDATES_CACHE or not text or crop_gray.size < 200 or len(text) > 28:
        return "unknown", 0.0
    # Normalise crop to binary mask height 48px
    _, th = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(np.mean(th)) > 127:
        th = 255 - th
    ys, xs = np.where(th > 0)
    if len(ys) < 10:
        return "unknown", 0.0
    glyph = th[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    gh, gw = glyph.shape
    if gh < 8 or gw < 8:
        return "unknown", 0.0
    tgt_h = 40
    tgt_w = max(16, min(280, int(gw * tgt_h / gh)))
    glyph_r = cv2.resize(glyph, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)

    best_name, best_score = "unknown", -1.0
    for fname, fpath in _FONT_CANDIDATES_CACHE:
        try:
            fnt = ImageFont.truetype(str(fpath), 44)
        except OSError:
            continue
        im = Image.new("L", (max(40, tgt_w + 40), 70), 0)
        dr = ImageDraw.Draw(im)
        dr.text((8, 6), text, fill=255, font=fnt)
        arr = np.array(im)
        ys2, xs2 = np.where(arr > 20)
        if len(ys2) < 10:
            continue
        ren = arr[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
        ren_r = cv2.resize(ren, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)
        # Aspect ratio penalty + normalised cross-correlation
        asp_diff = abs((gw / gh) - (ren.shape[1] / max(1, ren.shape[0]))) / max(0.5, gw / gh)
        a = glyph_r.astype(np.float32) - float(np.mean(glyph_r))
        b = ren_r.astype(np.float32) - float(np.mean(ren_r))
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        ncc = float(np.sum(a * b) / denom) if denom > 1e-5 else 0.0
        score = ncc - 0.15 * min(1.0, asp_diff)
        if score > best_score:
            best_score = score
            best_name = fname
    return best_name, round(max(0.0, best_score), 3)


def _classify_text_case(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "other"
    up_frac = sum(1 for c in letters if c.isupper()) / len(letters)
    if up_frac >= 0.85:
        return "upper"
    words = [w for w in text.split() if any(c.isalpha() for c in w)]
    if words and sum(1 for w in words if w[0].isupper()) / len(words) >= 0.70:
        return "title"
    return "sentence"


def extract_text_blocks(bgr: np.ndarray, ocr_items: list[dict[str, Any]], logo_box: list[float] | None) -> dict[str, Any]:
    H, W = bgr.shape[:2]
    # Filter out OCR lines inside logo box
    items = []
    for it in ocr_items:
        bx, by, bw, bh = it["box"]
        if logo_box is not None:
            lx, ly, lw, lh = logo_box
            cx, cy = bx + bw * 0.5, by + bh * 0.5
            if lx - 1.0 <= cx <= lx + lw + 1.0 and ly - 1.0 <= cy <= ly + lh + 1.0:
                continue
        items.append(it)

    if not items:
        return {"blocks": [], "role_summary": {}, "num_axes": 0, "emphasis_count": 0, "total_chars": 0, "title_font_match": "unknown", "title_font_conf": 0.0, "avg_text_contrast": 0.0}

    # Measure per-line height (proxy for cap height), text color, weight, align
    measured: list[dict[str, Any]] = []
    max_bh = max(it["box"][3] for it in items)
    for it in items:
        bx, by, bw, bh = it["box"]
        txt = it["text"]
        # Convert vertical height % of H to % of W (for aspect-independent pt on 1080-wide canvas)
        cap_pct_w = bh * (H / W) * 0.78
        eq_pt_1080 = round(cap_pct_w / 100.0 * 1080.0 / 0.72, 1)
        px0, py0 = max(0, int(bx / 100 * W)), max(0, int(by / 100 * H))
        px1, py1 = min(W, int((bx + bw) / 100 * W)), min(H, int((by + bh) / 100 * H))
        crop_rgb = bgr[py0:py1, px0:px1, ::-1]
        text_hex = "#1e2842"
        weight = "regular"
        bg_lum_local = 1.0
        contrast_local = 7.0
        crop_gray = np.zeros((10, 10), dtype=np.uint8)
        if crop_rgb.size > 0:
            crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
            # Separate foreground vs background pixels via Otsu
            _, mask = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fg_frac = float(np.mean(mask > 0))
            if fg_frac > 0.5:
                fg_mask = mask == 0
                bg_mask = mask > 0
            else:
                fg_mask = mask > 0
                bg_mask = mask == 0
            fg_px = crop_rgb[fg_mask]
            bg_px = crop_rgb[bg_mask]
            if len(fg_px) >= 4:
                text_hex = rgb_to_hex(np.median(fg_px, axis=0))
            if len(bg_px) >= 4:
                bg_lum_local = rel_luminance(np.median(bg_px, axis=0))
            if len(fg_px) >= 4 and len(bg_px) >= 4:
                contrast_local = round(contrast_ratio(rel_luminance(np.median(fg_px, axis=0)), bg_lum_local), 2)
            ink_density = float(np.mean(fg_mask))
            weight = "bold" if ink_density >= 0.30 else "regular"
        cx = bx + bw * 0.5
        align = "center" if abs(cx - 50.0) < 6.5 else ("left" if bx < 22.0 else "right")
        measured.append({
            "text": txt,
            "box": [bx, by, bw, bh],
            "cap_pct_w": round(cap_pct_w, 2),
            "eq_pt_1080": eq_pt_1080,
            "size_rank": round(bh / max(0.1, max_bh), 3),
            "chars": len(txt),
            "case": _classify_text_case(txt),
            "weight": weight,
            "text_hex": text_hex,
            "contrast": contrast_local,
            "align": align,
            "cx": round(cx, 2),
            "x0": round(bx, 2),
            "_crop_gray": crop_gray,
        })

    # Classify roles
    title_y_min = min((m["box"][1] for m in measured if m["size_rank"] >= 0.72), default=15.0)
    for m in measured:
        t = m["text"]
        by = m["box"][1]
        if m["size_rank"] >= 0.70 and len(t) <= 60:
            role = "title"
        elif TIME_RE.search(t) and len(t) <= 35:
            role = "time"
        elif DATE_RE.search(t) and len(t) <= 40:
            role = "date"
        elif CTA_RE.search(t):
            role = "cta"
        elif CONTACT_RE.search(t):
            role = "contact"
        elif VENUE_RE.search(t) and by > 45.0:
            role = "venue"
        elif EYEBROW_RE.search(t) and by < title_y_min + 2.0 and m["size_rank"] < 0.70:
            role = "eyebrow"
        elif by > 86.0 and m["size_rank"] < 0.45:
            role = "footer"
        elif TITLE_PREFIX_RE.search(t) and len(t) <= 40:
            role = "speaker_name"
        elif SPEAKER_ROLE_RE.search(t) and len(t) <= 65:
            role = "speaker_role"
        elif t.startswith(("•", "-", "*", "·")) or re.match(r"^(?:day\s*\d|highlights)", t, re.I):
            role = "list"
        elif len(t) >= 48:
            role = "description"
        elif by < 55.0 and m["size_rank"] >= 0.36:
            role = "tagline"
        else:
            role = "description" if len(t) > 30 else "other"
        m["role"] = role

    # Identify font on the single largest title line (fast & highest confidence)
    title_lines = sorted([m for m in measured if m["role"] == "title"], key=lambda x: -x["eq_pt_1080"])
    best_font, best_font_conf = "unknown", 0.0
    if title_lines:
        best_font, best_font_conf = _identify_font(title_lines[0]["_crop_gray"], title_lines[0]["text"])
        title_lines[0]["font_match"] = best_font
        title_lines[0]["font_conf"] = best_font_conf

    # Clean internal numpy crops before returning JSON
    for m in measured:
        m.pop("_crop_gray", None)

    # Alignment axes count (cluster left-x for left-aligned, center-x for centered)
    left_axes = sorted(m["x0"] for m in measured if m["align"] == "left")
    clustered_axes: list[float] = []
    for x in left_axes:
        if not clustered_axes or x - clustered_axes[-1] > 4.0:
            clustered_axes.append(x)
    has_center = sum(1 for m in measured if m["align"] == "center") >= 2
    num_axes = len(clustered_axes) + (1 if has_center else 0)

    # Role summary (largest/representative metrics per role)
    role_summary: dict[str, dict[str, Any]] = {}
    for role in ("title", "eyebrow", "tagline", "description", "list", "date", "time", "venue", "speaker_name", "speaker_role", "cta", "contact", "footer"):
        rs = [m for m in measured if m["role"] == role]
        if not rs:
            continue
        rep = max(rs, key=lambda x: x["eq_pt_1080"]) if role == "title" else rs[0]
        role_summary[role] = {
            "count": len(rs),
            "eq_pt_1080": round(float(np.median([x["eq_pt_1080"] for x in rs])), 1),
            "cap_pct_w": round(float(np.median([x["cap_pct_w"] for x in rs])), 2),
            "chars_per_line": round(float(np.median([x["chars"] for x in rs])), 1),
            "case": rep["case"],
            "weight": rep["weight"],
            "text_hex": rep["text_hex"],
            "align": rep["align"],
            "contrast": round(float(np.median([x["contrast"] for x in rs])), 2),
        }

    # Emphasis heuristic: distinct accent colors inside text beyond dominant dark/light ink
    hexes = {m["text_hex"] for m in measured if m["role"] in ("title", "tagline", "date", "cta")}
    emphasis_count = max(0, len(hexes) - 1)

    return {
        "blocks": measured,
        "role_summary": role_summary,
        "num_axes": num_axes,
        "emphasis_count": emphasis_count,
        "total_chars": sum(m["chars"] for m in measured),
        "title_font_match": best_font,
        "title_font_conf": best_font_conf,
        "avg_text_contrast": round(float(np.median([m["contrast"] for m in measured])), 2),
    }


# ---- 1C. BACKGROUND -----------------------------------------------------------------------------

def extract_background(bgr: np.ndarray, ocr_items: list[dict[str, Any]], logo_box: list[float] | None, catalog_bg: str = "") -> dict[str, Any]:
    H, W = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Mask out OCR & logo boxes
    bg_mask = np.ones((H, W), dtype=bool)
    for it in ocr_items:
        bx, by, bw, bh = it["box"]
        bg_mask[max(0, int(by / 100 * H)):min(H, int((by + bh) / 100 * H)),
                max(0, int(bx / 100 * W)):min(W, int((bx + bw) / 100 * W))] = False
    if logo_box is not None:
        lx, ly, lw, lh = logo_box
        bg_mask[max(0, int(ly / 100 * H)):min(H, int((ly + lh) / 100 * H)),
                max(0, int(lx / 100 * W)):min(W, int((lx + lw) / 100 * W))] = False

    # Sample background pixels for k-means 5 dominant colors
    px = rgb[bg_mask]
    if len(px) < 500:
        px = rgb.reshape(-1, 3)
    if len(px) > 12000:
        idx = np.linspace(0, len(px) - 1, 12000, dtype=int)
        px = px[idx]
    Z = px.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, labels, centers = cv2.kmeans(Z, 5, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=5)
    order = np.argsort(-counts)
    dominant = []
    for k in order:
        c = centers[k]
        share = round(float(counts[k] / max(1, len(labels))), 3)
        dominant.append({"hex": rgb_to_hex(c), "share": share})
    primary_rgb = centers[order[0]]
    # Distance to nearest brand palette color (0..441)
    brand_dist = round(float(np.min(np.linalg.norm(BRAND_PALETTE_RGB - primary_rgb, axis=1))), 1)

    # Light / mid / dark tone
    bg_lums = lum_array(px)
    med_lum = float(np.median(bg_lums))
    tone = "dark" if med_lum < 0.22 else ("light" if med_lum > 0.62 else "mid")

    # Gradient angle / top-vs-bottom lum diff
    top_l = float(np.median(lum_array(rgb[:max(4, H // 5), :])))
    bot_l = float(np.median(lum_array(rgb[int(H * 0.8):, :])))
    left_l = float(np.median(lum_array(rgb[:, :max(4, W // 5)])))
    right_l = float(np.median(lum_array(rgb[:, int(W * 0.8):])))
    grad_mag = round(math.hypot(bot_l - top_l, right_l - left_l), 3)
    grad_angle = round(math.degrees(math.atan2(bot_l - top_l, right_l - left_l)), 1) if grad_mag > 0.05 else 0.0

    # Edge density (busyness)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = round(float(np.mean(edges[bg_mask] > 0)) if np.any(bg_mask) else float(np.mean(edges > 0)), 4)

    # Coarse grid (12 x 20) for largest calm rectangle & subject bbox
    gw, gh = 12, 20
    busy_grid = np.zeros((gh, gw), dtype=np.float32)
    for r in range(gh):
        for c in range(gw):
            y0, y1 = int(r * H / gh), int((r + 1) * H / gh)
            x0, x1 = int(c * W / gw), int((c + 1) * W / gw)
            busy_grid[r, c] = float(np.mean(edges[y0:y1, x0:x1] > 0))
    calm_thresh = min(0.06, max(0.015, float(np.percentile(busy_grid, 45))))
    calm = busy_grid <= calm_thresh
    # Largest calm rectangle (histogram algorithm)
    best_area, best_rect = 0, [0.0, 0.0, 0.0, 0.0]
    heights = np.zeros(gw, dtype=int)
    for r in range(gh):
        heights = np.where(calm[r], heights + 1, 0)
        for c in range(gw):
            h_min = int(heights[c])
            if h_min == 0:
                continue
            for c2 in range(c, gw):
                h_min = min(h_min, int(heights[c2]))
                if h_min == 0:
                    break
                area = h_min * (c2 - c + 1)
                if area > best_area:
                    best_area = area
                    best_rect = [
                        round(c / gw * 100.0, 1),
                        round((r - h_min + 1) / gh * 100.0, 1),
                        round((c2 - c + 1) / gw * 100.0, 1),
                        round(h_min / gh * 100.0, 1),
                    ]

    # Subject bbox (cells above busy threshold)
    busy_mask = busy_grid > max(0.04, float(np.percentile(busy_grid, 65)))
    by_i, bx_i = np.where(busy_mask)
    if len(by_i) > 0:
        sx0, sy0 = int(bx_i.min()), int(by_i.min())
        sx1, sy1 = int(bx_i.max()) + 1, int(by_i.max()) + 1
        subj_bbox = [round(sx0 / gw * 100, 1), round(sy0 / gh * 100, 1), round((sx1 - sx0) / gw * 100, 1), round((sy1 - sy0) / gh * 100, 1)]
        subj_share = round(float(np.mean(busy_mask)) * 100.0, 1)
        bleeds = sx0 == 0 or sy0 == 0 or sx1 == gw or sy1 == gh
    else:
        subj_bbox, subj_share, bleeds = [0.0, 0.0, 0.0, 0.0], 0.0, False

    # Vignette: center luminance minus corner luminance
    corner_l = float(np.mean([
        np.median(lum_array(rgb[:H // 8, :W // 8])),
        np.median(lum_array(rgb[:H // 8, -W // 8:])),
        np.median(lum_array(rgb[-H // 8:, :W // 8])),
        np.median(lum_array(rgb[-H // 8:, -W // 8:])),
    ]))
    center_l = float(np.median(lum_array(rgb[H // 3:2 * H // 3, W // 3:2 * W // 3])))
    vignette = round(center_l - corner_l, 3)

    # Border / frame detection: outer 4% band contrast vs inner 10%
    border_thick = 0.0
    border_hex = None
    outer_edges = [
        rgb[:max(2, int(H * 0.03)), :],
        rgb[-max(2, int(H * 0.03)):, :],
        rgb[:, :max(2, int(W * 0.03))],
        rgb[:, -max(2, int(W * 0.03)):],
    ]
    outer_med = np.median(np.concatenate([e.reshape(-1, 3) for e in outer_edges], axis=0), axis=0)
    inner_med = np.median(rgb[int(H * 0.08):int(H * 0.14), int(W * 0.08):int(W * 0.92)].reshape(-1, 3), axis=0)
    if float(np.linalg.norm(outer_med - inner_med)) > 35.0:
        for t in range(1, int(W * 0.06)):
            col_l = np.median(rgb[int(H * 0.2):int(H * 0.8), t], axis=0)
            col_r = np.median(rgb[int(H * 0.2):int(H * 0.8), W - 1 - t], axis=0)
            if float(np.linalg.norm(col_l - outer_med)) < 32.0 and float(np.linalg.norm(col_r - outer_med)) < 32.0:
                border_thick = t / W * 100.0
            else:
                break
        if border_thick >= 0.4:
            border_hex = rgb_to_hex(outer_med)
        else:
            border_thick = 0.0

    # Ground kind classification (catalog hint + CV signal)
    c_low = catalog_bg.lower()
    if "duotone" in c_low or "tinted photo" in c_low:
        ground_kind = "duotone_photo"
    elif "illustration" in c_low or "vector" in c_low or "flat" in c_low and "photo" not in c_low and "gradient" not in c_low:
        ground_kind = "flat_vector_illustration" if ("illustration" in c_low or "vector" in c_low) else "flat"
    elif "photo" in c_low and ("people" in c_low or "portrait" in c_low or "crowd" in c_low or "athlete" in c_low):
        ground_kind = "people_photo_led"
    elif "photo" in c_low:
        ground_kind = "photographic_scene"
    elif "texture" in c_low or "pattern" in c_low or "halftone" in c_low:
        ground_kind = "pattern_texture"
    elif "gradient" in c_low:
        ground_kind = "gradient"
    else:
        # Pure CV fallback
        if edge_density < 0.012 and grad_mag < 0.08:
            ground_kind = "flat"
        elif edge_density < 0.025 and grad_mag >= 0.08:
            ground_kind = "gradient"
        elif edge_density >= 0.055:
            ground_kind = "photographic_scene"
        else:
            ground_kind = "flat_vector_illustration"

    return {
        "ground_kind": ground_kind,
        "tone": tone,
        "median_luminance": round(med_lum, 3),
        "dominant_colors": dominant,
        "primary_hex": dominant[0]["hex"],
        "colour_temp": colour_temperature(primary_rgb),
        "brand_palette_distance": brand_dist,
        "gradient_magnitude": grad_mag,
        "gradient_angle_deg": grad_angle,
        "edge_density": edge_density,
        "largest_calm_rect_pct": best_rect,
        "largest_calm_share_pct": round(best_area / (gw * gh) * 100.0, 1),
        "subject_bbox_pct": subj_bbox,
        "subject_share_pct": subj_share,
        "subject_bleeds_edge": bleeds,
        "vignette_strength": vignette,
        "has_border_frame": border_thick >= 0.4,
        "border_thickness_pct": round(border_thick, 2),
        "border_hex": border_hex,
    }


# ---- 1D. COMPOSITION & GROUPING -----------------------------------------------------------------

def extract_composition(
    bgr: np.ndarray,
    text_info: dict[str, Any],
    logo_info: dict[str, Any],
    bg_info: dict[str, Any],
    catalog_layout: str = "",
    catalog_hero: str = "",
) -> dict[str, Any]:
    blocks = text_info["blocks"]
    if blocks:
        min_x = min(b["box"][0] for b in blocks)
        max_x = max(b["box"][0] + b["box"][2] for b in blocks)
        min_y = min(b["box"][1] for b in blocks)
        max_y = max(b["box"][1] + b["box"][3] for b in blocks)
    else:
        min_x, max_x, min_y, max_y = 5.0, 95.0, 10.0, 90.0

    # Group OCR lines vertically (gap > 2.8% of H starts a new group)
    sorted_b = sorted(blocks, key=lambda b: b["box"][1])
    groups: list[list[dict[str, Any]]] = []
    for b in sorted_b:
        if not groups or b["box"][1] - max(g["box"][1] + g["box"][3] for g in groups[-1]) > 2.8:
            groups.append([b])
        else:
            groups[-1].append(b)
    intra_gaps = []
    inter_gaps = []
    for g in groups:
        gs = sorted(g, key=lambda b: b["box"][1])
        for a, b in zip(gs, gs[1:]):
            intra_gaps.append(max(0.0, b["box"][1] - (a["box"][1] + a["box"][3])))
    for g1, g2 in zip(groups, groups[1:]):
        b1 = max(x["box"][1] + x["box"][3] for x in g1)
        t2 = min(x["box"][1] for x in g2)
        inter_gaps.append(max(0.0, t2 - b1))

    # Whitespace share: % of grid with no OCR, no logo, and low edge density
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    occ = np.zeros((20, 12), dtype=bool)
    for b in blocks:
        bx, by, bw, bh = b["box"]
        occ[max(0, int(by / 5)):min(20, int((by + bh) / 5) + 1), max(0, int(bx / 100 * 12)):min(12, int((bx + bw) / 100 * 12) + 1)] = True
    if logo_info["box_pct"]:
        lx, ly, lw, lh = logo_info["box_pct"]
        occ[max(0, int(ly / 5)):min(20, int((ly + lh) / 5) + 1), max(0, int(lx / 100 * 12)):min(12, int((lx + lw) / 100 * 12) + 1)] = True
    empty_rows = [not np.any(occ[r]) for r in range(20)]
    max_empty_band = 0
    cur = 0
    for e in empty_rows:
        cur = cur + 1 if e else 0
        max_empty_band = max(max_empty_band, cur)
    whitespace_pct = round(float(np.mean(~occ)) * 100.0, 1)

    # Hero type classification
    ch_low = catalog_hero.lower()
    if any(k in ch_low for k in ("portrait", "headshot", "speaker", "guest", "person", "athlete", "team")):
        hero_type = "portrait"
    elif "illustration" in ch_low or "vector" in ch_low or "drawing" in ch_low:
        hero_type = "illustration"
    elif "photo" in ch_low:
        hero_type = "photo"
    elif "headline" in ch_low or "type" in ch_low or "text" in ch_low or bg_info["ground_kind"] in ("flat", "gradient"):
        hero_type = "type_only"
    elif bg_info["subject_share_pct"] < 15.0:
        hero_type = "type_only"
    else:
        hero_type = "photo"

    # Composition class
    cl_low = catalog_layout.lower()
    if "split" in cl_low or "two-col" in cl_low or "two column" in cl_low or "column" in cl_low:
        comp_class = "split"
    elif "bleed" in cl_low or bg_info["subject_bleeds_edge"] and bg_info["subject_share_pct"] > 50.0:
        comp_class = "bleed"
    elif "band" in cl_low or "panel" in cl_low or bg_info["has_border_frame"]:
        comp_class = "banded"
    elif "centr" in cl_low or "center" in cl_low or logo_info["alignment"] == "center":
        comp_class = "centred"
    elif "offset" in cl_low or "asym" in cl_low:
        comp_class = "offset"
    else:
        comp_class = "stack"

    # Decorative device count heuristic: border + corner accents + rules
    deco = 0
    if bg_info["has_border_frame"]:
        deco += 1
    if logo_info["header_strip_height_pct"] >= 4.0:
        deco += 1
    if text_info["emphasis_count"] >= 1:
        deco += 1

    # Info priority (top 3 roles by eq_pt_1080)
    rs = text_info["role_summary"]
    priority = [k for k, _ in sorted(rs.items(), key=lambda kv: -kv[1]["eq_pt_1080"])[:3]]

    return {
        "hero_type": hero_type,
        "composition_class": comp_class,
        "num_alignment_axes": text_info["num_axes"],
        "group_count": len(groups),
        "inter_group_gap_pct": round(float(np.median(inter_gaps)), 2) if inter_gaps else 0.0,
        "intra_group_gap_pct": round(float(np.median(intra_gaps)), 2) if intra_gaps else 0.0,
        "margins_pct": {
            "top": round(min_y, 2),
            "bottom": round(max(0.0, 100.0 - max_y), 2),
            "left": round(min_x, 2),
            "right": round(max(0.0, 100.0 - max_x), 2),
        },
        "whitespace_share_pct": whitespace_pct,
        "max_empty_band_pct": round(max_empty_band / 20.0 * 100.0, 1),
        "deco_device_count": deco,
        "emphasis_count": text_info["emphasis_count"],
        "info_priority": priority,
    }


def extract_poster(
    path: Path,
    *,
    poster_id: str | None = None,
    catalog_row: dict[str, str] | None = None,
    ocr_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract all normalised design features from a single poster image."""
    cat = catalog_row or {}
    pid = poster_id or path.stem
    bgr, (orig_w, orig_h) = _load_bgr_scaled(path, max_dim=1080)
    cache_path = None
    if ocr_cache_dir is not None:
        h = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
        cache_path = ocr_cache_dir / f"{h}.json"
    ocr_items = _run_ocr(bgr, cache_path=cache_path)
    full_text = " ".join(it["text"] for it in ocr_items)
    logo = extract_logos(bgr, ocr_items)
    text_info = extract_text_blocks(bgr, ocr_items, logo["box_pct"])
    bg = extract_background(bgr, ocr_items, logo["box_pct"], catalog_bg=cat.get("background", ""))
    comp = extract_composition(
        bgr, text_info, logo, bg,
        catalog_layout=cat.get("layout", ""),
        catalog_hero=cat.get("hero", ""),
    )
    genre = map_genre(cat.get("type", ""), full_text, path.name)

    # Reconstructed brief flags
    roles_present = sorted(text_info["role_summary"].keys())
    speaker_names = [b["text"] for b in text_info["blocks"] if b["role"] == "speaker_name"]
    has_photo = bg["ground_kind"] in ("photographic_scene", "duotone_photo", "people_photo_led") or comp["hero_type"] in ("photo", "portrait")
    has_qr = bool(re.search(r"\b(?:qr|scan)\b", full_text, re.I)) or "qr" in cat.get("details_shown", "").lower()

    # Key type ratios
    rs = text_info["role_summary"]
    title_pt = rs.get("title", {}).get("eq_pt_1080")
    body_candidates = [rs[r]["eq_pt_1080"] for r in ("description", "list", "contact", "venue", "footer") if r in rs]
    body_pt = float(np.median(body_candidates)) if body_candidates else None
    title_to_body_ratio = round(title_pt / max(1.0, body_pt), 2) if (title_pt and body_pt) else None

    return {
        "id": pid,
        "path": str(path),
        "orig_width": orig_w,
        "orig_height": orig_h,
        "aspect": round(orig_w / max(1, orig_h), 3),
        "genre": genre,
        "reconstructed_brief": {
            "fields_present": roles_present,
            "num_speakers_est": len(speaker_names),
            "has_photo": has_photo,
            "has_date": "date" in roles_present,
            "has_time": "time" in roles_present,
            "has_venue": "venue" in roles_present,
            "has_qr": has_qr,
            "has_cta": "cta" in roles_present,
            "has_long_desc": any(b["chars"] >= 80 for b in text_info["blocks"]),
            "num_list_items": rs.get("list", {}).get("count", 0),
            "total_chars": text_info["total_chars"],
        },
        "logo": logo,
        "type": {
            "role_summary": rs,
            "title_pt_1080": title_pt,
            "body_pt_1080": round(body_pt, 1) if body_pt else None,
            "title_to_body_ratio": title_to_body_ratio,
            "title_font_match": text_info["title_font_match"],
            "title_font_conf": text_info["title_font_conf"],
            "num_axes": text_info["num_axes"],
            "avg_text_contrast": text_info["avg_text_contrast"],
            "total_chars": text_info["total_chars"],
        },
        "background": bg,
        "composition": comp,
        "decision_record": {
            "genre": genre,
            "hero_type": comp["hero_type"],
            "ground_kind": bg["ground_kind"],
            "composition_class": comp["composition_class"],
            "colour_temp": bg["colour_temp"],
            "tone": bg["tone"],
            "type_voice": text_info["title_font_match"],
            "info_priority": comp["info_priority"],
        },
    }


def feature_vector(rec: dict[str, Any]) -> np.ndarray:
    """Numeric feature vector for Novelty (nearest-handmade-poster distance) checks."""
    logo = rec.get("logo") or {}
    tp = rec.get("type") or {}
    bg = rec.get("background") or {}
    co = rec.get("composition") or {}
    m = co.get("margins_pct") or {}
    return np.array([
        float(logo.get("width_pct") or 0.0) / 100.0,
        float(logo.get("top_margin_pct") or 0.0) / 100.0,
        float(tp.get("title_pt_1080") or 0.0) / 160.0,
        float(tp.get("title_to_body_ratio") or 1.0) / 6.0,
        float(bg.get("median_luminance") or 0.5),
        float(bg.get("edge_density") or 0.0) * 10.0,
        float(bg.get("subject_share_pct") or 0.0) / 100.0,
        float(bg.get("largest_calm_share_pct") or 0.0) / 100.0,
        float(co.get("whitespace_share_pct") or 0.0) / 100.0,
        float(co.get("inter_group_gap_pct") or 0.0) / 20.0,
        float(co.get("num_alignment_axes") or 1.0) / 6.0,
        float(m.get("left") or 0.0) / 20.0,
    ], dtype=np.float64)
