"""Phases 0-3: Inventory, extract, aggregate, derive rules + LOO hold-out test.

Outputs:
  - data/design_priors_cache/corpus_features.json  (per-poster extracted records)
  - data/design_priors.json                        (machine-readable priors, tables, LOO results)
  - docs/design_rules.md                           (evidence-backed design rules + do-not-use list)
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poster_agent.design_extractor import GENRE_CANON, extract_poster, feature_vector

DESIGNER_DIR = ROOT / "data/samples/designer_posters"
CATALOG_DIR = ROOT / "data/samples/catalog_posters"
CATALOG_CSV = CATALOG_DIR / "poster_catalog.csv"
CACHE_DIR = ROOT / "data/design_priors_cache"
OCR_CACHE_DIR = CACHE_DIR / "ocr"
CORPUS_JSON = CACHE_DIR / "corpus_features.json"
PRIORS_JSON = ROOT / "data/design_priors.json"
RULES_MD = ROOT / "docs/design_rules.md"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _sha256_prefix(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_catalog_rows() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if not CATALOG_CSV.exists():
        return rows
    with CATALOG_CSV.open("r", encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            fn = (r.get("file") or "").strip()
            if fn:
                rows[fn.lower()] = r
    return rows


def collect_corpus() -> tuple[list[dict[str, Any]], int]:
    """Return deduplicated poster entries and duplicate count skipped."""
    cat_rows = load_catalog_rows()
    entries: list[dict[str, Any]] = []
    seen_hash: set[str] = set()
    dups = 0
    for src_label, base in (("designer", DESIGNER_DIR), ("catalog", CATALOG_DIR)):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            digest = _sha256_prefix(p)
            if digest in seen_hash:
                dups += 1
                continue
            seen_hash.add(digest)
            entries.append({
                "id": f"{src_label}__{p.stem}",
                "source": src_label,
                "path": p,
                "catalog_row": cat_rows.get(p.name.lower()),
            })
    return entries, dups


def _num_stats(vals: list[float]) -> dict[str, float | int] | None:
    clean = [float(v) for v in vals if v is not None and not np.isnan(float(v))]
    if not clean:
        return None
    arr = np.array(clean, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "median": round(float(np.median(arr)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
    }


def _mode_dist(vals: list[str]) -> dict[str, Any]:
    clean = [str(v) for v in vals if v and v != "unknown"]
    if not clean:
        return {"n": 0, "dist": {}, "top": None, "top_pct": 0.0}
    c = Counter(clean)
    n = len(clean)
    top_k, top_v = c.most_common(1)[0]
    return {
        "n": n,
        "dist": {k: round(v / n, 3) for k, v in c.most_common()},
        "top": top_k,
        "top_pct": round(top_v / n * 100.0, 1),
    }


def _extract_metric(rec: dict[str, Any], path: str) -> float | None:
    cur: Any = rec
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    if isinstance(cur, (int, float)) and not isinstance(cur, bool):
        return float(cur)
    return None


def _loo_holdout(records: list[dict[str, Any]], metric_path: str) -> dict[str, Any]:
    """Leave-one-out test: build [P10, P90] leaving each poster out, check containment."""
    pairs = [(r["id"], _extract_metric(r, metric_path)) for r in records]
    valid = [(pid, v) for pid, v in pairs if v is not None]
    n = len(valid)
    if n < 3:
        return {"n": n, "loo_pass_pct": 0.0, "passed": False}
    hits = 0
    for i in range(n):
        v = valid[i][1]
        others = [valid[j][1] for j in range(n) if j != i]
        lo, hi = float(np.percentile(others, 10)), float(np.percentile(others, 90))
        # Small 5% relative margin for rounding/quantization
        pad = max(0.5, (hi - lo) * 0.05)
        if lo - pad <= v <= hi + pad:
            hits += 1
    pct = round(hits / n * 100.0, 1)
    return {"n": n, "loo_pass_pct": pct, "passed": pct >= 60.0}


def build_priors(records: list[dict[str, Any]], skipped: list[str], dups: int) -> tuple[dict[str, Any], str]:
    total = len(records)
    by_genre: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_genre[r["genre"]].append(r)
    genre_counts = {g: len(by_genre.get(g, [])) for g in GENRE_CANON}
    low_conf_genres = [g for g, c in genre_counts.items() if c < 3]

    # Core numeric metrics to track universally and per genre
    METRICS = [
        ("logo.width_pct", "Logo width (% of canvas W)"),
        ("logo.height_pct", "Logo height (% of canvas H)"),
        ("logo.top_margin_pct", "Logo top margin (% of canvas H)"),
        ("logo.left_margin_pct", "Logo left margin (% of canvas W)"),
        ("logo.gap_to_next_pct", "Gap below logo (% of canvas H)"),
        ("type.title_pt_1080", "Title size (eq pt on 1080w)"),
        ("type.body_pt_1080", "Body size (eq pt on 1080w)"),
        ("type.title_to_body_ratio", "Title-to-body size ratio"),
        ("type.avg_text_contrast", "Median text contrast ratio"),
        ("type.num_axes", "Alignment axes count"),
        ("background.median_luminance", "Background median luminance"),
        ("background.edge_density", "Background edge density"),
        ("background.subject_share_pct", "Subject share (% of canvas)"),
        ("background.largest_calm_share_pct", "Largest calm rectangle (% of canvas)"),
        ("background.brand_palette_distance", "Primary color distance to brand palette"),
        ("composition.whitespace_share_pct", "Whitespace share (% of canvas)"),
        ("composition.max_empty_band_pct", "Max empty horizontal band (% of H)"),
        ("composition.inter_group_gap_pct", "Inter-group vertical gap (% of H)"),
        ("composition.intra_group_gap_pct", "Intra-group vertical gap (% of H)"),
        ("composition.margins_pct.top", "Content top margin (% of H)"),
        ("composition.margins_pct.bottom", "Content bottom margin (% of H)"),
        ("composition.margins_pct.left", "Content left margin (% of W)"),
        ("composition.margins_pct.right", "Content right margin (% of W)"),
        ("composition.deco_device_count", "Decorative device count"),
    ]

    # Universal stats + LOO hold-out
    universal_stats: dict[str, Any] = {}
    universal_rules: list[dict[str, Any]] = []
    do_not_use: list[dict[str, Any]] = []

    for mpath, label in METRICS:
        vals = [_extract_metric(r, mpath) for r in records]
        st = _num_stats([v for v in vals if v is not None])
        if not st:
            continue
        loo = _loo_holdout(records, mpath)
        st["loo_pass_pct"] = loo["loo_pass_pct"]
        st["loo_passed"] = loo["passed"]
        universal_stats[mpath] = st
        ex_ids = [r["id"] for r in records if _extract_metric(r, mpath) is not None][:3]
        rule_entry = {
            "scope": "universal",
            "metric": mpath,
            "label": label,
            "stat": f"P10={st['p10']}, median={st['median']}, P90={st['p90']}",
            "n": st["n"],
            "support_pct": loo["loo_pass_pct"],
            "examples": ex_ids,
        }
        if st["n"] >= 3 and loo["passed"]:
            universal_rules.append(rule_entry)
        else:
            rule_entry["reason"] = f"n={st['n']} or LOO hold-out={loo['loo_pass_pct']}% < 60%"
            do_not_use.append(rule_entry)

    # Role-based type scale table
    roles = ("title", "eyebrow", "tagline", "description", "list", "date", "time", "venue", "speaker_name", "speaker_role", "cta", "contact", "footer")
    type_scale: dict[str, Any] = {}
    for role in roles:
        rs = [r["type"]["role_summary"][role] for r in records if role in (r["type"].get("role_summary") or {})]
        if not rs:
            continue
        type_scale[role] = {
            "n": len(rs),
            "eq_pt_1080": _num_stats([x["eq_pt_1080"] for x in rs]),
            "cap_pct_w": _num_stats([x["cap_pct_w"] for x in rs]),
            "chars_per_line": _num_stats([x["chars_per_line"] for x in rs]),
            "case": _mode_dist([x["case"] for x in rs]),
            "weight": _mode_dist([x["weight"] for x in rs]),
            "align": _mode_dist([x["align"] for x in rs]),
            "contrast": _num_stats([x["contrast"] for x in rs]),
            "top_colors": [k for k, _ in Counter(x["text_hex"] for x in rs).most_common(4)],
        }

    # Conditional Logo Rules (light vs dark bg behind logo)
    logo_on_light = [r["logo"] for r in records if r["logo"]["detected"] and r["logo"]["bg_luminance"] >= 0.55]
    logo_on_dark = [r["logo"] for r in records if r["logo"]["detected"] and r["logo"]["bg_luminance"] < 0.45]
    logo_table = {
        "overall": {
            "detected_n": sum(1 for r in records if r["logo"]["detected"]),
            "total_n": total,
            "variant": _mode_dist([r["logo"]["variant"] for r in records if r["logo"]["detected"]]),
            "alignment": _mode_dist([r["logo"]["alignment"] for r in records if r["logo"]["detected"]]),
            "color_mode": _mode_dist([r["logo"]["color_mode"] for r in records if r["logo"]["detected"]]),
            "width_pct": _num_stats([r["logo"]["width_pct"] for r in records if r["logo"]["width_pct"] is not None]),
            "height_pct": _num_stats([r["logo"]["height_pct"] for r in records if r["logo"]["height_pct"] is not None]),
            "top_margin_pct": _num_stats([r["logo"]["top_margin_pct"] for r in records if r["logo"]["top_margin_pct"] is not None]),
            "left_margin_pct": _num_stats([r["logo"]["left_margin_pct"] for r in records if r["logo"]["left_margin_pct"] is not None]),
            "header_strip_share_pct": round(sum(1 for r in records if r["logo"]["header_strip_height_pct"] >= 4.0) / max(1, total) * 100.0, 1),
            "header_strip_height_pct": _num_stats([r["logo"]["header_strip_height_pct"] for r in records if r["logo"]["header_strip_height_pct"] >= 4.0]),
            "partner_row_share_pct": round(sum(1 for r in records if r["logo"]["partner_row"]) / max(1, total) * 100.0, 1),
        },
        "on_light_bg": {
            "n": len(logo_on_light),
            "color_mode": _mode_dist([l["color_mode"] for l in logo_on_light]),
            "variant": _mode_dist([l["variant"] for l in logo_on_light]),
        },
        "on_dark_bg": {
            "n": len(logo_on_dark),
            "color_mode": _mode_dist([l["color_mode"] for l in logo_on_dark]),
            "variant": _mode_dist([l["variant"] for l in logo_on_dark]),
        },
    }

    # Per-genre priors & decision table
    genre_priors: dict[str, Any] = {}
    decision_table: dict[str, Any] = {}
    genre_rules: list[dict[str, Any]] = []
    for g in GENRE_CANON:
        recs = by_genre.get(g, [])
        n = len(recs)
        conf = "high" if n >= 10 else ("medium" if n >= 3 else "low")
        if n == 0:
            genre_priors[g] = {"n": 0, "confidence": "low"}
            continue
        hero_d = _mode_dist([r["composition"]["hero_type"] for r in recs])
        ground_d = _mode_dist([r["background"]["ground_kind"] for r in recs])
        comp_d = _mode_dist([r["composition"]["composition_class"] for r in recs])
        tone_d = _mode_dist([r["background"]["tone"] for r in recs])
        temp_d = _mode_dist([r["background"]["colour_temp"] for r in recs])
        font_d = _mode_dist([r["type"]["title_font_match"] for r in recs if r["type"]["title_font_conf"] >= 0.25])
        metric_ranges: dict[str, Any] = {}
        for mpath, _ in METRICS:
            st = _num_stats([_extract_metric(r, mpath) for r in recs if _extract_metric(r, mpath) is not None])
            if st:
                metric_ranges[mpath] = st
        genre_priors[g] = {
            "n": n,
            "confidence": conf,
            "hero_type": hero_d,
            "ground_kind": ground_d,
            "composition_class": comp_d,
            "tone": tone_d,
            "colour_temp": temp_d,
            "type_voice": font_d,
            "metrics": metric_ranges,
        }
        decision_table[g] = {
            "n": n,
            "confidence": conf,
            "hero_type": hero_d["dist"],
            "ground_kind": ground_d["dist"],
            "composition_class": comp_d["dist"],
            "tone": tone_d["dist"],
            "colour_temp": temp_d["dist"],
            "top_type_voice": font_d["top"],
        }
        # Genre-conditional categorical rules (keep only n>=3 and support>=60%)
        for fname, dist in (("hero_type", hero_d), ("ground_kind", ground_d), ("composition_class", comp_d), ("tone", tone_d)):
            if n >= 3 and dist["top"] and dist["top_pct"] >= 60.0:
                genre_rules.append({
                    "scope": f"genre={g}",
                    "metric": fname,
                    "stat": f"{dist['top']} ({dist['top_pct']}%)",
                    "n": dist["n"],
                    "support_pct": dist["top_pct"],
                    "examples": [r["id"] for r in recs][:3],
                })

    # Conditional: with speaker photos vs without
    with_photo = [r for r in records if r["reconstructed_brief"]["has_photo"]]
    no_photo = [r for r in records if not r["reconstructed_brief"]["has_photo"]]
    bg_decision = {
        "with_photo": {"n": len(with_photo), "ground_kind": _mode_dist([r["background"]["ground_kind"] for r in with_photo])},
        "no_photo": {"n": len(no_photo), "ground_kind": _mode_dist([r["background"]["ground_kind"] for r in no_photo])},
    }

    # Missing logo assets report
    missing_logo_assets = [
        {"asset": "KUMARAGURU Institutions wordmark (dark/coloured, transparent PNG)", "reason": "Used heavily in designer_posters/; brands/kct/logos/ only has rectangle.png & quadrangle.png crest lockups."},
        {"asset": "KUMARAGURU Institutions wordmark (white knock-out, transparent PNG)", "reason": "Needed for dark grounds without relying on chroma-key fallback."},
        {"asset": "KCT crest lockup (white knock-out, transparent PNG)", "reason": "Only opaque/light rectangle.png exists; dark grounds currently rely on _keyed_white_logo() fallback."},
        {"asset": "KCLAS & KCTBS white knock-out logos (transparent PNG)", "reason": "Needed when institution posters use dark photographic or gradient grounds."},
    ]

    # Store compact feature vectors for Phase 4.6 Novelty check
    novelty_vectors = [
        {"id": r["id"], "genre": r["genre"], "vec": [round(float(x), 4) for x in feature_vector(r)]}
        for r in records
    ]
    # Compute corpus median NN distance to calibrate novelty threshold
    vecs = np.array([nv["vec"] for nv in novelty_vectors], dtype=np.float64)
    nn_dists = []
    for i in range(len(vecs)):
        d = np.linalg.norm(vecs - vecs[i], axis=1)
        d[i] = np.inf
        nn_dists.append(float(np.min(d)))
    novelty_threshold = round(float(np.percentile(nn_dists, 10)), 4) if nn_dists else 0.15

    priors = {
        "meta": {
            "corpus_size": total,
            "duplicates_removed": dups,
            "skipped_corrupt": skipped,
            "semantic_source": "poster_catalog.csv + deterministic CV/OCR (Ollama qwen3-vl unreachable at 10.1.59.67:11434)",
            "genre_counts": genre_counts,
            "low_confidence_genres": low_conf_genres,
            "novelty_nn_p10_threshold": novelty_threshold,
            "legibility_floors_pt_1080": {"body": 20.0, "label": 18.0, "caption": 18.0, "title": 56.0},
        },
        "logo_table": logo_table,
        "type_scale": type_scale,
        "universal_stats": universal_stats,
        "bg_decision": bg_decision,
        "genre_priors": genre_priors,
        "decision_table": decision_table,
        "missing_logo_assets": missing_logo_assets,
        "rules_universal": universal_rules,
        "rules_genre": genre_rules,
        "do_not_use": do_not_use,
        "novelty_vectors": novelty_vectors,
    }

    # Build docs/design_rules.md
    lines = [
        "# Corpus-Derived Design Rules (`design-priors`)",
        "",
        f"> **Corpus:** {total} unique handmade posters ({dups} exact duplicates removed, {len(skipped)} unreadable skipped).  ",
        "> **Semantic source:** `poster_catalog.csv` + deterministic CV/RapidOCR extraction (`Ollama qwen3-vl` at `10.1.59.67:11434` was unreachable during extraction).  ",
        "> **Rule filter:** Kept only when `n >= 3`, `support >= 60%`, and leave-one-out (LOO) hold-out pass rate `>= 60%`.",
        "",
        "## 1. Corpus Coverage by Genre",
        "",
        "| Genre | Posters (`n`) | Confidence |",
        "|---|---:|---|",
    ]
    for g in GENRE_CANON:
        c = genre_counts[g]
        conf = "high" if c >= 10 else ("medium" if c >= 3 else "**low**")
        lines.append(f"| `{g}` | {c} | {conf} |")

    lines += [
        "",
        "## 2. Universal Rules (LOO Hold-Out Verified)",
        "",
        "| Metric | P10 | Median | P90 | `n` | LOO Hold-Out % | Example IDs |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in universal_rules:
        st = universal_stats[r["metric"]]
        exs = ", ".join(f"`{e}`" for e in r["examples"][:2])
        lines.append(f"| {r['label']} (`{r['metric']}`) | {st['p10']} | {st['median']} | {st['p90']} | {st['n']} | {r['support_pct']}% | {exs} |")

    lines += [
        "",
        "## 3. Logo Rules & Missing Assets",
        "",
        f"- Detected logo in **{logo_table['overall']['detected_n']} / {total}** posters.",
        f"- Header strip used in **{logo_table['overall']['header_strip_share_pct']}%** of posters; partner logo row in **{logo_table['overall']['partner_row_share_pct']}%**.",
        f"- On **light** grounds (`n={logo_table['on_light_bg']['n']}`): dominant mode = `{logo_table['on_light_bg']['color_mode']['top']}` ({logo_table['on_light_bg']['color_mode']['top_pct']}%).",
        f"- On **dark** grounds (`n={logo_table['on_dark_bg']['n']}`): dominant mode = `{logo_table['on_dark_bg']['color_mode']['top']}` ({logo_table['on_dark_bg']['color_mode']['top_pct']}%).",
        "",
        "### Missing Logo Assets in `brands/`",
    ]
    for ma in missing_logo_assets:
        lines.append(f"- **{ma['asset']}**: {ma['reason']}")

    lines += [
        "",
        "## 4. Type-Scale Table (Equivalent `pt` on 1080px-wide Canvas)",
        "",
        "| Role | `n` | P10 pt | Median pt | P90 pt | Chars/line (med) | Case | Weight | Align |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for role, ts in type_scale.items():
        pt = ts["eq_pt_1080"]
        ch = ts["chars_per_line"]
        if not pt:
            continue
        lines.append(
            f"| `{role}` | {ts['n']} | {pt['p10']} | {pt['median']} | {pt['p90']} | "
            f"{ch['median'] if ch else '-'} | {ts['case']['top']} | {ts['weight']['top']} | {ts['align']['top']} |"
        )

    lines += [
        "",
        "## 5. Genre-Conditional Rules (`n >= 3`, `support >= 60%`)",
        "",
        "| Scope | Feature | Dominant Value | `n` | Support % |",
        "|---|---|---|---:|---:|",
    ]
    for r in genre_rules:
        lines.append(f"| `{r['scope']}` | `{r['metric']}` | {r['stat']} | {r['n']} | {r['support_pct']}% |")

    lines += [
        "",
        "## 6. Previous Guesses vs. Corpus Reality",
        "",
        "| Parameter | Old Guess | Corpus P10–P90 (Median) | Verdict |",
        "|---|---|---|---|",
    ]
    tbr = universal_stats.get("type.title_to_body_ratio")
    if tbr:
        lines.append(f"| Title-to-body ratio | `3.0x` hard floor | `{tbr['p10']}x – {tbr['p90']}x` (med `{tbr['median']}x`) | **Corpus wins** (soften 3.0x floor to P10 or legibility floor) |")
    subj = universal_stats.get("background.subject_share_pct")
    if subj:
        lines.append(f"| Dominant hero share | `25%` fixed | `{subj['p10']}% – {subj['p90']}%` (med `{subj['median']}%`) | **Corpus wins** |")
    ws = universal_stats.get("composition.whitespace_share_pct")
    if ws:
        lines.append(f"| Whitespace share | `45%` err / `32%` warn | `{ws['p10']}% – {ws['p90']}%` (med `{ws['median']}%`) | **Corpus wins** |")
    ml = universal_stats.get("composition.margins_pct.left")
    if ml:
        lines.append(f"| Left margin | `4.5%` fixed | `{ml['p10']}% – {ml['p90']}%` (med `{ml['median']}%`) | **Corpus calibrated** |")

    lines += [
        "",
        "## 7. Do Not Use (Failed `n >= 3` or LOO Hold-Out `< 60%`)",
        "",
    ]
    if do_not_use:
        for d in do_not_use:
            lines.append(f"- `{d['metric']}` ({d['scope']}): {d['reason']}")
    else:
        lines.append("- None (all tracked universal metrics passed LOO hold-out `>= 60%`).")

    if low_conf_genres:
        lines.append("")
        lines.append("### Low-Confidence Genres (`n < 3`)")
        for g in low_conf_genres:
            lines.append(f"- `{g}` (`n={genre_counts[g]}`): treat as low confidence.")

    return priors, "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.time()
    entries, dups = collect_corpus()
    print(f"Inventory: {len(entries)} unique posters ({dups} duplicates skipped)")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    skipped: list[str] = []

    for idx, e in enumerate(entries, 1):
        try:
            rec = extract_poster(
                e["path"],
                poster_id=e["id"],
                catalog_row=e["catalog_row"],
                ocr_cache_dir=OCR_CACHE_DIR,
            )
            rec["source"] = e["source"]
            records.append(rec)
        except Exception as exc:
            skipped.append(f"{e['id']}: {exc}")
        if idx % 25 == 0 or idx == len(entries):
            print(f"  processed {idx}/{len(entries)} ({time.time() - t0:.1f}s) skipped={len(skipped)}", flush=True)

    CORPUS_JSON.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    priors, rules_md = build_priors(records, skipped, dups)
    PRIORS_JSON.write_text(json.dumps(priors, ensure_ascii=False, indent=1), encoding="utf-8")
    RULES_MD.write_text(rules_md, encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {PRIORS_JSON} and {RULES_MD}")
    print("Genre counts:", priors["meta"]["genre_counts"])
    print("Novelty P10 threshold:", priors["meta"]["novelty_nn_p10_threshold"])
    print("Universal rules kept:", len(priors["rules_universal"]), "Do-not-use:", len(priors["do_not_use"]))


if __name__ == "__main__":
    main()
