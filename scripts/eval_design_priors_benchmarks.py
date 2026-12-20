"""Phase 5: Evaluate the 8 benchmark posters with the Phase 1 extractor,
run Style-Conformance & Novelty checks, and produce a contact sheet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poster_agent.design_extractor import extract_poster
from poster_agent.design_priors import check_novelty, check_style_conformance

BENCHMARKS = [
    ("Animal Welfare", "cultural_fest", [
        ROOT / "outputs_review_v2/zone_loop_fix2/test_awf_v2/test_awf_v2.png",
        ROOT / "outputs_review_v2/zone_loop/test_awf_v2/test_awf_v2.png",
        ROOT / "outputs_review_v2/test_awf_v2.png",
    ]),
    ("Future Trends", "technical_talk", [
        ROOT / "outputs_review_v2/zone_loop_fix2/test_microsoft_ai_era_v2/test_microsoft_ai_era_v2.png",
        ROOT / "outputs_review_v2/zone_loop/test_microsoft_ai_era_v2/test_microsoft_ai_era_v2.png",
    ]),
    ("AI in Agriculture", "technical_talk", [
        ROOT / "outputs_review_v2/test_agri_speaker_v2/test_agri_speaker_v2.png",
        ROOT / "outputs_review_v2/test_agri_speaker_v2.png",
    ]),
    ("Leadership Immersion", "workshop", [
        ROOT / "outputs_review_v2/zone_loop_fix2/test_agile_leadership_v2/test_agile_leadership_v2.png",
        ROOT / "outputs_review_v2/test_lip_v2/test_lip_v2.png",
        ROOT / "outputs_review_v2/test_lip_v2_clean.png",
    ]),
    ("Aarambh", "cultural_fest", [
        ROOT / "runs_v2/freehand_cultural/freehand_cultural.png",
        ROOT / "outputs/freehand_cultural.png",
    ]),
    ("APJ Tribute", "tribute", [
        ROOT / "outputs_review_v2/test_apj_v2.png",
        ROOT / "runs_v2_step/test_apj_v2/test_apj_v2.png",
    ]),
    ("Craftora", "cultural_fest", [
        ROOT / "runs_v2/side_terracotta_fest/side_terracotta_fest.png",
        ROOT / "outputs/side_terracotta_fest_3.png",
    ]),
    ("Robotics Day", "technical_talk", [
        ROOT / "runs_v2/live_robotics_qwen/live_robotics_qwen.png",
        ROOT / "outputs/live_robotics_qwen.png",
    ]),
]

OUT_JSON = ROOT / "data/design_priors_benchmark_eval.json"
OUT_SHEET = ROOT / "outputs_review_v2/design_priors_contact_sheet.png"


def main() -> None:
    results: list[dict[str, Any]] = []
    thumbs: list[tuple[str, Path, dict[str, Any]]] = []

    for label, genre, candidates in BENCHMARKS:
        chosen = next((p for p in candidates if p.exists()), None)
        if chosen is None:
            results.append({"label": label, "genre": genre, "found": False})
            continue
        rec = extract_poster(chosen, poster_id=f"bench__{label.lower().replace(' ', '_')}")
        sc = check_style_conformance(chosen, genre, extracted=rec)
        nv = check_novelty(chosen, extracted=rec)
        entry = {
            "label": label,
            "genre": genre,
            "path": str(chosen.relative_to(ROOT)),
            "found": True,
            "title_pt_1080": rec["type"]["title_pt_1080"],
            "title_to_body_ratio": rec["type"]["title_to_body_ratio"],
            "avg_text_contrast": rec["type"]["avg_text_contrast"],
            "whitespace_share_pct": rec["composition"]["whitespace_share_pct"],
            "num_axes": rec["type"]["num_axes"],
            "style_conformance": sc,
            "novelty": nv,
        }
        results.append(entry)
        thumbs.append((label, chosen, entry))
        print(
            f"{label:22s} | {genre:15s} | conf={sc['conformance_pct']:5.1f}% ({sc['in_range']}/{sc['checked']}) "
            f"pass={str(sc['passed']):5s} | novelty={nv['distance']:.4f} (pass={nv['passed']}) | nearest={nv['nearest_id']}"
        )

    OUT_JSON.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    # Build 4x2 contact sheet
    tw, th, pad, header = 320, 568, 20, 70
    cols, rows = 4, 2
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + header) + (rows + 1) * pad), (242, 244, 247))
    dr = ImageDraw.Draw(sheet)
    try:
        f_title = ImageFont.truetype(str(ROOT / "brands/fonts/Montserrat-Bold.ttf"), 18)
        f_sub = ImageFont.truetype(str(ROOT / "brands/fonts/Barlow-Regular.ttf"), 13)
    except OSError:
        f_title = f_sub = ImageFont.load_default()

    for idx, (label, path, entry) in enumerate(thumbs[:8]):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + header + pad)
        with Image.open(path) as im:
            im_c = im.convert("RGB")
            im_c.thumbnail((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(im_c, (x + (tw - im_c.width) // 2, y))
        sc = entry["style_conformance"]
        nv = entry["novelty"]
        dr.text((x, y + th + 6), f"{label} ({entry['genre']})", fill=(20, 30, 50), font=f_title)
        dr.text(
            (x, y + th + 30),
            f"conf: {sc['conformance_pct']}% ({sc['in_range']}/{sc['checked']}) | nov: {nv['distance']:.3f}",
            fill=(20, 110, 60) if (sc["passed"] and nv["passed"]) else (160, 50, 30),
            font=f_sub,
        )

    OUT_SHEET.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT_SHEET)
    print(f"Saved contact sheet -> {OUT_SHEET}")
    print(f"Saved eval JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
