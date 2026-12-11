# Freehand v2 Implementation & Evaluation Report

## REVIEW FIRST

1. **Top 5 things to look at first:**
   - [contact_sheet.png](file:///d:/karthick3/Projects/Image_Generation/contact_sheet.png) — side-by-side comparison of published `--freehand` (v1) vs `--freehand-v2` on `freehand_cultural`, `side_terracotta_fest`, and `live_robotics_qwen`.
   - [kct_white_keyed_preview.png](file:///d:/karthick3/Projects/Image_Generation/data/cache/logos/kct_white_keyed_preview.png) — edge-un-premultiplied white-on-transparent KCT logo keyed from `#1e2942` (verified clean on both dark navy and mid-slate).
   - [side_terracotta_fest.png](file:///d:/karthick3/Projects/Image_Generation/runs_v2/side_terracotta_fest/side_terracotta_fest.png) — best v2 visual result (`0` rule errors, `477.0s`, clean `CRAFTORA 2027` beside sunlit terracotta jaali arch on cream linen).
   - [docs/calibration.md](file:///d:/karthick3/Projects/Image_Generation/docs/calibration.md) — Stage 2 offline calibration table of the 8 new design checks across all 10 published posters.
   - [DECISIONS.md](file:///d:/karthick3/Projects/Image_Generation/DECISIONS.md) & [PROGRESS.md](file:///d:/karthick3/Projects/Image_Generation/PROGRESS.md) — full audit trail of scope changes, threshold calibrations, and LLM call budget.

2. **Gate outcomes & honesty note:**
   - **Stage 1 (`stage1` tag):** Harness instrumentation, forced checkpoints, soft deadline, snapshot rollback, and audit fixes passed unit tests (`14 passed`). Wall-time gate deferred to Stage 3 because v1's prompt burned `607–623s`.
   - **Stage 2 (`stage2` tag):** Calibrated 8 design checks (`guest_lecture.png` `design_score=0` PASS; `side_aeroforge.png` `3`, `side_terracotta_fest_2.png` `2`, `live_robotics_qwen.png` `3` FAIL).
   - **Stage 3 (`--freehand-v2`):** **Gate 3 NOT PASSED** (`0/3` tested briefs passed all rule + design checks; remaining 3 briefs + automated `JUDGE` Stage 4 were skipped per owner direction: *"dont rerun every brief , select any two , and also no need to judge , i will be judge"*).
   - **Visual trade-off:** Stripping all v1 graphic craft (`gradient+shadow` hero titles, accent hook/CTA pills, SVG icon rows, card framing) plus allowing `decoration_budget: 0` made `freehand_cultural` and `live_robotics_qwen` look much plainer than v1, even where rule errors dropped to `0` (`side_terracotta_fest`).

3. **Risks:**
   - `deepseek-v4.1-flash:free` on TokenHarbor ignores/minimizes `reasoning_effort="low"` (`31` vs `27` tokens on probe) and spends `25k–41k` reasoning chars (`70–103s`) on heavy `vc_batch` turns, making `< 360s` total runs unreliable if `LAYOUT_PLAN` retries (`197s` on `live_robotics_qwen` re-run).
   - `repeated_text` flags valid institutional overlap (`"School of Architecture at KCT"` vs `"KCT Open Courtyard Pavilion"` when `"KCT"` is 3 chars, or shared words).

4. **How to switch back / current default:**
   - `--freehand` **already remains v1** (`make_poster_freehand`). No default was changed.
   - Use `--freehand` or `--freehand-v1` for v1; use `--freehand-v2` to invoke v2.

---

## Stage-by-Stage Summary

### Stage 1: Harness & Instrumentation (`stage1`)
- **Changed files (`file:line`):**
  - [tokenharbor.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/llm/tokenharbor.py#L20-L223): per-call `reasoning_effort`, `wall_s`, `prompt_tokens`/`completion_tokens`/`reasoning_chars`/`visible_chars`/`tool_arg_chars`, `stop_on_pass`, `deadline_monotonic`, `soft_deadline_monotonic` (70%), `mutating_tools` forced `check_and_preview` checkpoints.
  - [freehand.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/freehand.py#L750-L1104): pinned `_pick_freehand_llm` to `TokenHarborLLM(model="deepseek-v4.1-flash:free")`, `try/finally` guaranteed `report.json`, `.vectorcraft` snapshot + `file.open` best-snapshot rollback, tiny-text `<18pt -> 20pt` auto-fix, single `AssetGenerator` in Phase 2, `photo_prep` guards.
  - [pixels.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/checks/pixels.py#L10-L15): `hex_rgb()` input validation.
  - [base.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/llm/base.py#L43-L68): `parse_json_object()` `raw_decode` brace-scanning.
  - [run_poster.py](file:///d:/karthick3/Projects/Image_Generation/run_poster.py#L126-L131): `--max-turns` default `8`, `--runs-dir` flag.

### Stage 2: Design Checks & Calibration (`stage2`)
- **Changed files (`file:line`):**
  - [analysis.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/analysis.py#L49-L59): added `ArtMap.subject_box()`.
  - [poster_tools.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/agent_tools/poster_tools.py#L128-L133): exposed `subject_box` in `art_map()`.
  - [freehand.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/freehand.py#L545-L780): added `_evaluate_design_checks()` (8 checks + `design_score`).
  - [docs/calibration.md](file:///d:/karthick3/Projects/Image_Generation/docs/calibration.md) & [data/fingerprints.json](file:///d:/karthick3/Projects/Image_Generation/data/fingerprints.json).

### Stage 3 & 4.3: Concept-First `--freehand-v2` + Fingerprints
- **Changed files (`file:line`):**
  - [brief.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/ingest/brief.py#L46-L89): added `meaning_hint` excluded from `required_fields()`.
  - `skills/freehand/{cultural_fest,technical_talk,workshop,formal_lecture,sports}.md`: 5 genre guides (300–500 words each).
  - [freehand_v2.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/freehand_v2.py#L1-L520): `CREATIVE_DIRECTOR`, `LAYOUT_PLAN` + pre-draw validator, `_keyed_white_logo`, luminance-sampled logo/header placement, `locked_ids` guard, `DESIGNER_SYSTEM_V2`, `compute_layout_fingerprint`.
  - [outputs.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/outputs.py#L55-L58): `layout_fingerprint` written to `outputs/index.json` when present.
  - [run_poster.py](file:///d:/karthick3/Projects/Image_Generation/run_poster.py#L125-L195): `--freehand-v1` and `--freehand-v2` flags.

---

## Old (v1) vs New (v2) Comparison

| Brief | Mode | Total Time | Turns | Passed | Rule Errs | Design Score | Deco Count | Fingerprint (`img / align / tone / deco`) | Concept Idea |
|---|---|---|---|---|---|---|---|---|---|
| `freehand_cultural` | v1 (`runs/`) | UNVERIFIED | 14 | True | 0 | 1 (post-calib) | 15 | `full_bleed_with_center_cutout / center / dark / 15` | `EMBER AARTI` |
| `freehand_cultural` | **v2** (`runs_v2/`) | **535.6s** | 8 | False | 1 (`39%` empty) | **1** (`ratio 2.82`) | 0 | `full_bleed_bg / left / dark / 0` | Single brass oil lamp on dusk ground |
| `side_terracotta_fest` | v1 (`_3`) | UNVERIFIED | 14 | True | 0 | 2 (post-calib) | 23 | `full_bleed_with_arched_cutout_card / center / light / 23` | `Sun-Dried Arcade` |
| `side_terracotta_fest` | **v2** (`runs_v2/` re-run) | **477.0s** | 8 | False | **0** | **2** (`repeated_text`, `zone`) | 1 | `full_bleed_bg / left / light / 1` | Terracotta jaali arch on cream linen |
| `live_robotics_qwen` | v1 (`runs/`) | UNVERIFIED | 18 | True | 0 | 3 (post-calib) | 27 | `right_cutout_on_dark_bg / left / dark / 27` | `ROBOTICS DAY` |
| `live_robotics_qwen` | **v2** (`runs_v2/` re-run) | **628.5s** (`cap`) | 3 | False | 3 | **1** (`subject_box`) | 1 | `full_bleed_bg / left / light / 1` | Sculptural robotic arm on calm paper |

*(Other 3 briefs — `green_campus_talk`, `freehand_sports`, `guest_lecture` — and automated `JUDGE` calls were skipped per owner instruction.)*

## Average Phase Time & LLM Token Budget (3 latest v2 runs)
- **Phase 1 (`CREATIVE_DIRECTOR`):** `62.7s` avg (`47.0s`, `66.1s`, `74.9s`)
- **Phase 2 (ComfyUI + `art_map`):** `51.8s` avg (`59.3s`, `51.2s`, `44.9s`)
- **Phase 2.5 (`LAYOUT_PLAN`):** `95.4s` avg (`40.1s`, `48.7s`, `197.3s`)
- **Phase 3 (`DESIGNER` loop):** `337.2s` avg (`389.1s`, `311.1s`, `311.5s`)
- **Total deepseek LLM calls across entire session:** `1` (sanity) + `19` (Gate 1 batch 1) + `2` (`reasoning_effort` probe) + `8` (Gate 1 re-run) + `31` (Gate 3 batch 1: `11 + 11 + 9`) + `19` (Gate 3 2-brief re-run: `11 + 8`) = **`80 / 150`** calls used.
- **Tokens in latest 3 v2 runs:** `freehand_cultural` (`122,662` in / `61,120` out), `side_terracotta_fest` (`125,767` in / `60,430` out), `live_robotics_qwen` (`47,438` in / `83,956` out).
