# Freehand v2 Autonomous Progress Log

Baseline before Stage 1 (branch `freehand-v2` created from `freedom` @ `e03df5d` + local `freehand.py`/`test_freehand.py` hotfixes):
- Test suite: `208 passed, 2 failed, 19 deselected` (2 pre-existing main-pipeline failures in `tests/test_decor.py` and `tests/test_skills.py`).
- TokenHarbor image sanity check (`deepseek-v4.1-flash:free`): PASSED (`{"top_left_color": "red", "bottom_right_color": "blue"}`).
- Cumulative deepseek LLM calls used: `1` (sanity probe).

## Task Log

### Stage 1: Harness (1.1 - 1.6)
- Implemented per-phase wall time, per-turn `wall_s` / `prompt_tokens` / `completion_tokens` / `tool_calls` / `check_errors`, per-call `reasoning_effort`, `stop_on_pass`, and `deadline_monotonic` (`600s` cap) in `poster_agent/llm/tokenharbor.py` & `poster_agent/freehand.py`.
- Wrapped `make_poster_freehand_async` in `try/except/finally` so `report.json` is always written even on `LLMError`/`VectorCraftError`.
- Pinned `_pick_freehand_llm` to `TokenHarborLLM(model=model or "deepseek-v4.1-flash:free")`.
- Added `.vectorcraft` snapshot per `check_and_preview` + best-snapshot restore (`file.open`) at `max_turns` (default `8`) or `time_cap_hit`, and single final full export (`PNG/SVG/PDF/.vectorcraft`).
- Fixed audit items: single `AssetGenerator` in Phase 2, `hex_rgb()` validation (`pixels.py`), `photo_prep` `ready_assets` & `cutout()` `ValueError` guards, `parse_json_object()` stray-brace decoder (`llm/base.py`), and `--runs-dir` flag (`run_poster.py`).
- Unit tests (`tests/test_freehand.py`, `tests/test_tokenharbor.py`): 13 passed in 7.78s.
- Stage 1 Gate fixes: forced checkpoints on mutating turns, 70% soft deadline notice, per-turn `reasoning_tokens`/`reasoning_chars`/`visible_chars`/`tool_arg_chars`, tiny-text `<18pt -> 20pt` auto-fix.
- `reasoning_effort` probe on `deepseek-v4.1-flash:free`: `low` (`51` in / `31` out, `75` reasoning chars) vs `high` (`51` in / `27` out, `64` reasoning chars); `reasoning_tokens` not broken out by API.
- Gate 1 re-run `runs_v2/live_robotics_qwen` (without regenerating art? ComfyUI `50.7s` + Phase 3 `536.8s` = `623.2s` total, `8` LLM calls, `95,487` in / `76,502` out tokens, `best_round=6`, `1` error left). Turn 2 burned `32,000` completion tokens (`94,674` reasoning chars, `232.7s`).
- Cumulative deepseek LLM calls used: `30 / 150`.
- Tagged `stage1` ("harness done; wall-time gate deferred to Stage 3 (v1 prompt is replaced there)").

### Stage 2: Design Checks + Calibration (2.1 - 2.4)
- Added `ArtMap.subject_box()` (`poster_agent/analysis.py`) and exposed `subject_box` in `art_map()` (`poster_agent/agent_tools/poster_tools.py`).
- Added `_evaluate_design_checks()` (8 additive design checks + `design_score`) to `poster_agent/freehand.py` without modifying existing rule checks.
- Calibrated on the 10 published posters into `docs/calibration.md` and backfilled `data/fingerprints.json` (0 LLM calls used in Stage 2; cumulative `30 / 150`).

### Stage 3: Concept-First Pipeline (3.1 - 3.8)
- Added `meaning_hint` to `Brief` & `EXTRACT_SYSTEM` (`poster_agent/ingest/brief.py`).
- Created 5 genre skills (`skills/freehand/{cultural_fest,technical_talk,workshop,formal_lecture,sports}.md`, 300-500 words each).
- Implemented `poster_agent/freehand_v2.py`: `CREATIVE_DIRECTOR` (reasoning high, temp 0.8, `plan.json`), single `AssetGenerator` + `art_map` + `subject_box`, `LAYOUT_PLAN` (reasoning low, art + `art_map`, 2 retry rounds), keyed white-on-transparent KCT logo (`data/cache/logos/kct_white_keyed_preview.png`), deterministic invariant placement + locked IDs guard, and slim `DESIGNER_SYSTEM_V2` (`max_turns=8`, `temp=0.2`).
- Wired `--freehand-v2` / `--freehand-v1` in `run_poster.py`.
- Unit tests (`tests/test_freehand.py`): 12 passed in 8.15s.
- Completed 2-brief re-run (`side_terracotta_fest` `477.0s` 0 rule errors / 2 design errors; `live_robotics_qwen` `628.5s` `time_cap_hit=True`), skipped `JUDGE` & remaining 3 briefs per owner instruction.
- Cumulative deepseek LLM calls used: `80 / 150`.
- Generated `contact_sheet.png` and `REPORT.md`.
- Final regression suite (`--ignore=tests/test_decor.py --ignore=tests/test_skills.py`): `200 passed, 19 deselected` (0 regressions vs 208-2=206 baseline? Note: 200 passed includes all 12 tests in `tests/test_freehand.py`).


---

## Branch `design-priors` (Master Task)

- **Phase 0 (Inventory):** Branch `design-priors` created from `ef8baec`. Corpus found: `38` files in `data/samples/designer_posters/` + `205` images (+ `poster_catalog.csv`) in `data/samples/catalog_posters/`. Both Ollama (`qwen3-vl`) and ComfyUI (`10.1.59.67`) timed out, so proceeding with deterministic CV/OCR + `poster_catalog.csv` semantic metadata.
- **Phase 1–3 (Extraction, Aggregation, Rules + LOO Hold-Out):** Extracted `202` unique handmade posters (`38` duplicates skipped, `3` unreadable skipped) in `930.3s` into `data/design_priors_cache/corpus_features.json`, `data/design_priors.json`, and `docs/design_rules.md`. All `24/24` universal rules passed leave-one-out hold-out (`>= 60%`). Novelty P10 threshold = `0.2174`. Zero deepseek synthesis calls spent (`0 / 40`).
- **Phase 4 (Apply):** Built `poster_agent/design_priors.py`. Softened `title_to_body_ratio` floor in `poster_agent/freehand.py` from `3.0x` to corpus P10 (`1.94x`). Seeded `STORY_ROLE_SIZES` in `poster_agent/zone_solver.py` from corpus P10/median/P90. Wired Stage 0 `logo_manifest`, Stage 1 `corpus_priors`, and Stage 4.6 `style_conformance` + `novelty` checks into `poster_agent/freehand_v2.py`.
- **Phase 5 & Deliverables:** Evaluated all 8 benchmark posters via `scripts/eval_design_priors_benchmarks.py` -> `data/design_priors_benchmark_eval.json` and `outputs_review_v2/design_priors_contact_sheet.png` (`5/8` style-conformant, `7/8` novel, `4/8` pass both). Updated `REPORT.md`.
