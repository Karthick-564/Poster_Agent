# Freehand v2 Design & Engineering Decisions

1. **Baseline failing tests (`test_decor.py`, `test_skills.py`)**
   - **Context**: Baseline `pytest -q` on `freehand-v2` showed 208 passed, 2 pre-existing failures in `tests/test_decor.py::test_planned_decorations_reach_the_spec_and_the_brand_can_restrict_them` and `tests/test_skills.py::test_planner_prompt_carries_the_skills_recipe_default_format_and_stays_compact`.
   - **Decision**: Leave both untouched because main pipeline (`make_poster`, `plan/`) is explicitly out of scope ("Do NOT touch main pipeline"). Track all 208+ passing tests as regression floor.

2. **Snapshot storage & restoration in Stage 1 (`1.4` & `1.5`)**
   - **Context**: `1.4` asks `check_and_preview` to export PNG only (+ inspect), while `1.5` asks to snapshot `.vectorcraft` + errors + `design_score` on every `check_and_preview` and restore the best snapshot at `max_turns` / `600s` cap.
   - **Decision**: Save lightweight `.vectorcraft` snapshot files in `runs_v2/<name>/snapshots/snap_NN.vectorcraft` during `check_and_preview` (skipping the heavy PDF and SVG exports until finalization), and restore the best snapshot with `vc.command("file.open", path=str(best_vcf))` (verified in headless VectorCraft).
   - **Alternatives**: Rebuilding from scratch from JSON ops (fragile and lossy) or exporting all 4 formats every turn (slow).

3. **Wait/backoff on TokenHarbor 429/quota**
   - **Decision**: Exponential backoff capped at 30s per retry (`retries=3` in `generate_json` / `tool_loop`), up to 10 min total budget awareness, without switching providers.

4. **Error handling on `report.json` + SVG export in `check_and_preview`**
   - **Context**: `1.2` requires `report.json` to always be written even on `LLMError`/`VectorCraftError`; `1.4` asks `check_and_preview` to export PNG only while `_evaluate_render` reads SVG `<text>` elements for verbatim brief checking.
   - **Decision**: Wrap `make_poster_freehand_async` in `try/except/finally` that writes `report.json` and returns `FreehandResult(ok=False, passed=False)` instead of crashing `run_poster.py`. Inside `check_and_preview`, export PNG + lightweight SVG (needed by `_evaluate_render`) + `.vectorcraft` snapshot, deferring PDF and final `.vectorcraft` export to end of run.

5. **`--runs-dir` CLI flag for `runs_v2/` isolation**
   - **Decision**: Added `--runs-dir` (default `"runs"`) to `run_poster.py` so evaluation runs write to `runs_v2/` without touching `runs/`.

6. **Tiny-text auto-fix (`17pt -> 20pt`) & TokenHarbor `reasoning_effort` check**
   - **Decision**: Auto-fix any active Type node with `size < 18pt` on tall canvases (`height >= 1600`) to `20pt` via `text.setStyle` inside `check_and_preview` before `_evaluate_render`, instead of editing the v1 prompt. Reasoning: deterministic 1-step fix prevents wasting a whole 70s LLM turn on `17pt < 18pt` label errors.
   - **TokenHarbor `reasoning_effort` probe**: Tested `deepseek-v4.1-flash:free` with `reasoning={"effort": "low"}` vs `"high"` on `"17 * 23 + 9"`. `low` returned `51` prompt / `31` completion tokens (`reasoning_chars=75`); `high` returned `51` prompt / `27` completion tokens (`reasoning_chars=64`). API `usage` does not expose `completion_tokens_details.reasoning_tokens`, so we log `reasoning_chars`, `visible_chars`, and `tool_arg_chars` alongside `completion_tokens`.

7. **Stage 2 Design Check Calibration (`docs/calibration.md`)**
   - **Thresholds**: `title_to_body_ratio >= 3.0` (max active type vs median of smaller sizes `< 0.75 * max`), `dominant_element >= 25%` width or height, `decorative_budget <= budget` (default `3`, exempting `scrim*`, `fade*`, `header*`, `card*`, `panel*`, `navy*`, `cta*`, `logo*`, `qr*`, `bg*`, `inset*`, `*_bg`, `*_mask`, `*_shadow`, `-card`, `-panel`, `-edge`, child `<Path>` inside SVG groups, and counting `.svg` icon rows as 1), `alignment_diversity` (all centered within `3.5%` fails unless `layout_plan.alignment_axis == "center"` or `gallery_inset_frame`), `subject_box_overlap` (`> 35%` overlap skipped when opaque `card`/`inset`/`panel` ground covers `>= 25%` canvas), `aesthetics_rules` (`repeated_text` word-bounded `len >= 4`, `title_dominance >= 1.18`, `alignment <= 4` left axes excluding centered blocks), `gradient_text_contrast` (`5th/95th` pct luminance ratio `>= 3.0`), and `layout_adherence` (`3%` zone tolerance when `layout_plan` exists).
   - **Outcome**: Clean `guest_lecture.png` passes (`score=0`, `deco=2`), while cluttered/problematic posters fail (`side_aeroforge.png` `score=3`, `live_robotics_qwen.png` `score=3`, `side_terracotta_fest_2.png` `score=2`).

8. **Stage 3/4 Scope Adjustment per Owner Direction**
   - **Decision**: Per owner instruction ("dont rerun every brief , select any two , and also no need to judge , i will be judge"), skipped the automated `JUDGE` step/calibration (`4.1`–`4.2`), added `layout_fingerprint` publishing support in `poster_agent/outputs.py` (`4.3`), and targeted the 2-brief re-run at `side_terracotta_fest` (light/warm cultural) and `live_robotics_qwen` (technical talk) into `runs_v2/` after tightening `DESIGNER_SYSTEM_V2` (`115-150pt` title, `decoration_budget == 0` zero rules, `>= 14pt` gap) and `layout_adherence` (`5%` / `0.75` zone containment). Kept `--freehand-v2` behind the flag so `--freehand` remains backward-compatible until owner sign-off.

9. **Removed v2 Time Cap & Diff/Design-Check Blockers per Owner Direction**
   - **Changes**: Removed the `600s` default time cap (`time_cap_s=None` default in `freehand.py` and `freehand_v2.py`), removed the `recent_fingerprints` diff constraint and `Do not reuse recent layouts` constraint from `CREATIVE_DIRECTOR_SYSTEM` and `LAYOUT_PLAN_SYSTEM`, relaxed `_validate_layout_plan` strict calm/subject blockers so it doesn't burn 3 retries, made `_evaluate_render` `passed = not errors` (keeping `design_checks`/`design_score` as informational metrics rather than pass/fail blockers), and restored the 4 studio graphic craft cues (gradient+shadow hero title, CTA/hook pill, icons next to details, scrim/card depth) into `DESIGNER_SYSTEM_V2`.


## Design Priors (`design-priors` branch)

10. **Local VLM & ComfyUI Reachability Check**
    - Checked `http://10.1.59.67:11434/api/tags` (Ollama `qwen3-vl:32b-instruct-q4_K_M`) and `http://10.1.59.67:8188/system_stats` (ComfyUI) on `2026-12-20`. Both timed out (LAN GPU PC unreachable).
    - **Decision:** Proceed autonomously without blocking. Use the rich human-curated `data/samples/catalog_posters/poster_catalog.csv` (205 entries with `type`, `format`, `background`, `colour_mood`, `palette`, `typography`, `layout`, `hero`, `details_shown`) merged with deterministic CV/OCR extraction (`poster_agent/design_extractor.py`) across the entire deduplicated corpus (`designer_posters/` + `catalog_posters/`). Clearly mark any semantic field inferred from catalog/OCR rather than fresh VLM inference, and reserve `deepseek` strictly for synthesis (<= 40 calls) and benchmark runs.

11. **8 Benchmark Brief Mapping**
    - `Animal Welfare` -> `briefs/test_awf_v2`
    - `Future Trends` -> `briefs/test_microsoft_ai_era_v2`
    - `AI in Agriculture` -> `briefs/test_agri_speaker_v2`
    - `Leadership Immersion` -> `briefs/test_lip_v2`
    - `Aarambh` -> `briefs/freehand_cultural`
    - `APJ tribute` -> `briefs/test_apj_v2`
    - `Craftora` -> `briefs/side_terracotta_fest`
    - `Robotics Day` -> `briefs/live_robotics_qwen`

12. **Corpus Normalisation & Deduplication**
    - Several files in `data/samples/designer_posters/` duplicate files in `data/samples/catalog_posters/`. Deduplicate by SHA-256 content hash (falling back to filename stem match) while tagging each record with its source folder.
    - All geometry is normalised to `% of canvas width/height`; type cap-height is normalised to `% of canvas width` and equivalent `pt` on a 1080-wide canvas.
