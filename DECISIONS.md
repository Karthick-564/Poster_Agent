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
