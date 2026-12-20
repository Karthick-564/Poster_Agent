# Design Priors Report (`design-priors` branch)

## REVIEW FIRST

1. **Top deliverables:**
   - [docs/design_rules.md](file:///d:/karthick3/Projects/Image_Generation/docs/design_rules.md) — corpus-derived universal & genre-conditional rules, type-scale table, logo rules, LOO hold-out results, and comparison vs. old guesses.
   - [data/design_priors.json](file:///d:/karthick3/Projects/Image_Generation/data/design_priors.json) — machine-readable priors consumed by code (not copy-pasted into prompts), including `novelty_vectors` (`P10 NN threshold = 0.2174`).
   - [outputs_review_v2/design_priors_contact_sheet.png](file:///d:/karthick3/Projects/Image_Generation/outputs_review_v2/design_priors_contact_sheet.png) — 4×2 contact sheet of the 8 benchmark posters scored with Style-Conformance and Novelty.
   - [poster_agent/design_extractor.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/design_extractor.py) — reusable deterministic extractor (1A–1E) used on both the corpus and our own renders.
   - [poster_agent/design_priors.py](file:///d:/karthick3/Projects/Image_Generation/poster_agent/design_priors.py) — Stage 0 logo manifest, Stage 1 priors summary, Stage 1B art hints, Stage 2 role size table & composition weights, Stage 4.6 Style-Conformance & Novelty checks.

2. **Biggest evidence-backed changes (prompt / rule diff):**
   - **Title-to-body ratio (`poster_agent/freehand.py`):** Softened hardcoded `3.0x` floor to corpus **P10 (`1.94x`)** (corpus median `3.0x`, P90 `5.71x`, `n=170`, LOO hold-out `89.4%`).
   - **Story role sizes (`poster_agent/zone_solver.py`):** Seeded `STORY_ROLE_SIZES` from corpus `P10 / median / P90` with safe legibility clamps.
   - **Stage 0 & Stage 1 wiring (`poster_agent/freehand_v2.py`):** Logs `logo_manifest` (width/height/margins/colour mode/missing variants), passes compact `corpus_priors` frequency summary to `CREATIVE_DIRECTOR` (guidance, not a template), and records `style_conformance` + `novelty` in every `report.json`.
   - **Previous guesses vs. corpus:**
     - Whitespace share: old `45%` err / `32%` warn vs. corpus `37.1% – 74.6%` (median `59.0%`).
     - Hero/subject share: old `25%` fixed vs. corpus `34.6% – 35.0%` (median `35.0%`).
     - Left margin: old `4.5%` fixed vs. corpus `4.28% – 19.58%` (median `9.32%`).

3. **Corpus & honest limitations (low-confidence priors / what is not covered):**
   - **Corpus size:** `202` unique handmade posters extracted (`38` exact duplicates removed between `designer_posters/` and `catalog_posters/`; `3` unreadable skipped).
   - **Local VLM & ComfyUI unreachable:** Both `Ollama qwen3-vl` (`10.1.59.67:11434`) and `ComfyUI` (`10.1.59.67:8188`) timed out during this session. Extraction used deterministic CV/RapidOCR + the curated `poster_catalog.csv` (`205` entries). Zero `deepseek` synthesis calls were spent (`0 / 40` budget used).
   - **Low-confidence genre:** `speaker_lecture` has `n=1` (most tech talks mapped to `technical_talk`, `n=21`, and workshops to `workshop`, `n=21`).
   - **Extractor logo matcher caveat:** On dark/minimal posters (`AI in Agriculture`, `Aarambh`, `APJ Tribute`), the Canny edge template matcher occasionally locked onto the footer band (`top_margin_pct = 90–97%`) or preferred the smallest `w_frac=0.14` (`13.84%`). `build_logo_manifest()` clamps width to `[22%, 48%]` to prevent undersized placement.
   - **Missing logo assets in `brands/`:** No transparent `"KUMARAGURU Institutions"` wordmark (dark or white), no native white knock-out KCT crest lockup, and no KCLAS/KCTBS white knock-outs.
   - **Phase 5 live regeneration:** Because ComfyUI & Ollama were offline, Phase 5 evaluated our 8 latest benchmark renders with the extractor + Style-Conformance + Novelty checks rather than re-running fresh GPU image generation.

---

## Corpus Summary by Genre

| Genre | `n` | Confidence |
|---|---:|---|
| `cultural_fest` | 63 | high |
| `admission_announcement` | 34 | high |
| `sports` | 24 | high |
| `other` | 23 | high |
| `technical_talk` | 21 | high |
| `workshop` | 21 | high |
| `tribute` | 15 | high |
| `speaker_lecture` | 1 | **low** |

All `24` universal numeric metrics passed the leave-one-out hold-out test (`>= 60%`, range `81.7% – 100.0%`).

---

## Phase 5: 8 Benchmark Posters Evaluation

| Benchmark Brief | Genre | Style Conformance | Pass? | Novelty Dist (≥ `0.2174`) | Pass? | Nearest Handmade Poster |
|---|---|---:|---|---:|---|---|
| **Craftora** | `cultural_fest` | `100.0%` (`12/12`) | Yes | `0.2734` | Yes | `catalog__Womens Day Celebration_IST` |
| **Future Trends** (`zone_loop_fix2`) | `technical_talk` | `91.7%` (`11/12`) | Yes | `0.2412` | Yes | `catalog__Tamil Arivu Thiruvizha_V2` |
| **Animal Welfare** (`zone_loop_fix2`) | `cultural_fest` | `83.3%` (`10/12`) | Yes | `0.2870` | Yes | `designer__Indian Naval Symphonic Band_ Poster` |
| **Leadership Immersion** (`zone_loop_fix2`) | `workshop` | `83.3%` (`10/12`) | Yes | `0.1766` | **No** | `designer__Kgeo_Courses Poster_2026` |
| **Robotics Day** | `technical_talk` | `81.8%` (`9/11`) | Yes | `0.3699` | Yes | `catalog__Apple Innovation Studio_IST_Final2` |
| **AI in Agriculture** | `technical_talk` | `66.7%` (`8/12`) | **No** | `0.5100` | Yes | `catalog__PolicyForge Bootcamp 2026_IST_V102` |
| **Aarambh** | `cultural_fest` | `66.7%` (`8/12`) | **No** | `0.3932` | Yes | `catalog__A3_MUN Overall Poster2` |
| **APJ Tribute** | `tribute` | `50.0%` (`6/12`) | **No** | `0.5104` | Yes | `designer__Midfield_KTA Inauguration poster_2026` |

**Summary:** `5 / 8` pass Style-Conformance (`>= 75%` / `<= 3` deviations); `7 / 8` pass Novelty (`>= 0.2174`); `4 / 8` pass both (`Craftora`, `Future Trends`, `Animal Welfare`, `Robotics Day`).
Key remaining deviations to target when the GPU PC is back online:
- `AI in Agriculture`: title `252.5pt` exceeds `technical_talk` P90 (`151.7pt`), ratio `8.2x` vs P90 `3.94x`.
- `Leadership Immersion`: novelty distance `0.1766 < 0.2174` (layout closely resembles `Kgeo_Courses Poster_2026`).
- `Aarambh` & `APJ Tribute`: lower background `edge_density` (`0.016` / `0.003`) than corpus P10 (`0.02`).
