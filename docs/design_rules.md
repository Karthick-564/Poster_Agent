# Corpus-Derived Design Rules (`design-priors`)

> **Corpus:** 202 unique handmade posters (38 exact duplicates removed, 3 unreadable skipped).  
> **Semantic source:** `poster_catalog.csv` + deterministic CV/RapidOCR extraction (`Ollama qwen3-vl` at `10.1.59.67:11434` was unreachable during extraction).  
> **Rule filter:** Kept only when `n >= 3`, `support >= 60%`, and leave-one-out (LOO) hold-out pass rate `>= 60%`.

## 1. Corpus Coverage by Genre

| Genre | Posters (`n`) | Confidence |
|---|---:|---|
| `cultural_fest` | 63 | high |
| `technical_talk` | 21 | high |
| `speaker_lecture` | 1 | **low** |
| `workshop` | 21 | high |
| `tribute` | 15 | high |
| `sports` | 24 | high |
| `admission_announcement` | 34 | high |
| `other` | 23 | high |

## 2. Universal Rules (LOO Hold-Out Verified)

| Metric | P10 | Median | P90 | `n` | LOO Hold-Out % | Example IDs |
|---|---:|---:|---:|---:|---:|---|
| Logo width (% of canvas W) (`logo.width_pct`) | 13.84 | 13.84 | 13.89 | 195 | 94.4% | `designer__A3_KI_Aalto University Summer camp_ Poster`, `designer__International Summer School_2024_Poster_2024_4` |
| Logo height (% of canvas H) (`logo.height_pct`) | 2.5 | 2.5 | 3.52 | 195 | 96.9% | `designer__A3_KI_Aalto University Summer camp_ Poster`, `designer__International Summer School_2024_Poster_2024_4` |
| Logo top margin (% of canvas H) (`logo.top_margin_pct`) | 3.56 | 15.56 | 93.7 | 195 | 100.0% | `designer__A3_KI_Aalto University Summer camp_ Poster`, `designer__International Summer School_2024_Poster_2024_4` |
| Logo left margin (% of canvas W) (`logo.left_margin_pct`) | 8.9 | 59.47 | 77.2 | 195 | 87.2% | `designer__A3_KI_Aalto University Summer camp_ Poster`, `designer__International Summer School_2024_Poster_2024_4` |
| Gap below logo (% of canvas H) (`logo.gap_to_next_pct`) | 0.0 | 2.73 | 9.61 | 202 | 90.1% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Title size (eq pt on 1080w) (`type.title_pt_1080`) | 65.51 | 103.65 | 202.84 | 202 | 84.2% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Body size (eq pt on 1080w) (`type.body_pt_1080`) | 27.87 | 34.15 | 44.21 | 170 | 82.9% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Title-to-body size ratio (`type.title_to_body_ratio`) | 1.94 | 3.0 | 5.71 | 170 | 89.4% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Median text contrast ratio (`type.avg_text_contrast`) | 3.46 | 7.5 | 12.46 | 202 | 83.7% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Alignment axes count (`type.num_axes`) | 1.0 | 2.0 | 4.0 | 202 | 97.0% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Background median luminance (`background.median_luminance`) | 0.05 | 0.81 | 1.0 | 202 | 100.0% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Background edge density (`background.edge_density`) | 0.02 | 0.05 | 0.09 | 202 | 100.0% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Subject share (% of canvas) (`background.subject_share_pct`) | 34.6 | 35.0 | 35.0 | 202 | 95.5% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Largest calm rectangle (% of canvas) (`background.largest_calm_share_pct`) | 5.8 | 8.8 | 13.3 | 202 | 84.2% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Primary color distance to brand palette (`background.brand_palette_distance`) | 0.9 | 9.85 | 61.81 | 202 | 90.1% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Whitespace share (% of canvas) (`composition.whitespace_share_pct`) | 37.1 | 59.0 | 74.6 | 202 | 82.7% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Max empty horizontal band (% of H) (`composition.max_empty_band_pct`) | 5.0 | 15.0 | 45.0 | 202 | 85.6% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Inter-group vertical gap (% of H) (`composition.inter_group_gap_pct`) | 3.61 | 5.28 | 12.1 | 202 | 87.1% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Intra-group vertical gap (% of H) (`composition.intra_group_gap_pct`) | 0.0 | 0.0 | 0.47 | 202 | 97.5% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Content top margin (% of H) (`composition.margins_pct.top`) | 3.53 | 5.83 | 18.5 | 202 | 85.6% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Content bottom margin (% of H) (`composition.margins_pct.bottom`) | 1.21 | 5.37 | 43.74 | 202 | 89.6% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Content left margin (% of W) (`composition.margins_pct.left`) | 4.28 | 9.32 | 19.58 | 202 | 85.6% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Content right margin (% of W) (`composition.margins_pct.right`) | 4.31 | 9.47 | 19.77 | 202 | 81.7% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |
| Decorative device count (`composition.deco_device_count`) | 1.0 | 1.0 | 2.0 | 202 | 92.1% | `designer__1080X1080px_KCLAS_Sports Science_Poster_2`, `designer__A3_KI_Aalto University Summer camp_ Poster` |

## 3. Logo Rules & Missing Assets

- Detected logo in **195 / 202** posters.
- Header strip used in **1.0%** of posters; partner logo row in **5.9%**.
- On **light** grounds (`n=128`): dominant mode = `colored` (99.2%).
- On **dark** grounds (`n=64`): dominant mode = `colored` (93.8%).

### Missing Logo Assets in `brands/`
- **KUMARAGURU Institutions wordmark (dark/coloured, transparent PNG)**: Used heavily in designer_posters/; brands/kct/logos/ only has rectangle.png & quadrangle.png crest lockups.
- **KUMARAGURU Institutions wordmark (white knock-out, transparent PNG)**: Needed for dark grounds without relying on chroma-key fallback.
- **KCT crest lockup (white knock-out, transparent PNG)**: Only opaque/light rectangle.png exists; dark grounds currently rely on _keyed_white_logo() fallback.
- **KCLAS & KCTBS white knock-out logos (transparent PNG)**: Needed when institution posters use dark photographic or gradient grounds.

## 4. Type-Scale Table (Equivalent `pt` on 1080px-wide Canvas)

| Role | `n` | P10 pt | Median pt | P90 pt | Chars/line (med) | Case | Weight | Align |
|---|---:|---:|---:|---:|---:|---|---|---|
| `title` | 202 | 65.51 | 103.65 | 202.84 | 7.5 | upper | bold | center |
| `eyebrow` | 13 | 27.1 | 31.2 | 39.62 | 9.0 | upper | regular | center |
| `tagline` | 168 | 34.78 | 48.1 | 84.67 | 11.0 | upper | bold | right |
| `description` | 121 | 28.4 | 33.7 | 42.5 | 42.0 | sentence | regular | center |
| `list` | 21 | 27.1 | 33.8 | 42.0 | 16.0 | sentence | regular | left |
| `date` | 71 | 30.8 | 42.5 | 65.6 | 12.0 | upper | regular | center |
| `time` | 59 | 30.8 | 41.5 | 48.1 | 18.0 | upper | bold | center |
| `venue` | 51 | 30.8 | 38.5 | 52.0 | 14.0 | title | regular | center |
| `speaker_name` | 7 | 23.18 | 30.8 | 55.5 | 19.5 | title | regular | right |
| `speaker_role` | 38 | 27.1 | 36.6 | 50.06 | 19.0 | title | regular | center |
| `cta` | 46 | 28.65 | 36.6 | 45.4 | 17.25 | sentence | regular | right |
| `contact` | 67 | 25.6 | 32.7 | 40.4 | 20.5 | title | regular | center |
| `footer` | 101 | 25.1 | 31.8 | 44.3 | 16.0 | upper | regular | center |

## 5. Genre-Conditional Rules (`n >= 3`, `support >= 60%`)

| Scope | Feature | Dominant Value | `n` | Support % |
|---|---|---|---:|---:|
| `genre=cultural_fest` | `tone` | light (63.5%) | 63 | 63.5% |
| `genre=technical_talk` | `tone` | light (61.9%) | 21 | 61.9% |
| `genre=tribute` | `tone` | light (66.7%) | 15 | 66.7% |
| `genre=sports` | `tone` | light (70.8%) | 24 | 70.8% |
| `genre=admission_announcement` | `tone` | light (61.8%) | 34 | 61.8% |
| `genre=other` | `hero_type` | photo (65.2%) | 23 | 65.2% |
| `genre=other` | `tone` | light (87.0%) | 23 | 87.0% |

## 6. Previous Guesses vs. Corpus Reality

| Parameter | Old Guess | Corpus P10–P90 (Median) | Verdict |
|---|---|---|---|
| Title-to-body ratio | `3.0x` hard floor | `1.94x – 5.71x` (med `3.0x`) | **Corpus wins** (soften 3.0x floor to P10 or legibility floor) |
| Dominant hero share | `25%` fixed | `34.6% – 35.0%` (med `35.0%`) | **Corpus wins** |
| Whitespace share | `45%` err / `32%` warn | `37.1% – 74.6%` (med `59.0%`) | **Corpus wins** |
| Left margin | `4.5%` fixed | `4.28% – 19.58%` (med `9.32%`) | **Corpus calibrated** |

## 7. Do Not Use (Failed `n >= 3` or LOO Hold-Out `< 60%`)

- None (all tracked universal metrics passed LOO hold-out `>= 60%`).

### Low-Confidence Genres (`n < 3`)
- `speaker_lecture` (`n=1`): treat as low confidence.
