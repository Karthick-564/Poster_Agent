# Stage 2 Design Checks Calibration (`docs/calibration.md`)

Calibrated against the last 10 published posters in `outputs/index.json` using `.vectorcraft` document inspection + rendered PNGs in `outputs/`.
Note: `side_terracotta_fest.png`, `side_terracotta_fest_2.png`, and `side_terracotta_fest_3.png` all map to `runs/side_terracotta_fest/`, whose `.vectorcraft` holds the latest run (`_3`); each row uses its own rendered PNG from `outputs/` for pixel checks (`gradient_text_contrast`, `emptiness`).

| Poster | `title_to_body_ratio` | `dominant_element` | `decorative_budget` (count/3) | `alignment_diversity` | `text_art_relationship` | `subject_box_overlap` | `aesthetics_rules` | `gradient_text_contrast` | `design_score` (failures) |
|---|---|---|---|---|---|---|---|---|---|
| `koncept_symposium_2.png` | PASS | PASS | FAIL (4) | PASS | PASS | FAIL | FAIL (`repeated_text`) | PASS | **3** |
| `freehand_cultural.png` | PASS | PASS | FAIL (15) | PASS | PASS | N/A | FAIL (0) -> PASS | PASS | **1** |
| `freehand_sports.png` | PASS | PASS | FAIL (16) | PASS | PASS | N/A | FAIL (`repeated_text`, `alignment`) | PASS | **2** |
| `guest_lecture.png` | PASS | PASS | PASS (2) | PASS | PASS | N/A | PASS | PASS | **0** |
| `kciiri_annual_day.png` | PASS | PASS | FAIL (6) | PASS | PASS | N/A | FAIL (`repeated_text`) | PASS | **2** |
| `live_robotics_qwen.png` | PASS | PASS | FAIL (27) | PASS | PASS | FAIL | FAIL (`repeated_text`) | PASS | **3** |
| `side_aeroforge.png` | PASS | PASS | FAIL (35) | PASS | PASS | FAIL | FAIL (`repeated_text`) | PASS | **3** |
| `side_terracotta_fest.png` | PASS | PASS | FAIL (23) | PASS | PASS | N/A (card) | FAIL (`repeated_text`) | PASS | **2** |
| `side_terracotta_fest_2.png` | PASS | PASS | FAIL (23) | PASS | PASS | N/A (card) | FAIL (`repeated_text`) | PASS | **2** |
| `side_terracotta_fest_3.png` | PASS | PASS | FAIL (23) | PASS | PASS | N/A (card) | FAIL (`repeated_text`) | PASS | **2** |

## Calibration Outcome
- **Cleaner baseline (`guest_lecture.png`)**: `design_score = 0` (`decorative_budget = 2 <= 3`, clean alignment, no repeated text).
- **Known cluttered / problematic posters (`side_aeroforge.png`, `side_terracotta_fest_2.png`, `live_robotics_qwen.png`)**: All FAIL design checks (`score = 2..3`), driven by excessive decorative primitives (`23..35 > 3`), `subject_box_overlap` on raw backgrounds, and duplicated text (`2026`, `KCT` substrings).
- **Calibrated threshold notes**: See `DECISIONS.md` entry #7 for exact exemptions (`scrim*`, `fade*`, `header*`, `card*`, `panel*`, `navy*`, `cta*`, `logo*`, `qr*`, `bg*`, `inset*`), centered-axis exclusion in left-axis clustering (`tol = 0.8%` width, `max = 4`), and opaque-card exemption for `subject_box_overlap`.
