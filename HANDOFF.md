# Agent handoff | Automated college poster generation

Snapshot 31 December 2026. Read this file before changing the project. The active branch is `experiment/background-designer`. Its implementation checkpoint is `ddf52c4`. The handoff commit follows it. No experiments are running.

## Start on another device

From a new PowerShell session with Git and Python 3.12 installed, use a fresh directory.

```powershell
git clone --branch experiment/background-designer https://github.com/Karthick-564/Poster_Agent.git
cd Poster_Agent
git status -sb
git log -3 --oneline
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/python.exe -m poster_agent.freehand_v3 --help
```

If already cloned, check the working tree before switching. The default branch has an older pipeline. Read [Freehand v3](docs/freehand_v3.md) for this branch.

- Git includes the implementation, tests, fonts and example brand. The repository is public. Never commit private assets, real briefs, generated posters, model packets or credentials.
- For KCT work, transfer the authorized `brands/kct/` folder privately. In `logos/` verify `rectangle.png`, `quadrangle.png`, `horizontal_navy.png` and `horizontal_white.png`. Some focused renderer tests also require these local files. [The mark builder](scripts/build_kct_marks.py) needs the local brand guide.
- Install VectorCraft separately and set `VECTORCRAFT_CLI` to its CLI executable. The original setup used 0.21.0. Recreate the environment locally from `.env.example` with the required provider keys. Confirm the current ComfyUI URL and model setup before any live generation. Never print secrets.
- Paths under `review/`, `Free_hand_outputs/` and `data/raw/` describe private evidence on the original device. They will be absent after cloning. For the latest visual comparison transfer `Free_hand_outputs/eng4/` privately, excluding the browser profile `edge-preview/`. For reproduction, also transfer the Engineers Day brief and the local adapter scripts under `review/eng4/`. Those scripts contain machine-specific paths, endpoints and run names. Inspect and adapt them before use. Do not transfer a virtual environment or a nested Git worktree.
- The normal CLI uses cloud models. A blind Codex run needs the separate local packet adapter and fresh agents described below. Reading this document does not authorize uploads or new provider calls.

## Your assignment

You are continuing development of **Poster Agent**, an automated graphic designer for college communications. The user wants to supply an ordinary brief, an institution's brand assets and any required photographs, then get a professional, accurate poster with editable text and graphics. KCT is the primary test case. The system should also work with other colleges and logos. The goal is consistent quality across new briefs with minimal human intervention.

The central product question is **can an affordable planner, such as DeepSeek, produce posters that the user would choose alongside handmade college work, using the same harness as a stronger planner?** Codex is a comparison point. Its usage limits make dependence on it undesirable. Keep the model replaceable. The user is willing to change providers if a fair test shows that the model is the bottleneck.

Improve the reusable system. An attractive poster created manually outside the harness does not answer this question. When comparing with a handmade poster, extract facts and mandatory assets, hide the reference design from every planner, then show the original beside the untouched output. The user should not need to supply a design reference on every production request. They favour reusable knowledge learned from the archive and are undecided about retrieving example images at runtime.

### What success looks like

- A viewer can identify the occasion, main message and intended response at a glance. For example, an accreditation poster should convey recognition and achievement before explaining the evaluation process.
- The design changes with the brief. A sparse festival greeting, a technical workshop and a dense recruitment notice should have different compositions. A strong typographic or graphic solution can work without a generated photo.
- The artwork and text share a visual idea. The headline has character, supporting details have space, and the imagery leaves room to read. The logo is prominent near the top and looks integrated. Broad single-colour dark or white fields, excessive glow, boxed content and tiny crowded footers have repeatedly lost the user's preference.
- Preserve factual copy, names, dates, grades and supplied identity assets. The renderer should retain editable VectorCraft output. Report missing logos, substituted assets, altered content, extra repairs and failed gates.
- A clean technical audit is necessary evidence about fit and readability. It cannot establish visual quality. The user's judgement of blind outputs is the final evidence for choosing a production default. Track time, provider calls, retries and cost alongside quality.

### The engineering tension

Deterministic placement and validation reduce collisions, but too many instructions can make models focus on satisfying rules and produce interchangeable layouts. Giving the model full freedom can yield expressive results with weak legibility or unstable output. The working hypothesis is to give the model creative ownership of concept and composition, let code measure physical constraints, and have independent reviewers challenge bad choices before spending more calls refining them. This hypothesis is still being tested.

## Where to resume

The user chose **C** in the latest Engineers Day comparison and disliked its small square logo. The logo fix has shipped on this branch. The corrected replay awaits the user's visual verdict. No production default has been selected. Keep the simpler Balanced flow as the comparison baseline. The user questioned whether the extra reviewers improve quality. Test this across subjects before changing defaults.

### Engineers Day four-way test

Local gallery `Free_hand_outputs/eng4/compare.html`. One handmade brief, square KCT source logo, seed 803172, four independent ComfyUI jobs. Each Codex planner call and each critic call used a fresh agent without conversation history. DeepSeek used the configured TokenHarbor model. The handmade design stayed hidden. Times include recovery and orchestration.

| Output | Version and planner | Time | Outcome |
|---|---|---|---|
| A | Previous, DeepSeek | 8m 04s | Blueprint and calipers. Required a rectangle format conversion and removal of unsupported full photo opacity. |
| B | New, DeepSeek | 10m 23s | Cable-stayed bridge. Background request retried with a JSON reminder after HTTP 400. Both drafts failed the phone logo check. Review draft only, no typography pass. |
| C | Previous, Codex | 4m 02s | User's clear preference. Steel bridge, large headline and strongly separated milestone. Both comparison orders chose the revision. |
| D | New, Codex | 5m 39s | Globe with copper circuits. Typography specialist proposed no edits. |

The previous implementation was `8ca56d7`. The new runs used the development tree before the logo fix, now included in `ddf52c4`. Codex used six versus ten calls. The old and new results differ in artwork too. This is one preference result, insufficient to attribute quality to any one component. The DeepSeek recovery steps were local adapter interventions. Check for the same schema and provider failures on future unassisted runs.

### Logo fix and verification

The archive's existing classifications cover 205 handmade posters, 179 with wide marks. All 18 KCT headers were inspected individually. The standalone compact marks on two reunion posters and Engineers Day were around 28-33% of the canvas width. C's tile occupied only 15%. The old transparent selection path only recognized the local rectangular KCT source.

Balanced now recognizes both local KCT sources. A small square input can become a navy or white horizontal signature, trying 56%, 48% and 40% widths with alignment, collision and contrast checks. Explicit variants, aspect overrides and `--keep-logo` preserve user control. Other institutions retain their own assets. The typography replay respects the selected mark. A small standalone fallback tile is flagged for recomposition.

Local files `Free_hand_outputs/eng4/mark.html` and `Free_hand_outputs/eng4/C_integrated/poster.png` show the corrected C. This was a fixed-art replay through the renderer. Only logo-region pixels changed. The navy signature measures 605 px on a 1080 px poster and passed phone checks. A no-edit typography replay was pixel-identical. Replaying B cleared the logo issue. D retained centre alignment. A's protected subject covered the entire header and still needs recomposition. Keep those replays separate from the original four-way results.

### NAAC feedback

The user rejected the dark glass concept and later liked the ivory redesign's typography and layout but disliked its plain golden background. The previous branch independently chose similar gold rings and ivory paper. The extra stages did not resolve the lack of variety here. Use the archive to learn subject-specific background treatments. Avoid copying a reference into a blind test.

## Branch map and recovery

Start with `git status -sb`, `git branch -avv` and `git log --graph --decorate --oneline --all -20`. Historical branch names may exist only on the original machine. The baseline commit is an ancestor of this branch and can be checked out by hash. The background, typography, concept review and logo changes are committed.

| Branch and local tip | What it explores | When to use it |
|---|---|---|
| `classic-solver` • 57c319f | Legacy component planning with deterministic layout, compilation and checks | Historical baseline for geometry and brand constraints |
| `freedom` • fbf53c0 | Multimodal freehand designer driving VectorCraft directly | Earlier exploration of creative control |
| `main` • e129fd2 | Freehand v2 is the default on this line | Compare against the repository default. The current v3 work is on a divergent line |
| `zone-solver` • be95587 | Constrain placement to zones, including speaker and typography work | Trace the origin of deterministic placement experiments |
| `design-priors` • b62eae6 | Learns design observations from the handmade corpus and connects them to prompts and placement | Investigate how to reuse institutional design knowledge |
| `fresh-review` • 895dc28 | Freehand v3, Balanced planning, review, readability, masking and section-aware backgrounds | Stable local checkpoint before the prompt regression study. Last observed origin/fresh-review was a6c07c1 |
| `experiment/planner-regression` • 8ca56d7 | Adds [archived prompt sets and comparison logic](scripts/planner_regression) | Isolate prompt changes using the same renderer |
| `experiment/background-designer` • ddf52c4 implementation | Two-stage backgrounds, brand integration, optional type specialist, independent concept and canvas review | **Current development target** |

The current history passes through zone-solver, design-priors, fresh-review and the regression checkpoint. Main diverged at 4d8d0a8. Freedom is a separate earlier exploration. These branches document different approaches. There is no controlled benchmark ranking all eight branches.

### How to compare versions safely

Use a separate detached worktree for a committed baseline, keeping the active checkout intact. For example, from the root run `git worktree add --detach ../Image_Generation-baseline 8ca56d7` if that destination is free and permitted. A worktree contains committed files only. Verify the interpreter, fonts, VectorCraft CLI, local brand files and brief paths. Run from each worktree's own root and print the imported module path to confirm the intended code is loaded. Use separate output folders. Never copy the experimental Python modules into the baseline to make a test pass. If an older version lacks a feature, record that difference. Do not run a blind branch comparison until the input copy, asset availability and actual model configuration are comparable.

## What we tested and why it matters

Keep three variables separate. A **branch** identifies code, a **mode** selects behaviour within a version, and a **model** supplies decisions. A prompt experiment can use the same model and code throughout. A fresh end-to-end comparison changes the artwork too, so it cannot by itself prove that typography caused a win.

| Evidence | Question asked | What was learned |
|---|---|---|
| Sun Prints (`Free_hand_outputs/sunprint_deepseek_blind/index.html`) and faculty recruitment (`Free_hand_outputs/faculty_pair/index.html`) | Can a cheaper planner compete, and does density explain failures? | The user liked DeepSeek's emphasis and typography in Sun Prints, then disliked its recruitment results. Later sparse briefs also disappointed. Text density alone cannot explain the variation. These were different briefs |
| Engineers Day prompt study (`Free_hand_outputs/regression/index.html`) | Did accumulated prompt rules reduce creativity? | A used current Balanced prompts, B restored Sun Prints system prompts, C used shorter prompts. All used the then-current renderer, same brief, seed and available horizontal logo, with independent artwork. A and B both chose a bridge. C needed a schema retry. B was not a replay of the historical runtime |
| Specialist comparison (`Free_hand_outputs/regression/specialists.png`) | Can a specialist improve an existing composition without moving everything? | A was the original, B added background layers, C reused those layers and adjusted typography. The type agent reduced DAY from 296 to 230 px and tracking from 312 to 35. The user still found the background too subtle. This is a different A/B/C test |
| River Watch model comparison (`Free_hand_outputs/river2/index.html`) | How do two planners perform end to end? | Synthetic brief, independent ComfyUI images. Codex finished in 5m 33s. DeepSeek stopped at 7m 58s because a tie selected a draft below the font minimum. Separate diagnostics brought processing time to 9m 52s. The revised draft had passed. This motivated better selection logic |
| River Watch logo and composition study (`Free_hand_outputs/two_stage/identity.html`) | Is the blue logo tile a model problem? | A positioning bug skipped the nearest legal top margin. Replaying the same plan fixed the logo. A separate fresh layout used the same photograph with curved fills. Only the logo replay isolates the renderer change |
| NAAC before and after (`Free_hand_outputs/two_stage/naac_goal_completed/compare.html`) | Can the system challenge a technically valid but irrelevant idea? | Real handmade brief. The old director illustrated double validation with glass. Downstream stages polished the weak premise. The new independent choice favoured an embossed credential. See the evidence section below for limitations |

Earlier in the project some attractive Codex versus DeepSeek outputs came from standalone scripts. Never use those as proof of production capability. Within v3, controlled, creative-first and Balanced were experiments in how much guidance the planner needs. Read the CLI and saved request packets to establish which mode actually ran. The most recent trials use Balanced with optional background design. The root README also describes older pipelines.


### Files to preserve

Keep local archives, brand assets, evidence and adapter scripts private. Prior external upload permissions were scoped to particular experiments. The production code and tests are tracked on this branch.

## How the user wants experiments run

- A **Blind Run** using Codex means a fresh subagent with fork_turns="none" for each model call. Provide only the exact harness system.txt, user.json and stage images. Have it write response.json atomically. No conversation history, original handmade design, design hints, competing outputs or manual layout edits. The supervisor can extract requirements, run the pipeline, inspect results and report findings.
- Be precise about which stages used the production harness, local adapters, saved artwork, manual fixes or separate diagnostics. A CLI flag alone does not establish which model ran. Earlier script experiments caused confusion.
- For independent end-to-end model comparisons, use identical content and assets, separate fresh ComfyUI jobs and independent prompts. Record wall time per stage, retries and errors. Fixed artwork is appropriate for isolated comparisons when disclosed. Prefer real handmade briefs, linked full-size PNGs and side-by-side HTML.
- User values subject-specific creative direction, professional college aesthetics, visible integrated top branding, readable typography, intentional space and variation across the reading area. Avoid generic dark fields, heavy glow, flat white filler, oversized type, crowded footers and arbitrary boxes. The reviewer should explain visible problems and their impact. The planner chooses the fix.

## How the current implementation works

Read [the CLI](poster_agent/freehand_v3/__main__.py) and [orchestration](poster_agent/freehand_v3/direct.py). The latest pathway is opt-in with `--direct --balanced --visual-review --critic --deepseek --background-design --generate-at URL` plus brief, fresh output directory, seed and logo. Normal live CLI uses cloud providers. The local Codex adapter replaces planner and critic clients. Use the current device's configured ComfyUI endpoint. The free TokenHarbor planner tries TOKENHARBOR_API_KEY first and TOKENHARBOR_API_KEY2 on eligible fallback. OpenRouter is the normal cloud critic. Do not assume a past rate limit means a permanent quota exhaustion.

1. [direction_review.py](poster_agent/freehand_v3/direction_review.py) obtains an objective and three concepts in one response. A separate critic sees the concepts without the director's ranking and can reject all once. The designer receives the alternatives and can override the recommendation.
2. [background_designer.py](poster_agent/freehand_v3/background_designer.py) refines the image prompt and paints a canvas before composition. Early layers allow opaque fills and cubic boundaries. The independent critic checks the actual designed canvas. A rejected canvas gets one fresh attempt. Supplied artwork and graphics-only entry paths skip the generated-art concept tournament.
3. [balanced.py](poster_agent/freehand_v3/balanced.py) checks 27 overlapping regions on a 48 by 60 image for dark, low-variation areas. This is a heuristic. Even one flagged window can prevent selection in background-design mode. Test for false positives on purposeful dark designs. [creative.py](poster_agent/freehand_v3/creative.py) tries legal positions and transparent KCT logo variants before the opaque fallback.
4. [critic.py](poster_agent/freehand_v3/critic.py) routes high-severity concept failures to regeneration when possible. The guided replacement starts from the original brief and repair outcomes. Medium or high background findings can trigger a masked second pass on the revision. The harness compares first and revised drafts in both orders. Review selection.json, background_status.json and the actual PNGs.
5. [typography_designer.py](poster_agent/freehand_v3/typography_designer.py) is a separate optional post-pass. It constrains edits and replays the production renderer. The core CLI does not automatically invoke it. The local NAAC runner explicitly chained it where no late overlay existed. Check final/poster.png separately from poster.png. A late overlay and a new typeset render need careful coordination.

## Evidence and reproduction

- Handmade source (`review/accreditation/original.jpg`) extracted from Posters/KCT/NAAC_ posters_3.jpg inside data/raw/Posters.zip. Brief (`review/accreditation/brief.json`) retains historical copy, including the grade A++ and CGPA of 3.62. The council name was retained as text because the harness accepts a single institutional logo. The original NAAC emblem was omitted. The claim was transcribed, not independently verified.
- Earlier run (`Free_hand_outputs/two_stage/naac/compare.html`) favoured a secondary detail, double validation. ComfyUI produced three glass plates. The old reviewer treated this as a plaque and requested minor edits. The old final surface flagged 23 of 27 regions under the new check.
- New run (`Free_hand_outputs/two_stage/naac_goal_completed/compare.html`) independently selected an embossed gold credential on textured ivory. Fresh ComfyUI artwork, seed 731009. An interruption required resuming with saved inputs, responses and that same new artwork. Do not present resume time as end-to-end time. The revision kept Tamil Nadu together and emphasised CGPA of 3.62. Final copy matched all fields over 13 lines, no typography audit issues, no asset issues and zero flagged flat dark windows. The duplicate college name and dense lower copy still deserve human review.
- Saved model packets (`review/two_stage/naac_goal`), initial adapter (`review/accreditation/run.py`), resume adapter (`review/accreditation/resume.py`), comparison builder (`review/accreditation/compare_goal.py`). These are local experiment scripts. Do not rerun against existing outputs. A fresh run needs a unique arm, a correct brief, endpoint and seed. The adapter waits up to 1200 seconds for each response and requires orchestration. The resume script hardcodes the prior artwork. No pending jobs.
- River Watch comparison (`Free_hand_outputs/two_stage/identity.html`) used a synthetic brief and fixed artwork to isolate logo and composition changes. Engineers Day comparison (`Free_hand_outputs/regression/index.html`) compared current, archived and simplified prompts.

## Verification and proposed next experiment

Run from the project root in PowerShell.

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_direction_review.py tests/test_background_designer.py tests/test_direct_creative.py tests/test_cloud_critic.py tests/test_typography_designer.py
git diff --check
```

Latest focused result on the original device was 73 passed and 6 deselected. An earlier full suite had 314 passed, 26 deselected and two legacy failures in tests/test_decor.py and tests/test_skills.py. Those failures reproduced with freehand_v3 disabled. The full suite has not been rerun after the latest changes.

Suggested next steps, subject to the user's feedback
- Review the corrected C with the user. Check DeepSeek schema validity and JSON-mode compatibility. Test other real briefs with different densities and occasions.
- Exercise the high-severity regeneration path end to end. The fresh NAAC run needed a minor revision only. Automated tests cover routing and retry logic. Check that a rejected first concept cannot be promoted when a replacement fails.
- Monitor cost, extra model calls and dark-field false positives. Check the final rendered poster after typography edits because the earlier blind comparison precedes those edits.
- If asked to checkpoint, review all tracked and untracked source changes and stage explicitly. Do not include private experiment data.


### Proposed benchmark for the next agent

This is a suggested experiment, not a completed result or an instruction to start paid requests. Follow the user's next message first.

1. Select unseen handmade briefs across a sparse celebration, a technical workshop, a dense announcement, recruitment and an achievement. Preserve logos, portraits, contact text and QR destinations where supported. Record missing assets. Keep the reference poster hidden.
2. For a code comparison, hold the model and brief fixed. Compare a committed v3 baseline with the current workspace. For a model comparison, hold the harness fixed and give Codex and DeepSeek independent art direction and fresh generation. For a single-stage test, lock the source image and other decisions. Label these as separate experiments.
3. For each run log branch, commit and uncommitted changes, prompt set, planner and reviewer identities, flags, seed, retries, provider errors, stage timings and final selection. Save source artwork, canvas, first draft, revision, post-pass result and editable file. Record failures even if a diagnostic continuation succeeds.
4. Present anonymised outputs at equal size beside the handmade original. Let the user judge concept relevance, legibility, branding, hierarchy and professional finish. Report the strongest visible defect, all missing copy, audit results, runtime and any manual intervention. Compare the user's verdict with the critic's. The pipeline's two-order vote only compares a draft with its revision.
5. Prefer the simplest configuration that consistently earns the user's preference across categories at acceptable latency and cost. There is no agreed numeric acceptance threshold. Avoid declaring a winner from one seed.

Set `$env:COMFYUI_URL` to the authorized server URL first and verify the private inputs exist. Example of the live cloud path from the repository root, for use only with approved inputs and configured services. Replace the example output directory for every run. This sends data to providers. It does not invoke the zero-context Codex adapter or the optional typography post-pass.

```powershell
.venv/Scripts/python.exe -m poster_agent.freehand_v3 review/accreditation/brief.json Free_hand_outputs/new_trial --direct --balanced --visual-review --critic --deepseek --background-design --generate-at $env:COMFYUI_URL --seed 731009 --logo brands/kct/logos/rectangle.png
```
