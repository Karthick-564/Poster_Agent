# Freehand v3

## Academic poster design

[Shared planner guidance](../poster_agent/freehand_v3/principles.py) applies to new artwork
in both modes and to standard v3 layouts. Direct layouts use the compact design brief with optional styling tools from the middle-column experiment. Explicit creative direction takes priority.
Saved plans replay their existing choices. External planners should read the current
`--direct --contract` output for each brief, since archived prompts predate these changes.

### What the KCT examples show

I reviewed the 18 JPGs in [the KCT catalog](../data/samples/catalog_posters/KCT).
For a rough brightness check I scaled each image to fit 145 × 246 pixels with
its proportions intact and compared counts of grayscale values at least 200
and below 80 on a 0–255 scale. In 16 files, light pixels outnumbered dark ones.
This sample includes related recruitment variants. The measurement includes
photos, lettering and margins, so it describes overall brightness only.

### Tonal balance and headline design

The two Team Sakthi Racing recruitment references concentrate white space around
the role list. Dark tires, vehicles and a strong bottom edge give the composition
weight. On grayscale thumbnails fitted to 300 × 500, pixels below 90 in the bottom
third accounted for 45% and 51% for those references and 9% for each original
generated draft. This comparison describes a particular pair of designs. Choose
the position and size of the photographic area from the subject and copy.

The racing headlines give the qualifier its own scale and color while keeping
the main words tightly grouped. The Open Day example stacks large type between
sports photos. The Onam invitation pairs a strong title with a fine secondary
line and repeats the red of the textile. Each makes a different choice about the
relationship between lettering and image. In v3, a planner can split one field
across adjacent spans with independent sizes and colors. Preserve reading order
and allow enough room for the actual glyphs. Custom lettering and text cutouts
in handmade work exceed the current line renderer's capabilities.

| Reference | Design decision to carry forward |
| --- | --- |
| Eng Mechanics | Keep the title dominant. Give the portrait, speaker role and schedule distinct breathing room on a light surface. |
| Kgeo Courses | Confine dramatic artwork to the opening. Keep the five program descriptions easy to compare on white, with durations aligned and space around the QR. |
| PCB Design ECE | Use a restrained technical accent and a quiet field for speaker details. |
| Bioindustry Conclave | Use a subtle tint around the heading and consistent alignment for a dense speaker list. |
| Creative Weaves | A dark, image-led invitation can suit a short creative brief. Choose mood from the event and content density. |

### Applying the research

* **Hierarchy and type.** Start with one clear headline and one relevant image.
  Use one or two families. Segoe UI Bold and Regular are available through
  `sans` and `ui`. For a formal lecture, Georgia can carry the title while Segoe UI
  carries logistics. Keep long descriptions out of condensed display type.
  These are available substitutes. Exact fonts in the handmade files were not verified.
  [Northwestern flyer guidance](https://www.northwestern.edu/brand/applying-the-brand/signage-environmental-branding/flyers.html)
* **Identity.** Preserve the supplied logo artwork, proportions and clear space.
  Prefer a supplied dark mark on pale paper. With a white mark, use a locally
  darker part of the photo or a restrained header. Avoid a glow or shadow.
  [Northwestern Engineering identity guidance](https://www.mccormick.northwestern.edu/marketing/logos-and-branding/)
* **Color.** Let white space carry the information. Use the institutional palette
  when available and reserve an accent for priority details. The sample palette
  below is a design proposal for this project, not an official KCT standard.
  [University of Florida color guidance](https://brandcenter.ufl.edu/colors/)
* **Legibility.** On solid paper `#F8FAFC`, navy `#172943` measures 13.99:1,
  slate `#263548` measures 11.91:1 and teal `#006B68` measures 6.08:1.
  Check actual contrast over photos and gradients at the intended viewing size.
  Use 4.5:1 for body copy and 3:1 for large type as digital design targets.
  [W3C contrast guidance](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum)

For review, open the poster at phone width. Check whether the subject, organizer
and next action are immediately apparent. Read the smallest description, compare
each duration with its program, and scan the QR from the full poster. If the hero
is too busy, revise the artwork or move the copy before shrinking the type.

## Running v3

Use `python run_poster.py --freehand-v3 --help` for this designer's options.
The first argument can be a brief folder or a YAML file. The second is the destination
folder for the PNG and editable document. For example, choose `Free_hand_outputs/v3/new-draft`.
The existing run_poster and web defaults are unchanged.
Use the project's Windows environment with VectorCraft and the system fonts named in
[design.py](../poster_agent/freehand_v3/design.py). Run from the repository root.

## Local design

Start with a brief YAML in story, fourfive or square format. Choose a transparent horizontal
white logo suitable for a dark background. Supply your own paths below. Use a new output
directory for every revision. The project ignores files under runs/.

```powershell
python run_poster.py --freehand-v3 brief.yaml runs/draft1 --logo wide.png --contract
python run_poster.py --freehand-v3 brief.yaml runs/draft1 --logo wide.png --art art.png --plan plan.json
```

The first command prints the planner instructions and exact field dictionary. Give them and
the art to a designer or model. The second renders a saved plan offline.
Omit --art for a solid color or a gradient. The default background crop fills the canvas.
For a landscape image, add `"panorama": [540, 80]` to show the entire width starting
at y=540 with 80px fades into the base color at both ends. Adjust these numbers to fit
the scaled image below the logo. For a local bottom-aligned cutout use
--subject person.png with an additional JSON property `"subject": [x, width]`.
Use an already isolated subject. Its aspect ratio is preserved. Check its visual relationship
to the copy manually. Use the same source assets for all planners.

Here is a minimal plan for a brief containing only an event_title and date.

```json
{
  "concept": "Open space",
  "logo": "left",
  "base": "#091830",
  "opacity": 95,
  "fades": [["top", 0.6, 0.85, "#00142A"]],
  "rules": [[54, 500, 740, 2, "#99E8FF"]],
  "lines": [
    ["event_title", 54, 240, 970, 123, "sans", "#FFFFFF", "l", 0],
    ["date", 54, 550, 970, 50, "mono", "#99E8FF", "l", 0]
  ]
}
```

Every line consumes the next N whitespace-separated words from a brief field. Zero takes
the remainder. Use multiple rows to vary size, typeface, alignment and position within a
single title. Fields retain punctuation and case. Whitespace is normalized. The renderer
shrinks oversize text to a 25px minimum and rejects any remaining overflow, missing or
repeated words, geometry collisions among text and rules, and intrusions into the top logo
region. It checks exported text and compares RGB renders after reopening. The document,
preview, reopened preview, plan and measured text positions are kept together.
A failed export may leave a partial directory. A successful exit is required before review.

## Artwork and model calls

For just the artwork stage, create art.json with prompt (string), seed (integer) and height
(1080, 1350 or 1920). The saved job ID supports retrying retrieval with the same command.
The server returns a JPEG preview at quality 97, stored as PNG.

```powershell
python -m poster_agent.freehand_v3.art art.json art.png --server http://localhost:8188
```

The following optional commands use TokenHarbor's free DeepSeek model. Only use material
approved for the provider. The adapter sends the exact printable fields, style notes,
meaning hint and any selected art, preview, prior plan or feedback. A preview may include
institutional or personal information. The separate logo file stays local. The second
key is reserved for a rate or quota limit. Keep both in .env. For other providers, use the
same contract offline or pass a compatible LLM to planner.plan.

```powershell
python -m poster_agent.freehand_v3 brief.yaml runs/auto --logo wide.png --deepseek --generate-at http://localhost:8188 --seed 23 --repairs 1
python -m poster_agent.freehand_v3 brief.yaml runs/revision --logo wide.png --deepseek --art runs/auto.art.png --previous runs/auto/plan.json --feedback "Emphasize the date" --repairs 1
```

--generate-at first asks for an art prompt, sends that prompt to ComfyUI, then sends a
thumbnail to the planner. Reuse the saved art with --art after a provider interruption.
--repairs allows up to three additional attempts for invalid design or layout data.
--preview adds a visual reference to a revision. Each returned plan is recorded beside
the output folder with timing and key slot. No automatic taste scoring or local VLM runs.

## Scope

Check dates, contact details, logo authorization, contrast over artwork, supplied photos,
and visual hierarchy yourself before release. This path does not implement the full
production brand profile, multi-speaker and partner asset placement, QR codes or print
preflight. It does not publish automatically.

The two blind planner comparisons used a separate drawing script with independent
backgrounds and layouts. Those results measure first drafts from each planner.
They do not establish which planner performs better through v3. In particular, passing
the v3 overlap checks still allows closely spaced text and small type on busy images.
For a comparison within v3, keep the brief, artwork, logo and repair budget identical.
Save each planner's first attempt and compare the exported posters at their intended
viewing size. Keep local reference posters and identifiable briefs out of Git.

Run the targeted suite including the VectorCraft round trip with
`python -m pytest tests/test_freehand_v3.py -m "slow or not slow" -q`.

## Direct composition

Use `--direct` for model-selected line positions, type sizes, gradients, rectangles,
logo placement and optional portrait or QR placement. For example:

```powershell
python run_poster.py --freehand-v3 event/brief.yaml drafts/event --direct --logo mark.png --subject speaker.png --deepseek --generate-at http://localhost:8188 --seed 231207
```

Use a new output directory for each run. With `--deepseek`, TokenHarbor receives
the brief fields and direction, then the same information with a background preview.
ComfyUI receives the artwork prompt. Use `--art background.png` to reuse artwork.
The renderer places local assets and fits each line to its assigned width.
Use `--qr code.png` for a square code with its margin. Portraits use a centered
circle by default. Supply `--portrait-crop CX CY DIAMETER` in source pixels
to select a face. An explicit `--logo-aspect` overrides the image width/height ratio.

For custom canvas sizes or anonymized planning, supply a JSON brief such as
`{"canvas":[1440,2036],"assets":"White logo, square QR","fields":{"title":"Open Day"}}`.
Use `--copy local.json` for local field replacements with matching keys and word
counts. Use `--contract` to inspect the planner inputs. To reproduce a layout
offline, use `--plan drafts/event/plan.json --art drafts/event/background.png`
in place of `--deepseek --generate-at ...`, with the same brief and assets.
Inspect `lines.json` for actual font sizes and bounds. The renderer rejects leftover
copy and preserves the planner's positions, including any overlaps.

### Optional drawing controls in direct mode

Append a style object to any existing rectangle or text line. The following
pair rotates a caption and its background around the same canvas point.

```json
{
  "rectangles": [[60, 200, 320, 72, "#163865",
    {"radius": 36, "angle": 3, "pivot": [220, 236], "z": 40, "shadow": [0, 4, 8, 30, "#112233"]}]],
  "lines": [["heading", 0, 80, 220, 280, 38, "bold", "#FFFFFF", "center",
    {"tracking": 80, "angle": 3, "pivot": [220, 236], "z": 41}]]
}
```

Tracking uses thousandths of an em. Positive angles rotate counterclockwise.
Shadow values specify horizontal and vertical offset, blur, opacity percentage
and color. The renderer consumes words in plan order and draws in ascending z
order. Ties preserve insertion order. Photos default to 5, rectangles to 10,
supplied marks and portraits to 20, and text to 30. Use `asset_z` to override
the order of logo, portrait or qr. Base art and fades come first.

Use `"photos": [{"source": 0, "box": [0, 1100, 1440, 580], "focus": [0.5, 0.56]}]`
with background opacity 0 to position a cropped photograph. Each additional
`--photo path` supplies a local image numbered from 1. Only the count is passed
to the planner. Focus selects the fraction of excess width or height cropped
from the left or top. Use radius for round corners or ellipse for an oval mask.
Check the render visually. Rotated text bounds are estimates and exclude shadows.

### Phone typography and contrast

Direct mode checks the rendered draft against a background-only pass, saves
`typography.json`, and warns about flagged lines. Add `--readable` for a nonzero
exit status when there are warnings. A saved plan retains its positions.

* Measure the fitted font size at display width. Divide by four for a 1440px
  poster shown at 360px. Use 64px body text where possible, 72px or more for
  actions and 48px as the compact-detail floor on that canvas. These are project
  targets. The 12px floor is a compromise for dense posters. The GOV.UK type
  scale uses 16px as its small text size. Keep the words intact, split at natural
  pauses and reduce photo area before squeezing the type.
  [GOV.UK type scale](https://design-system.service.gov.uk/get-started/new-type-scale/)
* Use a display face for short phrases. Compare regular and semibold at actual
  viewing size. Check lowercase height, stroke thickness, counters and digits.
  Avoid thin, tightly tracked, italic or all-cap paragraphs. Use alignment,
  weight and spacing to support hierarchy even in grayscale.
  [Home Office typography](https://design.homeoffice.gov.uk/accessibility/page-structure/layout-typography)
  [Colorado Boulder digital signage](https://www.colorado.edu/service/digital-signage/2021/09/23/digital-signs-content-accessibility)
* The audit compares specified foreground ink with the background under changed
  pixels inside each estimated line box. It flags fifth-percentile contrast below
  4.5:1, or 3:1 for type at least 24px at preview width. This heuristic can miss
  small patches, partial occlusion and thin strokes. Adjacent text and shadows
  can affect the sample. Always inspect the scaled image. Color alone should
  never distinguish actions. Use a quiet field under essential copy.
  [W3C contrast](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum)
  [Yale poster accessibility](https://guides.library.yale.edu/academic-poster-resources/accessibility)

### Optional local design knowledge

Add `--knowledge` to a v3 `--direct` planning command. Use `--contract` to inspect the two prompts offline. Saved plans replay unchanged.

The planner matches words in printable fields, prioritizing titles and event labels. Unknown subjects use the event profile. Each profile combines editorial suggestions with measurements from the local poster collection. The art prompt gets an image idea and background tone counts. The layout prompt gets grouping and logo advice, tone counts and a median title/body ratio when at least three measurements exist. These are suggestions. The renderer does not enforce them.

The packaged knowledge.json contains 15 profiles based on 198 matched posters. Production needs no reference uploads or corpus access. This option adds only text to existing requests. The visual planner still receives the current background.

To refresh, run `python scripts/build_poster_knowledge.py` from the repository with the local catalog and feature cache available. Review PROFILES when updating the editorial guidance. The script excludes the Edge AI, Onam and Quorum comparison references, including both Onam files.

### Spatial review

Add `--spatial` to `--direct --deepseek` for two layout calls. Both see the current background. The first marks subject regions in canvas coordinates. The second receives the draft and measured ink bounds from local typesetting, including any width fitting. Local replacement strings stay local. Geometry can reveal approximate string lengths. The second call runs even when no warnings appear, so it can review grouping visually.

Inspect first.json, first_spatial.json and spatial.json in the output directory. With `--plan`, the flag only audits the supplied draft. With `--contract`, it prints first-pass instructions. Warnings use zero-based indices. Checks cover text intersections, unusually large vertical gaps after a title and proximity of lines or untransformed rectangles to model-identified subject boxes. They can miss misidentified subjects, photo crops, rotated shapes and other assets. Check the final render visually.


### Creative options and draft retention

Use `--direct --creative` for the extra layout capabilities and spatial comparison.
To inspect instructions without a network request, run

```powershell
python run_poster.py --freehand-v3 brief.json outputs/example --direct --creative --contract --logo brands/kct/logos/rectangle.png --logo-variant compact brands/kct/logos/quadrangle.png
```

Replace `--contract` with `--deepseek --generate-at http://localhost:8188` to plan and generate.
One art request proposes three directions and picks one. Only that prompt goes to
ComfyUI. See direction.json for all three options, selection and reasoning.
Supplying `--art background.png` skips exploration and generation. Two layout
calls see the original background. No rendered poster is sent for visual review.

- Repeat `--logo-variant NAME FILE` for approved assets, including any transparent or
  monochrome versions. The default name is `original`. The planner sees names,
  aspect ratios, transparency and median visible colors. It can request a header
  using rectangles. The renderer preserves each supplied logo and its proportions.
- A line can end with `{"runs":[[1,"book","#FFFFFF"],[2,"sans","#FFEA90"]],"outline":[2,"#182030"]}`.
  The three words share a baseline. Each run is editable. Outlines use offset live
  copies, so editing the outlined word requires updating its copies too.
- Optional `foreground_z` requests local OpenCV GrabCut using subject boxes. A
  full-frame transparent overlay restores the foreground above lower layers.
  Inspect fine edges and any intentional overlaps. Boxes are approximations and
  the spatial audit can flag deliberate intersections too.
- Both live `--spatial` and `--creative` keep first/ and revision/ with independent
  render files. The selected draft is copied to the output root. Open index.html
  for comparison. selection.json records the score tuples. Critical issues such as
  invisible text, clipping and text collisions take priority, followed by typography
  warnings, then spatial warnings. Ties keep the first draft. This measures
  readability and placement only. A failed candidate has an error.json file.
- To compare saved drafts offline use `--direct --art background.png --plan first.json
  --compare-plan revision.json` with the same assets and local copy. A single saved
  plan renders once and skips all model calls.

### KCT horizontal logo

With the local KCT 2020 guide and PyMuPDF installed, run `python scripts/build_kct_marks.py`
to rebuild the two transparent derivatives from the page 6 vector. They follow the
frameless treatments seen in campus posters. They have no separate approval status.
The guide and brand files stay local. In creative mode with `--logo brands/kct/logos/rectangle.png`,
the original horizontal choice uses the higher fifth-percentile contrast over the
mark at its planned position. Both variants must be present. Contrast below 4.5
for both, an explicit aspect override or `--keep-logo` preserves the supplied artwork.
Balanced also recognizes the local KCT `quadrangle.png`. An explicit variant list,
aspect override or `--keep-logo` disables automatic substitution. Other institutions
keep their own assets. Inspect `logo.json` for the supplied file, chosen tone,
placement and phone-size check.

The archive's manual labels identify 179 wide marks across 205 handmade posters
from multiple institutions. Among the 18 KCT examples, the compact marks on the
two reunions and Engineers Day occupy roughly 28-33% of poster width, centred in
deliberate space. Creative Weaves uses a white horizontal mark about 56% wide.
Electrical and PCB events share their header with partners. These observations
inform placement without defining brand specifications.

For a small square KCT input, try a transparent signature at 56%, 48% and 40%
width, preserving alignment and excluding text, subjects and partner photos.
Respect a planned horizontal width before trying smaller sizes. If no candidate
fits, retain the supplied square and report an undersized standalone tile below
20% width for recomposition. Use `--keep-logo` when the original square is required.

### Typography and composition plan for creative mode

1. Explore three complete poster concepts. Each direction describes type hierarchy,
   copy placement, motif and subject. Only its separate unlettered prompt goes to
   ComfyUI through `--generate-at`. The chosen direction travels to both layout calls.
   With `--art`, the caller supplies the image and exploration is skipped.
2. Plan for a 12 px minimum at 360 px wide. This is a project threshold.
   Typography is fitted with local fonts. `type_fit.json` records fitted sizes for
   undersized lines, approximate required widths and consistency warnings for
   repeated field families. The width estimate scales ink width, so actual fitting
   can vary with hinting and rotation.
3. The revision receives measurements and grouping warnings. Prefer phrase breaks
   or more space over smaller type. The selector protects the smallest fitted size
   per field up to the threshold unless the critical issue count drops. Inspect
   `smaller_fields` in selection.json. Neither call sees the rendered poster.
4. Optional graphics use the local brands/icons library and field keyword matcher.
   Example `{"box":[80,540,42,42],"field":"theme_lines[0]","icon":"heart","color":"#203831"}`.
   Custom paths use a 100-unit SVG viewBox, for example
   `{"box":[50,240,120,60],"path":"M5 70 Q45 5 95 40","color":"#203831","weight":4}`.
   Generated SVG files are local to each draft. Brand assets are workspace resources.
5. Evaluate the horizontal KCT mark over the planned surface. Prefer the requested
   location when clear and readable. Otherwise test upper left, center and right
   positions avoiding text, portraits, partner photos, graphics and subject boxes.
   Fall back to the original if no candidate passes.
6. Validate using the same brief and background. Check exact copy, phone-scale
   sizes, contrast, group spacing and remaining collisions alongside the renders.
   Consistency and collision checks are approximate for intentionally layered designs.

### Artwork palette

Live direct creative planning samples the background locally after generation or
loading an existing image. Both planning calls receive art_palette. Inspect
palette.json in the draft directory. Saved plans keep their original colors.

The sampler quantizes a thumbnail to 12 colors, omits near duplicates and shows
up to six swatches. Percentages describe individual bins and may sum to less
than 100. The anchor is the largest retained chromatic bin covering at least 5%
of the image, falling back to the largest bin. Hue distances up to 45 degrees
are related and distances from 150 degrees are opposite. A dark shade and light
tint supply an optional pair for type and solid surfaces. Its contrast applies
only to those two flat colors. Rendered typography checks still apply.

A ten-poster sample from the Kumaraguru Institutions catalog showed both repeated
artwork colors (Kootu Gaana) and accents from campaign identity (Red Bull National
Finals). These observations inform suggestions, with no forced palette.

### Creative-first experiment

Use `--direct --creative-first` instead of `--creative`. This enables the same
drawing tools and two drafts. The short initial contract omits numeric targets
and palette advice. The refinement call receives measured type and spacing,
palette and optional knowledge. Both drafts remain editable. Critical failures
and typography determine selection. Subject proximity and spacing are advisory.
First wins ties. With supplied artwork, the three-way image exploration is skipped.

### Balanced mode

Use `--direct --balanced` in place of `--creative` or `--creative-first`.
The default stays unchanged. Live generation uses one three-concept art call,
one background and two layout calls. Supplied artwork skips art direction.
Add `--knowledge` for category observations. Both calls can use palette data.
Only the background preview and structured inputs go to the layout model.

First-pass feedback includes type fit, spacing and asset geometry. Logos and
small supplied photos get a clearance check against measured lettering. The
reviewer is asked to keep deliberate overlaps and make minimal repairs.
Selection compares critical errors, typography warnings and consistency, in
that order. Subject proximity is advisory. The first draft wins ties.
Inspect assets.json in each draft. If the winner still has asset errors, the CLI
keeps the files and reports failure. Supply only photos needed in the result.
Geometry checks can miss partial occlusion, rotation, clipping and low-contrast
logos. Always check the final artwork.

### Art direction for generated backgrounds

Balanced and Creative First ask for three ideas in one art planning call. Each proposes a medium, a subject-specific visual idea, a relationship between headline and artwork, a layout direction and an unlettered image prompt. Only the selected prompt goes to the image generator. The layout planner gets the selected concept and the resulting artwork. Supplying existing artwork skips generation.

Review the thumbnail with the words hidden. Can a viewer infer the subject? Then check whether the title uses the geometry of the artwork and whether details remain readable. The schema rejects repeated ideas or prompts after normalization. Visual distinctness still needs human review.

Design references include [Cooper Hewitt on scale and storytelling](https://www.cooperhewitt.org/2015/02/05/cooper-hewitt-to-present-special-exhibition-how-posters-work/) and [Pentagram's Well Woven identity](https://www.pentagram.com/work/well-woven), where weaving informs the graphic structure.

### Balanced image visibility

Before revision, first_visibility.json estimates cumulative gradient coverage and the fraction of each subject intersected by text bounds. Axis-aligned fades inside the canvas are clipped at their transparent endpoint. Diagonal fades still use the full canvas.

Both exports use the same initial subject regions for scoring, falling back to revision regions when necessary. In visibility.json, relative_change measures mean absolute RGB change between art and backdrop divided by mean source intensity with a floor of 32. Letter_fraction measures the fraction of sampled pixels that change by more than 24 in any channel after text rendering. This includes shadows. A crop or overlay may also count as image change. These measures cannot identify semantic details within a box and skip unmarked artwork.

The worst region determines the visibility penalty. Changes up to 25% and lettering up to 4% incur no penalty. Excess letter coverage has double weight. These are initial heuristics. Selection checks critical issues and typography first, then visibility and spacing consistency. Existing text shrink protection still applies.

### Optional rendered review

Add `--visual-review` to a `--direct --balanced --deepseek` run with a provider that accepts two images. For example, from the project root in PowerShell with a fresh output directory, run

```powershell
.venv/Scripts/python run_poster.py --freehand-v3 brief.json output --direct --balanced --deepseek --visual-review --readable --art background.png --logo logo.png
```

This shares the visible poster, including text, photos, QR codes and marks, with the configured provider. Omit the flag for background-only refinement. The flag cannot be combined with private local copy supplied via `--copy`.

The revision request receives the artwork first and the rendered draft second, both at up to 675 pixels on the long edge. It includes measured typography, image visibility, asset and adaptive logo reports. Suggested text positions sample the backdrop. The final audit checks the rendered result. The first export is reused for comparison. If it fails, revision uses the background alone. If the reviewer fails, a valid first export is retained. Inspect revision_usage.json for input_images or revision_error.json for a failed call. Use selection.json and index.html to inspect the outcome. A passing audit does not guarantee good visual hierarchy.

### Logo visibility

Direct creative modes with the standard KCT horizontal logo target at least 40% of canvas width. Transparent versions prefer 7:1 fifth-percentile source contrast and accept 4.5:1. If neither tone passes, the original opaque logo provides a fallback where the taller artwork fits. The planner can reserve more space. Use --keep-logo to disable automatic substitution.

Balanced mode also audits supplied primary logos in the rendered poster at 360 pixels wide. The phone section of logo.json reports size and estimated high-contrast stroke coverage. A failure counts as an asset issue during draft selection and blocks a successful Balanced exit if unresolved. The check is a heuristic for legibility, particularly for multicolour marks. It does not verify individual letters or secondary sponsor photos.

### Reserving room for event copy

Balanced and Creative First art direction now plan subject framing and quieter areas from the brief before generating artwork. Balanced composition can also reframe an unexpectedly tight crop. The layout model sees the actual background and chooses the arrangement.

Balanced checks fitted supporting text in canvas coordinates. It flags three or more distinct fields confined to an outer 32% column spanning at least 14% of canvas height without central supporting text alongside, and repeated side margins below 3.5%. Headline fields are exempt. The warnings go to revision, count toward the typography score and appear in spatial.json under reading_space. With --readable unresolved warnings fail the run after saving the draft. These are heuristics for common crowding patterns.

### Integrated edges

Balanced and Creative First planners can choose direct placement on quiet artwork, an existing fade, custom graphics or an optional SVG edge. Each edge spans the width, with depth measured inward from the named side in canvas pixels. Two depths form a slope. Four specify the two endpoints and two cubic controls in left-to-right order. The controls sit at one third and two thirds of the width.

```json
{"edges":[{"side":"bottom","depths":[260,310,165,215],"color":"#242422","opacity":90,"z":8}]}
```

Opacity defaults to 100 and z defaults to 8. The renderer fits each SVG to its painted height. Keep copy inside the shallowest part when it needs continuous support. Balanced passes an advisory edge_review to refinement when two substantial flat fields frame the poster. It does not deduct points or force a replacement.

### Typography with compact artwork

When a small illustration leaves a large quiet area, the planner can use scale, contrasting faces and the visual rhythm of the artwork to connect the headline and supporting phrase. This is independent of event category. A line style can set `uppercase` to true. The renderer measures the transformed words before fitting and keeps the original brief unchanged.

For mismatched aspect ratios, Balanced sends a centered canvas preview to the layout planner. Padding estimates the base from the top left pixel. The renderer uses the actual selected base. A reframed background remains a separate placement choice.

### Independent cloud review (experimental)

Use `--direct --balanced --deepseek --visual-review --critic` for an independent OpenRouter review. The default critic is `google/gemma-4-31b-it:free`. See `--help` for the explicit free model choices. No automatic paid fallback. This option sends printable fields, audience if supplied, canvas dimensions and reduced poster images to OpenRouter providers. Visible logos, contact details and portraits are included. The revision planner at TokenHarbor receives the critique. Local replacement copy is incompatible with this option.

To review an existing draft, add `--art path/to/background.png --start-plan path/to/plan.json` with the matching original brief and assets. Use a new output folder. The first plan is rendered locally. The critic receives no planner reasoning, local scores or earlier feedback. The critic can accept, suggest minor fixes or request a new composition. Local issues can override acceptance. Only runs using --generate-at can regenerate artwork, at most once. Supplied artwork stays fixed. A failed review uses ordinary Balanced refinement. A failed revision retains a renderable first draft.

The final judge gets two new requests with the drafts in opposite orders. A visual preference can change local selection only with agreement and no regression in critical issues, typography, protected text size or estimated image visibility. If neither candidate wins both votes, deterministic selection stands. Read critique.json, route.json, comparison_0.json, comparison_1.json and selection.json when present. Provider errors are logged without the response body. This is a maximum of three additional visual requests plus an optional new art direction call and image generation. The free endpoints may be unavailable. Use index.html to inspect competing results.

The critic evaluates reading order, typographic hierarchy, composition, colour,
branding and the relationship between imagery and copy. Set the optional top-level
brief field `viewing_context` to describe the intended medium. It is sent to the
critic. No device is assumed. Review and comparison previews have a maximum long
edge of 1350 pixels. Planner previews retain the 675-pixel limit.

Each issue carries `observation`, `impact` and `desired_outcome` in place of the
old mandatory `correction`. A `suggestion` is optional. Acceptance permits low
severity notes without initiating a revision unless local checks require one.
The critic must supply an assessment of typography, composition and identity even on acceptance. Examples illustrate evidence, reader impact and justified restraint. Only issues request changes. A missing assessment triggers the ordinary invalid-response fallback.
The assessment also includes an alternative and its tradeoff. This is a comparison for the designer, not a required edit.

### Improvement review and selection

With `--critic`, the reviewer ranks up to three opportunities by their effect on
readers. The harness saves its full explanation in `critique.json`. It sends the
revision planner the applied route, protected strengths, prioritised findings and
area-specific guidance in `revision_brief.json`. The planner chooses the actual
edits. The alternative treatment stays in the review for human inspection.
Long explanations no longer invalidate an otherwise complete review.

The judge sees only the brief and the two rendered posters. Each order gets a
separate request. Fewer critical errors take precedence. Otherwise protected text
shrinkage or worse critical, typography or visibility scores block a revision.
If both comparisons complete, the revision needs both votes. A split or tie
retains the original. Incomplete comparisons fall back to local ranking after
these safeguards. Inspect `selection.json` for the reason and local winner.

### Balanced composition and copy fit

Run with --direct --balanced. Choose --art FILE to supply existing artwork,
--generate-at URL to let the art director choose whether to generate, or
--no-art to exclude generated imagery. The last option supports --plan and
--deepseek. Local photos, vector shapes, paths and type remain available.
Use --visual-review with --deepseek to send the rendered draft for refinement.
The independent critic remains opt-in with --critic.

The planner receives copy_budget.json before art direction. It estimates a
single column at 90% width, 1.25 line height and 36px body type per 1080px
of canvas width. The height fraction excludes extra space for display type,
branding and paragraph spacing. Below 25% is light, 45% or more is dense.
These estimates guide the planner without fixing positions. Image, typography
and information are alternative leads. For a generated crop, use photos with
source 0 and report subject bounds in final canvas coordinates. For a full
canvas subject cutout, use foreground_z with subject bounds.

Balanced planning uses the existing revision pass to request reflow for lines
below the reading size or fitted below 80% of their requested size. Check
type_fit.json for affected lines and estimated widths. Unresolved automatic
runs retain the draft and exit with an error. Saved plans warn unless
--readable is enabled. Selection compares the unwashed crop with the rendered
background for each frame. When the frame is unchanged, the original subject
regions stay protected.

### Background design in Balanced mode

The director describes one cue connecting the subject, typography and reading
areas. The layout planner can use existing color fields, curved edges, custom
paths, clipped photos and fades, plus an optional surfaces array. Preserve clear
space wherever small type needs it. The reviewer evaluates whether the picture
and information belong together and whether decoration distracts from the brief.

Example plan fragment

```json
{
  "surfaces": [
    {"kind":"gradient","box":[0,0,1080,480],"color":"#FFFDF7","end":"#F1E3CA","axis":"diagonal","z":3},
    {"kind":"waves","box":[760,0,320,450],"color":"#875318","count":12,"weight":2,"opacity":10,"z":4}
  ]
}
```

Each box uses canvas pixels in x, y, width, height order. Up to eight surfaces
can be placed with z from 0 to 19 (default 3) and opacity from 1 to 100 percent
(default 100). A full canvas image sits beneath surfaces. The default photo
layer is 5 and edges are 8. Match z to the actual stack. Gradients are native
VectorCraft fills with x, y or diagonal direction. Linework uses local SVG
assets with 2-48 strokes per family and weight above 0 through 16. Available
patterns are waves, grid, stripes and rays. Keep the generated SVG files with
the editable project. Older plans without surfaces need no migration.

### Tonal variation and background review

Balanced art direction can pass a background_plan to composition. Describe
how the tone changes across the canvas, the visual cue that connects regions
and which areas should remain quiet. Solid space is still a valid choice.

Additional surface kinds use the same box, opacity and z order as above.

- radial blends color to transparency or an optional end color. The center
  is a pair of fractions within the box, default [0.5,0.5]. Radius is greater
  than 0 and at most 3, in fractions of the box dimensions.
- rings draws concentric circles with radius relative to the longer dimension.
- grain adds deterministic fine texture. Use a low opacity.
- watermark draws an open polyline from 2 to 128 points in a 0..100 coordinate
  space. Repeat the first point to close it.

The optional fade value left, right, top, bottom or edges makes a treatment
transparent toward that boundary. Linear gradients use native fills and do
not accept fade. Masked and procedural treatments are local transparent PNG
layers capped at 2400 pixels on the longer side. Keep them with the project.

background_review.json records contiguous low-variation bands as vertical
percentages. The check examines the rendered surface without type or logo.
Two or more adjacent sixths with a 5th-to-95th percentile spread of at most
eight levels per RGB channel trigger an advisory. It does not score aesthetics,
force decoration or override contrast, reading space or subject protection.

### Section-aware backgrounds

In the handmade KSI recruitment poster, color separates the role from the
qualifications and the inquiry strip. International Summer Schools assigns
different tones to different columns. Future Forum moves its stronger shift
to the margin, and the MUN poster curves a section boundary around its emblem.
Use the transition to explain a grouping. Avoid placing a change through
unrelated paragraphs. See [common region](https://www.nngroup.com/articles/common-region/)
and [text contrast](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum).

Dense Balanced briefs default to background_preference set to varied. A
reading_field can span one uninterrupted group across the canvas. Example

```json
{"reading_field":{"first":"qualification","last":"leadership","headings":["qualification","profile","benefits"],"color":"#FFF4E6","end":"#F1DECA","ink":"#101D2E","accent":"#883B17"}}
```

The renderer fits text first and puts boundaries halfway into available
gaps. Use this below the logo and outside the subject. It samples 33 tones
across the gradient with a 4.5 contrast threshold. Inline accents that fail
inherit the section ink. Rendered checks still apply. Reuse requested_plan.json
to recalculate boundaries after changing copy. The resolved plan.json freezes
the gradient geometry for replay.

## Experimental background designer

Run after balanced selection in a fresh output directory. The live command
sends two rendered previews and measured line copy to the configured TokenHarbor
planner. For offline replay append --response path/to/proposal.json.

    python -m poster_agent.freehand_v3.background_designer RUN NEW_DIRECTORY

The art director owns the concept and source image. The composition planner
owns type, copy, branding, subject placement and base colours. This optional
agent sees only render previews, text measurements and subject geometry.
It can supply up to eight transparent decorative layers or abstain. Existing
plans are frozen. The renderer protects foreground differences and declared
subjects, limits opacity and compares the typography audit. Undeclared
photographic content may still be covered. The PNG overlay and proposal are
separate from the original VectorCraft file. Treat errors as failed trials.
The reviewer compares the result with the original for cohesion, clutter and
legibility. Promotion is manual. The normal generation path is unchanged.

[PosterLayout, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Hsu_PosterLayout_A_New_Benchmark_and_Approach_for_Content-Aware_Visual-Textual_Presentation_CVPR_2023_paper.pdf)
motivates evaluating relationships between imagery, text, logos and underlays.
A separate agent is an experimental design choice. Compare matched pairs
across briefs before adopting it.

### Typography specialist

Run after the background pass on a balanced single-art poster. Supply the
original brief and exact rendered logo variant. Use a fresh output directory.

    python -m poster_agent.freehand_v3.typography_designer RUN BACKGROUND BRIEF LOGO OUTPUT

With --response FILE this replays a saved typography proposal offline.
Otherwise it sends the decorated preview and line measurements including
printable copy to the configured TokenHarbor planner. The specialist owns
size, font, tracking, ink and small vertical adjustments. Copy, horizontal
slots and line breaks remain fixed. The production renderer rebuilds the
type and checks backdrop identity and new typography warnings before the
same decorative proposal is masked against the new ink. Compare OUTPUT/poster.png
with both originals. Inspect spacing visually before adopting the candidate.
The typeset subfolder contains the editable composition without decoration.

## Two-stage background design

Add `--background-design` to a fresh `--direct --balanced --deepseek --visual-review --critic`
run. Choose `--generate-at URL`, `--art PATH` or `--no-art`. Saved start plans
are incompatible. This feature is off by default. Live use sends the brief,
available source previews and reviewed draft to the configured providers.

1. The art director chooses the concept for generation. One extra planner
   request creates the visual identity, reading space and optional graphic
   layers. For generation it also refines the unlettered prompt before ComfyUI.
   Supplied art and graphics-only mode do not require ComfyUI.
2. The composition planner sees the painted canvas. It owns typography,
   positioning, logo and copy. Inspect the inputs in `background_design/`.
3. The reviewer can flag background continuity separately from imagery.
   Only medium or high background findings on minor or major repairs trigger
   one additional request after a renderable revision. Acceptance, regeneration,
   missing critiques and unrelated findings skip that request.
4. The late pass sees the revision and can abstain. The renderer masks existing
   ink and protected regions, renders the layer in VectorCraft and checks the
   scores before comparing against the first draft. A failed late request keeps
   the normal revision. See `background_status.json` for the repair outcome
   and `selection.json` for the winning draft. A saved plan alone does not
   include the separate late overlay. Keep the output folder for replay.

### Designing the mark and photograph together

Before composition, the background designer can use opaque colour fields to
shape the photo boundary. A polygon can use `curve: [20, 0, 80, 50]` instead
of points. These are cubic Bezier y percentages from left to right with
equally spaced x controls. Set `fill_side` to `top` or `bottom`. The early
canvas supports 1-100% opacity. Late repairs retain the lower opacity limits.

Adaptive KCT placement checks the closest legal top margin before searching
other offsets. A clear transparent variant scoring at least 7 is preferred.
If none qualifies, a clear variant scoring at least 4.5 can precede the
opaque fallback. Explicitly retained artwork is unaffected.
## Concept and artwork review

With `--background-design --generate-at URL`, the director states the audience
and outcome before pitching three different interpretations. The configured
critic sees the brief and proposals without the director's ranking. It may
reject all three once. The designer receives every option and can change the
selection. The critic sees the actual designed canvas before composition.
Live review shares these inputs with the configured critic provider.

Inspect `background_design/attempt_0/` for the pitch, independent choice,
designer response, source artwork and inspection. A failed inspection permits
one fresh attempt. A high-severity concept failure at poster review triggers
the same process under `replacement_design/` using the original brief and
repair outcomes. Fixed artwork permits recomposition only. Each design attempt
adds a concept judgment and canvas inspection. Rejection can increase latency
and provider usage.

The local check scans overlapping windows spanning two thirds of the width
and one third of the height on a 48 by 60 preview. A low 90th percentile
brightness and narrow central RGB range flag a broad flat dark area. This
heuristic may reject intentional dark negative space. The final selection
checks the text-free surface including planner overlays. In background design
mode, if no acceptable draft remains, inspect the saved drafts and diagnostics.
