# Freehand v3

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
