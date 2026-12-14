# Poster_Agent

An agent that turns an event brief, a brand profile, and optional supplied assets into a print- and story-ready poster: `.png`, `.pdf`, `.svg`, and an editable `.vectorcraft` file.

```
brief + assets -> creative direction + art (ComfyUI: Qwen-Image / FLUX / Ideogram)
               -> VectorCraft MCP client (multimodal designer or deterministic solver)
               -> automated checks (OCR, WCAG contrast, logo rules, geometry, dead space)
```

## Branches
- **`freedom`** *(default / main working branch)*: multimodal `--freehand` designer driving VectorCraft MCP directly with creative direction, pre-made backdrop support (`bg__*` / `cutout__*`), and automated render checks.
- **`main`**: classic deterministic layout-solver pipeline (`poster_agent/layout/solver.py`).
- **`freehand-v2`**: concept-first multi-stage pipeline (`CREATIVE_DIRECTOR` → `LAYOUT_PLAN` → `DESIGNER`) with speaker group-photo selection/matting and typography macros.
- **`zone-solver`**: experimental deterministic zone-solver spike.

---

## Quick Start

### 1. Python Environment (Python 3.12)
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
*(Or on macOS/Linux: `python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`)*

### 2. Install Fonts (`brands/fonts/` is included)
The repo already includes the open-source **Barlow**, **Barlow Condensed**, and **Montserrat** `.ttf` files in `brands/fonts/` (SIL OFL).
- On a new machine, **install the fonts from `brands/fonts/` into your OS** (select all `.ttf` files in `brands/fonts/` → Right-click → *Install* on Windows, or copy to `~/.local/share/fonts/` on Linux / Font Book on macOS) so VectorCraft renders the exact weights without fallback substitution.

### 3. Configure `.env`
Copy `.env.example` to `.env` and fill in your paths and API keys:
```powershell
copy .env.example .env
```
Key variables:
- `VECTORCRAFT_CLI`: path to your `vectorcraft-cli` binary (VectorCraft is **not** bundled in git; install it separately).
- `TOKENHARBOR_API_KEY` / `GEMINI_API_KEY` / `GROQ_API_KEY`: LLM key for `--freehand` / planning (`TOKENHARBOR_MODEL=deepseek-v4.1-flash:free` by default).
- `COMFYUI_URL`: optional ComfyUI server URL for generating backgrounds/cutouts (`--no-gen` skips generation).
- `BACKGROUND_BACKEND`: `qwen` (recommended), `flux`, or `ideogram`.

### 4. Brand Profile
Institution logos and private brand profiles are git-ignored. Copy `brands/_example/` to `brands/<your_brand>/`, add your `brand.yaml` and logos in `brands/<your_brand>/logos/`, and set `brand: <your_brand>` in your briefs.

---

## Running

### Freehand Designer (`freedom` mode)
```powershell
# From a brief folder (briefs/<name>/brief.yaml + optional assets/)
.venv\Scripts\python.exe run_poster.py briefs/<name> --freehand

# From a one-line prompt
.venv\Scripts\python.exe run_poster.py --prompt "Guest lecture on Robotics by Dr. Rao on 12 Oct at Main Auditorium" --brand _example --fmt story --freehand

# Without ComfyUI image generation
.venv\Scripts\python.exe run_poster.py briefs/<name> --freehand --no-gen

# Watch live in the VectorCraft desktop window, edit by hand, then re-check:
.venv\Scripts\python.exe run_poster.py briefs/<name> --freehand --watch
.venv\Scripts\python.exe run_poster.py --finalize runs/<name>
```

### Classic Solver Mode
```powershell
.venv\Scripts\python.exe run_poster.py briefs/<name> [--no-gen] [--no-critic] [--rounds N] [--polish]
```

### Tests
```powershell
.venv\Scripts\python.exe -m pytest -q
```

---

## Briefs & Assets Layout
A brief lives in `briefs/<name>/brief.yaml` with an optional `assets/` folder:
- `speaker__<name>.jpg` / `headshot__<name>.png`: speaker portraits (cropped/matted, never altered by diffusion).
- `bg__<label>.png`: pre-made backdrop image (skips background generation).
- `cutout__<label>.png` / `hero__<label>.png`: pre-made transparent foreground cutout.

Outputs are written to `runs/<name>/` (`<name>.png`, `<name>.pdf`, `<name>.svg`, `<name>.vectorcraft`, `plan.json`, `report.json`) and passing posters are copied to `outputs/<name>.png`.

---

## Principles
1. **VectorCraft MCP client only**: `vectorcraft-cli mcp` is launched externally; this repo never modifies VectorCraft internals.
2. **Verbatim copy**: All printed text comes from `brief.yaml` or `brand.yaml`; the LLM never invents event facts.
3. **Real measurements**: Reports state only what OCR, contrast, geometry, and logo checks actually measured.

## Third-party
Icons in `brands/icons/` are from [Lucide](https://lucide.dev) (ISC/MIT). Fonts in `brands/fonts/` are Barlow, Barlow Condensed, and Montserrat (SIL OFL).
