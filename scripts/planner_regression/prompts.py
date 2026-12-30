"""Experimental system prompts only. All arms retain the same production tools."""
from pathlib import Path
from poster_agent.freehand_v3 import creative, direct

ART = """Art-direct this brief. Invent three distinct poster ideas. Choose the strongest
for the audience. Make the subject recognizable and describe how the headline
and artwork work together. Write each image prompt for unlettered ComfyUI art.
Return JSON with concepts (three objects with medium, idea, title_interaction,
direction, prompt), selected (zero-based index) and reason."""

TOOLS = """
Optional surfaces: {kind,box:[x,y,w,h],color,opacity:1..100,z:0..19}. Kinds:
gradient (end hex, axis x/y/diagonal), radial (center fractions, radius),
grain, grid, stripes, waves, rays, rings, watermark (points in 0..100).
Patterns take count, weight and fade left/right/top/bottom/edges.
Optional reading_field {first,last,headings,color,end,ink,accent} spans
contiguous field keys, headings is a list of keys. Subjects are [l,t,r,b].
The original horizontal logo adapts to navy or white. Keep it visible.
"""

def select(arm, stage, production):
    if arm == "A":
        return production
    if arm == "B":
        return Path(__file__).with_name(f"archived{stage}.txt").read_text(encoding="utf8")
    if arm != "C":
        raise ValueError(arm)
    if stage == 0:
        return ART
    layout = creative.free_layout("", ["original"], 0, direct.FONTS) + TOOLS
    if stage == 2:
        layout += creative.FREE_REVIEW + " Image 1 is the art. Image 2 is the draft if provided."
    return layout
