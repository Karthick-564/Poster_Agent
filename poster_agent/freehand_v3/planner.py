"""Shared planner contract. No network call unless explicitly requested."""
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from poster_agent.ingest.brief import Brief
from poster_agent.llm.base import LLM, LLMError
from poster_agent.llm.tokenharbor import TokenHarborLLM
from .principles import ART_GUIDANCE, LAYOUT_GUIDANCE

SIZES = {"story": 1920, "fourfive": 1350, "square": 1080}
DIRECTOR = ART_GUIDANCE + "\n" + """Choose a visual subject that makes this university event recognizable at a glance.
Prefer a specific activity from the event and its setting. Avoid generic technology props,
arbitrary metaphors and empty color fields. Use an abstract treatment when explicitly requested. Return JSON
with one key prompt containing a 50-100 word English photographic art direction for FLUX.
Describe the visual subject, its scale, location and lighting. Leave calm areas for the
designer. Avoid cartoons. No text, logos, signage, captions
or references to typography, layouts or poster design. No event copy or personal data."""
PROMPT = LAYOUT_GUIDANCE + "\n" + """Design one editorial college poster for adult students. Inspect the supplied
art. Preserve its focal point and use quiet space deliberately. No panels or cartoons.
Keep photos recognizable at 85-100 percent opacity. Use localized fades under type.
For a landscape photo you may add panorama: [topY,featherPx] to show its full width
at natural aspect ratio. Fit below 160px and keep feather under half its scaled height.
Return ONLY JSON with these keys:
concept (short string), logo (left, center or right), base (#RRGGBB canvas color),
opacity (integer 0-100 for artwork), fades (list of [edge,extent,strength,#RRGGBB]
where edge is top/bottom/left/right and extent and strength are fractions 0 to 1),
rules (list of [x,y,width,height,#RRGGBB] thin horizontal or vertical accents up to 8px thick),
lines (list of [field,x,y,maxWidth,fontSize,font,#RRGGBB,align,wordCount]).
Use pixel integers. x,y is top left of an invisible horizontal span. align is l,c,r.
Each line takes the NEXT wordCount words of that field, 0 means all remaining. Cover every
word exactly once, preserve case and order. Never output literal text. Font keys:
sans=Segoe UI Bold, ui=Segoe UI, light=Segoe UI Light, heavy=Impact, mono=Consolas Bold,
serif=Georgia, book=Georgia Bold, ital=Georgia Italic, slant=Arial Bold Italic, bold=Arial Bold.
Font size 25-360, shrinks to fit width down to 25. Leave enough vertical room for descenders.
Keep 40px side margins and 30px bottom margin. Top 160px reserved for white institutional logo.
Choose the typography, hierarchy and composition freely. Avoid overlaps. All keys required.
When given previous output and review feedback, return the complete revised design."""


def request(brief: Brief) -> dict:
    if brief.format not in SIZES:
        raise ValueError("Specify story, fourfive or square in the brief")
    return dict(width=1080, height=SIZES[brief.format], fields=dict(brief.text_fields()),
                direction=brief.style_notes, meaning=brief.meaning_hint)


def plan(llm: LLM, brief: Brief, images: list[Path], feedback: dict | None = None):
    data = request(brief)
    if feedback:
        data["review"] = feedback
    return visual_request(llm, PROMPT, data, images)


def visual_request(llm, instruction, data, images, *, max_edge=675):
    # The adapter assumes small files are PNG. Re-encode to match its MIME type,
    # limit request sizes and keep source metadata off the wire.
    with TemporaryDirectory() as folder:
        previews = []
        for i, path in enumerate(images):
            preview = Path(folder) / f"{i}.png"
            with Image.open(path) as source:
                source.thumbnail((max_edge, max_edge))
                image = source.convert("RGB")
                image.info.clear()
                image.save(preview)
            previews.append(preview)
        return llm.generate_json(instruction, json.dumps(data, ensure_ascii=False),
                                 images=previews, temperature=0.6)


def deepseek(brief, images, feedback=None, *, director=False):
    def submit(llm):
        if director:
            return llm.generate_json(DIRECTOR, json.dumps(request(brief)), temperature=0.85)
        return plan(llm, brief, images, feedback)

    return with_deepseek(submit)


def with_deepseek(submit):
    for slot, key in enumerate(("TOKENHARBOR_API_KEY", "TOKENHARBOR_API_KEY2"), 1):
        llm = TokenHarborLLM(model="deepseek-v4.1-flash:free", api_key_env=key,
                             timeout=300, retries=1, reasoning_effort="low")
        for attempt in range(2):
            try:
                result = submit(llm)
                return result, dict(slot=slot, model=llm.model, network_retries=attempt, **llm.last_usage)
            except LLMError as exc:
                if attempt == 0 and "failed: network error:" in str(exc):
                    continue
                limited = re.search(r"failed: HTTP (429:|(?:402|403):.*?(?:quota|rate limit|free allowance))",
                                    str(exc), re.I | re.S)
                if slot == 2 or not limited:
                    raise
                break
