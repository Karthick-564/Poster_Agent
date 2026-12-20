"""Closed design language. Plans never supply commands, paths, or replacement copy."""
from functools import lru_cache
from typing import Annotated, Literal

from PIL import ImageFont
from pydantic import BaseModel, ConfigDict, Field

from poster_agent.ingest.brief import Brief
from poster_agent.layout.fonts import FontBook
from .planner import SIZES

FONTS = {
    "sans": ("Segoe UI", "Bold"), "ui": ("Segoe UI", "Regular"),
    "light": ("Segoe UI", "Light"), "heavy": ("Impact", "Regular"),
    "mono": ("Consolas", "Bold"), "serif": ("Georgia", "Regular"),
    "book": ("Georgia", "Bold"), "ital": ("Georgia", "Italic"),
    "slant": ("Arial", "Bold Italic"), "bold": ("Arial", "Bold"),
}
Color = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]
Pixel = Annotated[int, Field(strict=True, ge=0, le=1920)]
Ratio = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Size = Annotated[int, Field(strict=True, ge=25, le=360)]
Line = tuple[str, Pixel, Pixel, Pixel, Size, str, Color, Literal["l", "c", "r"], Pixel]
Fade = tuple[Literal["top", "bottom", "left", "right"], Ratio, Ratio, Color]


class Design(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concept: str = Field(max_length=250)
    logo: Literal["left", "center", "right"]
    base: Color
    opacity: int = Field(strict=True, ge=0, le=100)
    fades: list[Fade] = Field(max_length=8)
    rules: list[tuple[Pixel, Pixel, Pixel, Pixel, Color]] = Field(max_length=20)
    lines: list[Line] = Field(min_length=1, max_length=100)
    # Optional local transparent asset, scaled by width and anchored to bottom.
    subject: tuple[Pixel, Pixel] | None = None
    # Preserve a landscape photograph's full width, with soft vertical edges.
    panorama: tuple[Pixel, Pixel] | None = None


@lru_cache(maxsize=1)
def fonts():
    return FontBook()


@lru_cache(maxsize=512)
def font(key, size):
    if key not in FONTS:
        raise ValueError(f"Unknown font {key}")
    return ImageFont.truetype(str(fonts().path(*FONTS[key])), size)


def measure(text, key, width, size):
    for pt in range(size, 24, -1):
        left, top, right, bottom = font(key, pt).getbbox(text, anchor="ls")
        if right - left <= width:
            return pt, left, top, right - left, bottom - top
    raise ValueError(f"Cannot fit {text!r} at 25px within {width}px. Split the line or give it more width.")


def layout(brief: Brief, design: Design):
    height = SIZES[brief.format]
    remaining = {k: v.split() for k, v in brief.text_fields()}
    boxes = []
    lines = []

    def reserve(name, x, y, w, h):
        for prior, l, t, r, b in boxes:
            if x < r and x + w > l and y < b and y + h > t:
                raise ValueError(f"{name} at {(x,y,w,h)} overlaps {prior} at {(l,t,r-l,b-t)}")
        boxes.append((name, x, y, x+w, y+h))

    for x, y, w, h, _ in design.rules:
        if not 0 < min(w, h) <= 8 or x+w > 1080 or y+h > height or y < 160:
            raise ValueError("Rule outside bounds, too thick or in logo area")
        reserve("rule", x, y, w, h)
    for role, x, y, span, size, key, color, align, count in design.lines:
        words = remaining.get(role)
        if not words or count > len(words):
            raise ValueError(f"Invalid field or word count for {role}")
        n = count or len(words)
        text = " ".join(words[:n])
        del words[:n]
        pt, left, top, w, h = measure(text, key, span, size)
        x += round((span-w) * {"l": 0, "c": .5, "r": 1}[align])
        if x < 40 or x+w > 1040 or y < 160 or y+h > height-30:
            raise ValueError(f"{role} outside safe area at {(x,y,w,h)}")
        reserve(role, x, y, w, h)
        family, style = FONTS[key]
        lines.append(dict(role=role, ink=[x,y,w,h], requested=size, params=dict(
            text=text, x=x-left, y=y-top, size=pt, font=family, style=style, color=color)))
    missing = [k for k, words in remaining.items() if words]
    if missing:
        raise ValueError(f"Unplaced words in {missing}")
    return lines
