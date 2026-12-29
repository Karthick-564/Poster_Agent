"""Local SVG assets for the direct renderer."""
import math
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from poster_agent.layout.icons import choose_icon

ICONS = Path(__file__).resolve().parents[2] / "brands/icons"


class Surface(BaseModel):
    """A local gradient or a group of parallel strokes in one canvas region."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    box: tuple[float, float, float, float]
    kind: Literal["gradient", "waves", "rays", "grid", "stripes"]
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    end: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    axis: Literal["x", "y", "diagonal"] = "y"
    opacity: int = Field(default=100, ge=1, le=100)
    count: int = Field(default=10, ge=2, le=48)
    weight: float = Field(default=2, gt=0, le=16)
    z: int = Field(default=3, ge=0, le=19)

    def strokes(self):
        _, _, w, h = self.box
        for i in range(self.count):
            t = i / (self.count-1)
            x, y = w*t, h*t
            if self.kind == "waves":
                y = .15*h + .7*y
                yield f"M0 {y} C{w*.4} {y-.45*h} {w*.6} {y+.45*h} {w} {y}"
            elif self.kind == "rays":
                yield f"M0 {h} L{x} 0 M0 {h} L{w} {y}"
            else:
                if self.kind == "grid" or self.axis == "x":
                    yield f"M{x} 0 V{h}"
                if self.kind == "grid" or self.axis == "y":
                    yield f"M0 {y} H{w}"
                if self.kind == "stripes" and self.axis == "diagonal":
                    yield f"M0 {y} L{x} 0 M{x} {h} L{w} {y}"


def prepare_surfaces(plan, canvas, out):
    items = plan.get("surfaces", [])
    if not isinstance(items, list) or len(items) > 8:
        raise ValueError("Expected up to eight surfaces")
    layers = []
    for i, item in enumerate(items):
        s = Surface.model_validate(item)
        x, y, w, h = s.box
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > canvas[0] or y+h > canvas[1]:
            raise ValueError("Surface must fit the canvas")
        if s.kind == "gradient":
            if not s.end:
                raise ValueError("Gradient requires an end color")
            layers.append((s, None))
            continue
        target = out / f"surface_{i}.svg"
        target.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}"><path d="{" ".join(s.strokes())}" '
            f'stroke="{s.color}" stroke-width="{s.weight}" fill="none"/></svg>',
            encoding="utf8")
        layers.append((s, target))
    return layers


class Edge(BaseModel):
    """Depths measured inward from the named edge, left to right."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    side: Literal["top", "bottom"]
    depths: tuple[float, float] | tuple[float, float, float, float]
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    opacity: int = Field(default=100, ge=1, le=100)
    z: int = 8


def edge_height(depths):
    """Fit the SVG to the painted bounds so placement cannot center it off the edge."""
    if len(depths) == 2:
        return max(depths)
    p, q, r, s = depths
    a, b, c = s-3*r+3*q-p, 3*(r-2*q+p), 3*(q-p)
    roots = []
    if abs(a) < 1e-9:
        if b:
            roots.append(-c/(2*b))
    elif b*b >= 3*a*c:
        delta = math.sqrt(b*b-3*a*c)
        roots = [(-b-delta)/(3*a), (-b+delta)/(3*a)]
    return max([p, s] + [((a*t+b)*t+c)*t+p for t in roots if 0 < t < 1])


def prepare_edges(plan, canvas, out):
    w, h = canvas
    layers = []
    for i, item in enumerate(plan.get("edges", [])):
        edge = Edge.model_validate(item)
        if min(edge.depths) < 0 or not 0 < max(edge.depths) <= h:
            raise ValueError("Edge depths must fit the canvas")
        depth = edge_height(edge.depths)
        top = edge.side == "top"
        outside = 0 if top else depth
        ys = [d if top else depth-d for d in edge.depths]
        segment = (f"L{w} {ys[-1]}" if len(ys) == 2 else
                   f"C{w/3} {ys[1]} {2*w/3} {ys[2]} {w} {ys[-1]}")
        path = f"M0 {outside} L0 {ys[0]} {segment} L{w} {outside} Z"
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{depth}" '
               f'viewBox="0 0 {w} {depth}"><path d="{path}" fill="{edge.color}"/></svg>')
        target = out / f"edge_{i}.svg"
        target.write_text(svg, encoding="utf8")
        layers.append((edge.z, target, [0, 0 if top else h-depth, w, depth], edge.opacity))
    return layers


class Graphic(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    box: tuple[float, float, float, float]
    field: str | None = None
    icon: str | None = None
    path: str | None = Field(default=None, max_length=4000)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    fill: bool = False
    weight: float = Field(default=3, gt=0, le=30)
    z: int = 15


def prepare(plan, fields, out):
    files = {p.stem: p for p in ICONS.glob("*.svg")}
    layers = []
    for i, item in enumerate(plan.get("graphics", [])):
        g = Graphic.model_validate(item)
        if min(g.box[2:]) <= 0 or bool(g.field) == bool(g.path):
            raise ValueError("Expected a positive graphic box and either field or path")
        if g.field:
            if not files:
                raise ValueError("Missing brands/icons SVG library")
            name = choose_icon(fields[g.field], g.icon, set(files))
            svg = files[name].read_text(encoding="utf8").replace("#000000", g.color)
        else:
            if not re.fullmatch(r"[Mm][MmLlHhVvCcSsQqTtAaZz0-9., +\-]+", g.path):
                raise ValueError("Expected SVG path coordinates")
            paint = f'fill="{g.color}"' if g.fill else (
                f'fill="none" stroke="{g.color}" stroke-width="{g.weight}"')
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" '
                   f'viewBox="0 0 100 100"><path d="{g.path}" {paint}/></svg>')
        target = out / f"graphic_{i}.svg"
        target.write_text(svg, encoding="utf8")
        layers.append((g.z, target, list(g.box)))
    return layers


OPTIONS = """
Optional graphics list. Each object has box [x,y,width,height], color "#RRGGBB", optional z (15).
Use field set to a brief key for an automatic contextual SVG icon, optionally icon name as hint.
Alternatively use path with SVG path commands in a 0..100 viewBox for custom curves or motifs,
weight (stroke width, default 3) or fill true. Keep graphics clear of lettering."""

