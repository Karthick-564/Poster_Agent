"""Optional styling for the direct planner's drawing primitives."""
import math

from pydantic import BaseModel, ConfigDict, Field


class Style(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    z: int = 30
    angle: float = 0
    pivot: tuple[float, float] | None = None
    shadow: tuple[float, float, float, float, str] | None = None

    def apply(self, add, ref):
        if self.angle:
            origin = {"origin": list(self.pivot)} if self.pivot else {}
            add("object.rotate", ids=[ref], angle=self.angle, **origin)
        if self.shadow:
            x, y, blur, opacity, color = self.shadow
            if blur < 0 or not 0 <= opacity <= 100:
                raise ValueError("Shadow requires nonnegative blur and opacity 0–100")
            add("effect.apply", ids=[ref], effect="stylize.dropShadow",
                params=dict(x=x, y=y, blur=blur, opacity=opacity, color=color))


class ShapeStyle(Style):
    z: int = 10
    radius: float = Field(default=0, ge=0)


class TextStyle(Style):
    uppercase: bool = False
    outline: tuple[int, str] | None = None
    runs: list[tuple[int, str, str]] | None = None
    tracking: int = Field(default=0, ge=-100, le=500)

    def bounds(self, left, top, right, bottom):
        if not self.angle:
            return [left, top, right, bottom]
        cx, cy = self.pivot or ((left+right)/2, (top+bottom)/2)
        theta = math.radians(self.angle)
        c, s = math.cos(theta), math.sin(theta)
        corners = [(cx+c*(x-cx)+s*(y-cy), cy-s*(x-cx)+c*(y-cy))
                   for x in (left, right) for y in (top, bottom)]
        xs, ys = zip(*corners)
        return [math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys))]


class PhotoStyle(ShapeStyle):
    z: int = 5
    box: tuple[float, float, float, float]
    source: int = Field(default=0, ge=0)
    focus: tuple[float, float] = (0.5, 0.5)
    ellipse: bool = False


OPTIONS = """
Optional styling. Use only when it helps the specific design.
Append one JSON object after the last value of a line or rectangle to style that
item. Both accept z (integer, higher draws later), angle (counterclockwise degrees),
pivot ([canvasX,canvasY], default item center), shadow ([dx,dy,blur,opacityPercent,"#RRGGBB"]).
Lines also accept tracking (thousandths of an em, -100 to 500). Rectangles also
accept radius in pixels. Example rectangle: [60,200,320,72,"#163865",{"radius":36,"angle":3,"pivot":[220,236],"z":40}].
Give its label the same angle and pivot with z 41. Keep the letters clear of
other text. Position before rotation and allow room for rotated corners.
Default order after base artwork and fades: photos 5, rectangles 10, logo and
supplied assets 20, text 30. Override asset order with asset_z, e.g. {"logo":50}.
Keep lines in copy consumption order regardless of z.
Optional photos list: each object has box [x,y,width,height] and source 0 for the
generated background or a supplied local photo number. It fills the box with
a clipped crop. Optional focus [0..1,0..1] defaults to center, radius rounds the
crop or ellipse true makes an oval. Photos accept z, angle, pivot and shadow.
For a photo confined to one region set full background opacity to 0 and place
source 0 once in photos. Never invent paths, assets or extra text."""
