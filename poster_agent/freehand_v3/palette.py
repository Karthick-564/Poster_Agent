"""Local artwork samples and optional tonal pairs for the layout planner."""
import colorsys

from PIL import Image, ImageOps

from .typography import luminance


def hex_color(rgb):
    return "#%02X%02X%02X" % tuple(rgb)


def hue(rgb):
    if max(rgb) - min(rgb) < 24:
        return None
    return round(colorsys.rgb_to_hsv(*rgb)[0] * 360) % 360


def palette(path):
    with Image.open(path) as src:
        src.thumbnail((240, 240))
        image = ImageOps.exif_transpose(src).convert("RGB")
    reduced = image.quantize(colors=12, dither=Image.Dither.NONE).convert("RGB")
    total = reduced.width * reduced.height
    samples = []
    for count, rgb in sorted(reduced.getcolors(), reverse=True):
        if any(sum((a-b)**2 for a,b in zip(rgb, old)) < 32**2 for _, old in samples):
            continue
        samples.append((count, rgb))
        if len(samples) == 6:
            break
    anchor = next((rgb for n, rgb in samples if hue(rgb) is not None and n/total >= .05),
                  samples[0][1])
    base = hue(anchor)
    def describe(count, rgb):
        angle = hue(rgb)
        if angle is None or base is None:
            relation = "neutral" if angle is None else "color"
        else:
            delta = abs((angle-base+180)%360-180)
            relation = "related" if delta <= 45 else "opposite" if delta >= 150 else "contrast"
        return dict(color=hex_color(rgb), relation=relation, sample_pct=round(100*count/total, 1))

    dark = tuple(round(c*.28) for c in anchor)
    light = tuple(round(c*.14+255*.86) for c in anchor)
    return dict(anchor=hex_color(anchor), samples=[describe(*s) for s in samples],
                suggested_pair=dict(ink=hex_color(dark), paper=hex_color(light),
                                    flat_contrast=round(float((luminance(light)+.05)/(luminance(dark)+.05)), 2)))


GUIDE = """
art_palette describes the source photograph before cropping or overlays. The optional
ink and paper pair comes from its dominant color. Coordinate large surfaces, type
and contact information with the artwork or campaign identity. A contrasting accent
can tie related details together. Check contrast on the actual surface. Respect
explicit colors. The logo alone need not dictate the palette."""

