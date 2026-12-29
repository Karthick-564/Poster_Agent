"""Phone-scale checks for direct-mode posters, after fitting the actual copy."""

import numpy as np
from PIL import Image, ImageColor

PHONE_WIDTH = 360
MIN_SIZE = 12


def luminance(rgb):
    values = np.asarray(rgb, dtype=float) / 255
    linear = np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)
    return linear @ [.2126, .7152, .0722]


def audit(plan, rows, background, poster):
    """Estimate local contrast where drawing text changed pixels in each ink box."""
    with Image.open(background) as source, Image.open(poster) as final:
        base = source.convert("RGB")
        rendered = final.convert("RGB")
    results = []
    for row, line in zip(rows, plan["lines"], strict=True):
        left, top, right, bottom = row["ink"]
        box = max(0, left), max(0, top), min(base.width, right), min(base.height, bottom)
        size = row["size"] * PHONE_WIDTH / base.width
        issues = []
        if size < MIN_SIZE:
            issues.append("too small")
        if list(box) != row["ink"]:
            issues.append("outside canvas")
        ratio = None
        if box[2] > box[0] and box[3] > box[1]:
            before = np.asarray(base.crop(box), dtype=np.int16)
            after = np.asarray(rendered.crop(box), dtype=np.int16)
            changed = np.max(np.abs(after - before), axis=2) > 2
            if changed.any():
                style = line[9] if len(line) > 9 else {}
                if style.get("runs") or style.get("outline"):
                    # Sample painted interiors to account for multiple colors.
                    delta = np.max(np.abs(after-before), axis=2)
                    changed &= delta >= np.percentile(delta[changed], 40)
                    ink = luminance(after[changed])
                else:
                    ink = luminance(ImageColor.getrgb(line[7])[:3])
                surface = luminance(before[changed])
                contrast = (np.maximum(ink, surface)+.05) / (np.minimum(ink, surface)+.05)
                ratio = float(np.percentile(contrast, 5))
        if ratio is None:
            issues.append("no visible ink detected")
        elif ratio < (3 if size >= 24 else 4.5):
            issues.append("low contrast")
        results.append(dict(field=row["field"], phone_px=round(size, 2),
                            contrast_p05=round(ratio, 2) if ratio is not None else None,
                            issues=issues))
    return results



def guidance(rows, plan, width):
    """Report fitted sizes and grouping without returning local copy."""
    import math
    import re
    minimum = math.ceil(width * MIN_SIZE / PHONE_WIDTH)
    groups = {}
    fit = []
    recompose = []
    for i, (row, line) in enumerate(zip(rows, plan["lines"], strict=True)):
        size = row["size"]
        left, top, right, bottom = row["ink"]
        if size < minimum:
            fit.append(dict(line=i, fitted=size, estimated_width=math.ceil((right-left)*minimum/size)))
        requested = row.get("requested", line[5])
        if size < minimum or size < .8 * requested:
            target = max(minimum, math.ceil(.8 * requested))
            recompose.append(dict(line=i, field=row["field"], fitted=size, target=target,
                                  width_needed=math.ceil((right-left)*target/size)))
        key = re.sub(r"\[\d+\]$", "", row["field"])
        if key not in {"title", "event_title"}:
            groups.setdefault(key, []).append((i, size, line[6], left, top, bottom))
    consistency = []
    for key, group in groups.items():
        if len(group) < 2:
            continue
        sizes = [r[1] for r in group]
        if max(sizes) > min(sizes)*1.12 or len({r[2] for r in group}) > 1:
            consistency.append(f"{key} varies in weight, face or size")
        gaps = [b[4]-a[5] for a, b in zip(group, group[1:]) if abs(a[3]-b[3]) < width*.02]
        if len(gaps) >= 2 and max(gaps)-min(gaps) > .35*min(sizes):
            consistency.append(f"{key} has irregular line gaps")
    return dict(minimum_px=minimum, undersized=fit, consistency=consistency, recompose=recompose)


def regressions(first, revised):
    """Compare the weakest line of each field even after a line is split."""
    def floors(report):
        values = {}
        for row in report:
            field = row["field"]
            values[field] = min(values.get(field, MIN_SIZE), row["phone_px"])
        return values
    old, new = floors(first), floors(revised)
    return [key for key in old if new.get(key, 0) < old[key]]

