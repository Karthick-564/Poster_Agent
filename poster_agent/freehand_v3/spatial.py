"""Measure placement in canvas pixels without sharing local replacement copy."""
FIRST = """
Before placing copy, locate the main photographic subject in the background. Return subjects as a list of tight [left,top,right,bottom] boxes in canvas pixels for its visible parts ([] for abstract art). Reserve their silhouettes and breathing room. Place secondary information in genuinely quiet space. Consider the painted area of every shape as well as the lettering. Compose related lines as a group with closer spacing within the group than between groups. Use the actual visible letter height (often 70% of font size for capitals)."""
SECOND = """
The brief includes your draft and measured ink bounds [left,top,right,bottom] in line order. Review the original image against those measurements. Resolve subject intrusions, collisions and excessive gaps within related text. Keep clear space between unrelated groups and retain working choices. Return the complete revised plan including subjects."""


def measurements(plan, rows, canvas):
    boxes = [row["ink"] for row in rows]
    issues = [] if "subjects" in plan else ["Subject locations missing. Check the image."]
    pad = round(min(canvas) * .015)

    def near(a, b, gap=0):
        return all(min(a[i+2], b[i+2]) + gap > max(a[i], b[i]) for i in (0, 1))

    objects = [(f"line {i}", box) for i, box in enumerate(boxes)]
    for i, rect in enumerate(plan.get("rectangles", [])):
        x, y, w, h = rect[:4]
        objects.append((f"rectangle {i}", [x, y, x+w, y+h]))
    for j, subject in enumerate(plan.get("subjects", [])):
        for name, box in objects:
            if near(subject, box, pad):
                issues.append(f"{name} within {pad}px of or covering subject {j}")
    for i, box in enumerate(boxes):
        for j, other in enumerate(boxes[:i]):
            if near(box, other):
                issues.append(f"lines {j} and {i} overlap")
    titles = [r["ink"] for r in rows if r["field"] in ("title", "event_title")]
    if titles:
        bottom = max(b[3] for b in titles)
        following = [b[1] for b in boxes if b[1] >= bottom]
        if following and min(following)-bottom > .04 * canvas[1]:
            issues.append(f"{min(following)-bottom}px below title before next text group")
    return dict(ink=boxes, review=issues)
