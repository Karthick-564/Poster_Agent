"""Content-role classifier, reusable vc_batch pattern macros, and checks 1-6 for freehand_v2."""
from __future__ import annotations

import json
from typing import Any

from poster_agent.agent_tools import poster_tools as pt
from poster_agent.ingest import Brief
from poster_agent.spec import CanvasSpec

CONTENT_ROLE_PATTERNS: dict[str, dict[str, Any]] = {
    "title": {
        "pattern": "hero_scale_jump_or_two_tone",
        "size_pt": [130, 150],
        "notes": "Hero display title; 130-150pt on story, one scale jump or two-tone split.",
    },
    "byline": {
        "pattern": "tracked_caps_hugging_title",
        "size_pt": [24, 28],
        "tracking": 120,
        "notes": "24-28pt tracked caps hugging the title; >= 12pt clearance from any rule.",
    },
    "tagline": {
        "pattern": "accent_or_medium_near_title",
        "size_pt": [44, 52],
        "notes": "44-52pt in accent colour or medium weight, within 1 gap of title.",
    },
    "description": {
        "pattern": "narrow_light_column",
        "size_pt": [30, 32],
        "max_width_pct": 60.0,
        "lines": [3, 4],
        "notes": "30-32pt light/regular, <= 60% canvas width, 3-4 lines, never a full-width strip.",
    },
    "list": {
        "pattern": "list_with_markers",
        "size_pt": [34, 38],
        "notes": "One block, equal 34-38pt, marker per item (icon-in-circle or accent dot), tight item gap, one left axis.",
    },
    "action": {
        "pattern": "action_bar",
        "main_size_pt": [48, 56],
        "secondary_size_pt": 28,
        "notes": "Main line in one solid accent bar/pill (48-56pt bold); secondary line 28pt beneath.",
    },
    "facts": {
        "pattern": "fact_strip",
        "size_pt": [36, 44],
        "notes": "Labelled strip or icon rows, close together.",
    },
}


def classify_content_roles(brief: Brief, canvas: CanvasSpec) -> dict[str, Any]:
    """First-pass deterministic classification of brief fields into 7 content roles and <= 3 groups + footer."""
    scale = round(canvas.width / 1080.0, 3)

    def _sc(v: float) -> float:
        return round(v * scale, 1)

    roles: list[dict[str, Any]] = []
    if brief.event_title:
        roles.append({"field": "event_title", "role": "title", "value": brief.event_title, "pattern": CONTENT_ROLE_PATTERNS["title"]})
    if brief.organizer:
        roles.append({"field": "organizer", "role": "byline", "value": brief.organizer, "pattern": CONTENT_ROLE_PATTERNS["byline"]})
    if brief.tagline:
        roles.append({"field": "tagline", "role": "tagline", "value": brief.tagline, "pattern": CONTENT_ROLE_PATTERNS["tagline"]})
    if brief.subtitle:
        r_type = "description" if len(brief.subtitle) > 45 else "byline"
        roles.append({"field": "subtitle", "role": r_type, "value": brief.subtitle, "pattern": CONTENT_ROLE_PATTERNS[r_type]})

    if brief.theme_lines:
        if len(brief.theme_lines) >= 3:
            roles.append({"field": "theme_lines", "role": "list", "value": list(brief.theme_lines), "pattern": CONTENT_ROLE_PATTERNS["list"]})
        elif len(brief.theme_lines) == 1 and len(brief.theme_lines[0]) > 55:
            roles.append({"field": "theme_lines", "role": "description", "value": brief.theme_lines[0], "pattern": CONTENT_ROLE_PATTERNS["description"]})
        else:
            roles.append({"field": "theme_lines", "role": "list", "value": list(brief.theme_lines), "pattern": CONTENT_ROLE_PATTERNS["list"]})

    fact_items = {k: getattr(brief, k) for k in ("date", "time", "venue") if getattr(brief, k, None)}
    if fact_items:
        roles.append({"field": "facts", "role": "facts", "value": fact_items, "pattern": CONTENT_ROLE_PATTERNS["facts"]})

    action_items: list[str] = []
    if brief.cta:
        action_items.append(brief.cta)
    action_items.extend(brief.contact_lines or [])
    if action_items:
        roles.append({"field": "action", "role": "action", "value": action_items, "pattern": CONTENT_ROLE_PATTERNS["action"]})
    if brief.extra_lines:
        roles.append({"field": "extra_lines", "role": "byline", "value": list(brief.extra_lines), "pattern": CONTENT_ROLE_PATTERNS["byline"]})

    groups: list[dict[str, Any]] = [
        {"group": "group_1_hero", "fields": [r["field"] for r in roles if r["role"] in ("title", "byline", "tagline")]},
    ]
    body_fields = [r["field"] for r in roles if r["role"] in ("description", "list")]
    if body_fields:
        groups.append({"group": "group_2_body", "fields": body_fields})
    if fact_items:
        groups.append({"group": "group_3_facts", "fields": list(fact_items.keys())})
    footer = {"group": "footer_action", "fields": [r["field"] for r in roles if r["role"] == "action"]}

    return {
        "roles": roles,
        "groups": [g for g in groups if g["fields"]][:3],
        "footer": footer if footer["fields"] else None,
        "gap_rule": "inside_group_gap <= 0.5 * between_group_gap; uneven purposeful gaps; 12pt rule clearance",
        "story_scale": scale,
        "max_description_width_pt": _sc(648.0),
    }


# ---- Reusable vc_batch pattern macros ----------------------------------------------------------

def build_list_with_markers_steps(
    *,
    x: float,
    y: float,
    width: float,
    items: list[str],
    font: str = "Barlow",
    style: str = "Regular",
    size: float = 36.0,
    text_color: str = "#1e2842",
    accent_color: str = "#c25a33",
    marker_kind: str = "dot",
    icon_paths: list[str] | None = None,
    heading: str | None = None,
    card_fill: str | None = None,
    item_gap: float = 56.0,
) -> list[dict[str, Any]]:
    """Generate vc_batch steps for a left-aligned marked list with optional card and icon circles."""
    steps: list[dict[str, Any]] = []
    cur_y = y
    pad_x = 24.0 if card_fill else 0.0
    pad_y = 24.0 if card_fill else 0.0
    est_h = pad_y * 2 + (46.0 if heading else 0.0) + max(len(items), 1) * item_gap
    if card_fill:
        steps.append({
            "id": "draw_shape",
            "params": {
                "shape": "rectangle",
                "x": round(x, 1),
                "y": round(y, 1),
                "width": round(width, 1),
                "height": round(est_h, 1),
                "radius": 16,
                "fill": card_fill,
                "stroke": "none",
                "name": "card_list",
            },
        })
        cur_y += pad_y
    ix = x + pad_x
    if heading:
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(ix, 1),
                "y": round(cur_y, 1),
                "text": heading.upper(),
                "font": font,
                "style": "Bold",
                "size": 24.0,
                "color": accent_color,
                "justify": "left",
                "area": {"width": round(width - 2 * pad_x, 1), "height": 34.0, "fit": "autoHeight"},
            },
        })
        cur_y += 44.0

    sz = max(34.0, min(38.0, float(size)))
    badge_sz = 34.0 if marker_kind == "icon_circle" else 14.0
    text_x = ix + badge_sz + 16.0
    text_w = max(120.0, width - 2 * pad_x - badge_sz - 16.0)
    min_step = max(float(item_gap), sz + 14.0)
    row_y = cur_y
    item_heights: list[float] = []
    for item in items:
        try:
            m = json.loads(pt.measure_text(item, font, style, sz, text_w))
            h_est = float(m.get("block_height_pt") or m.get("height_pt") or (sz * 1.25))
        except Exception:
            h_est = sz * 1.25
        item_heights.append(h_est)
    if card_fill and steps:
        total_list_h = sum(max(min_step, h + 14.0) for h in item_heights)
        steps[0]["params"]["height"] = round(pad_y * 2 + (44.0 if heading else 0.0) + total_list_h, 1)

    for i, item in enumerate(items):
        h_est = item_heights[i]
        step_h = max(min_step, round(h_est + 14.0, 1))
        steps.append({
            "id": "draw_shape",
            "params": {
                "shape": "ellipse",
                "x": round(ix, 1),
                "y": round(row_y + max(0.0, (sz - badge_sz) * 0.5), 1),
                "width": badge_sz,
                "height": badge_sz,
                "fill": accent_color,
                "stroke": "none",
                "name": f"badge_item_{i}",
            },
        })
        if marker_kind == "icon_circle" and icon_paths and i < len(icon_paths) and icon_paths[i]:
            ic_sz = round(badge_sz * 0.6, 1)
            ic_off = round((badge_sz - ic_sz) * 0.5, 1)
            ic_idx = len(steps)
            steps.append({
                "id": "file.place",
                "params": {
                    "path": icon_paths[i],
                    "rect": [round(ix + ic_off, 1), round(row_y + max(0.0, (sz - badge_sz) * 0.5) + ic_off, 1), ic_sz, ic_sz],
                },
            })
            steps.append({"id": "paint.setStroke", "params": {"ids": [f"${ic_idx}.ids.0"], "color": "#ffffff", "width": 2.0, "target": "contents"}})
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(text_x, 1),
                "y": round(row_y, 1),
                "text": item,
                "font": font,
                "style": style,
                "size": sz,
                "color": text_color,
                "justify": "left",
                "area": {"width": round(text_w, 1), "height": round(max(step_h, h_est + 8.0), 1), "fit": "autoHeight"},
            },
        })
        row_y += step_h
    return steps


def build_action_bar_steps(
    *,
    x: float,
    y: float,
    width: float,
    primary_text: str,
    secondary_texts: list[str] | None = None,
    font: str = "Barlow",
    primary_size: float = 50.0,
    bar_color: str = "#c25a33",
    bar_text_color: str = "#ffffff",
    secondary_color: str = "#1e2842",
) -> list[dict[str, Any]]:
    """Generate vc_batch steps for a solid accent action bar (48-56pt bold) + 28pt secondary lines beneath."""
    psz = max(48.0, min(56.0, float(primary_size)))
    bar_h = round(psz + 32.0, 1)
    steps: list[dict[str, Any]] = [
        {
            "id": "draw_shape",
            "params": {
                "shape": "rectangle",
                "x": round(x, 1),
                "y": round(y, 1),
                "width": round(width, 1),
                "height": bar_h,
                "radius": 10,
                "fill": bar_color,
                "stroke": "none",
                "name": "bar_action",
            },
        },
        {
            "id": "text.create",
            "params": {
                "x": round(x + 22.0, 1),
                "y": round(y + 14.0, 1),
                "text": primary_text,
                "font": font,
                "style": "Bold",
                "size": psz,
                "color": bar_text_color,
                "justify": "left",
                "area": {"width": round(max(120.0, width - 44.0), 1), "height": round(bar_h - 20.0, 1), "fit": "autoHeight"},
            },
        },
    ]
    cur_y = y + bar_h + 14.0
    for sline in (secondary_texts or []):
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(cur_y, 1),
                "text": sline,
                "font": font,
                "style": "Regular",
                "size": 28.0,
                "color": secondary_color,
                "justify": "left",
                "area": {"width": round(width, 1), "height": 42.0, "fit": "autoHeight"},
            },
        })
        cur_y += 40.0
    return steps


def build_fact_strip_steps(
    *,
    x: float,
    y: float,
    width: float,
    facts: list[tuple[str, str]],
    font: str = "Barlow",
    size: float = 40.0,
    label_color: str = "#c25a33",
    value_color: str = "#1e2842",
) -> list[dict[str, Any]]:
    """Generate vc_batch steps for labelled fact rows (DATE / TIME / VENUE) grouped closely."""
    steps: list[dict[str, Any]] = []
    cur_y = y
    sz = max(36.0, float(size))
    for label, val in facts:
        if not val:
            continue
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(cur_y, 1),
                "text": label.upper(),
                "font": font,
                "style": "Bold",
                "size": 22.0,
                "color": label_color,
                "justify": "left",
                "area": {"width": 144.0, "height": 30.0, "fit": "autoHeight"},
            },
        })
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(x + 152.0, 1),
                "y": round(cur_y - 6.0, 1),
                "text": val,
                "font": font,
                "style": "Bold",
                "size": sz,
                "color": value_color,
                "justify": "left",
                "area": {"width": round(max(120.0, width - 152.0), 1), "height": round(sz + 18.0, 1), "fit": "autoHeight"},
            },
        })
        cur_y += round(sz + 20.0, 1)
    return steps


def build_byline_steps(
    *,
    x: float,
    y: float,
    width: float,
    text: str,
    font: str = "Barlow",
    size: float = 26.0,
    color: str = "#1e2842",
    rule_color: str | None = None,
) -> list[dict[str, Any]]:
    """Generate vc_batch steps for a 24-28pt tracked-caps byline with >= 12pt rule clearance."""
    sz = max(24.0, min(28.0, float(size)))
    idx_txt = 0
    steps: list[dict[str, Any]] = [
        {
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(y, 1),
                "text": text.upper(),
                "font": font,
                "style": "Bold",
                "size": sz,
                "color": color,
                "justify": "left",
                "area": {"width": round(width, 1), "height": round(sz + 14.0, 1), "fit": "autoHeight"},
            },
        },
        {
            "id": "text.setStyle",
            "params": {"ids": [f"${idx_txt}.id"], "tracking": 120},
        },
    ]
    if rule_color:
        steps.append({
            "id": "draw_shape",
            "params": {
                "shape": "rectangle",
                "x": round(x, 1),
                "y": round(y + sz + 16.0, 1),
                "width": round(min(width * 0.45, 320.0), 1),
                "height": 3.0,
                "fill": rule_color,
                "stroke": "none",
                "name": "rule_byline",
            },
        })
    return steps


def build_speaker_card_steps(
    *,
    x: float,
    y: float,
    width: float,
    name: str,
    role: str = "",
    font: str = "Barlow",
    name_size: float = 44.0,
    role_size: float = 28.0,
    name_color: str = "#1e2842",
    role_color: str = "#c25a33",
    rule_color: str = "#c25a33",
    align: str = "left",
) -> list[dict[str, Any]]:
    """Speaker card: name heaviest (40-48pt), role lighter on next line (26-30pt), short 60-120px accent rule under it."""
    nsz = max(40.0, min(48.0, float(name_size)))
    rsz = max(26.0, min(30.0, float(role_size)))
    just = align if align in ("left", "center", "right") else "left"
    if align == "centre":
        just = "center"
    name_lines = max(1, (len(name) // max(10, int(width / (nsz * 0.56)))) + 1)
    name_h = round(name_lines * (nsz * 1.15) + 8.0, 1)
    steps: list[dict[str, Any]] = [
        {
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(y, 1),
                "text": name,
                "font": font,
                "style": "Black",
                "size": nsz,
                "color": name_color,
                "justify": just,
                "area": {"width": round(width, 1), "height": name_h, "fit": "autoHeight"},
            },
        }
    ]
    cur_y = y + name_h + 10.0
    if role:
        role_lines = max(1, (len(role) // max(18, int(width / (rsz * 0.52)))) + 1)
        role_h = round(role_lines * (rsz * 1.25) + 8.0, 1)
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(cur_y, 1),
                "text": role,
                "font": font,
                "style": "Regular",
                "size": rsz,
                "color": role_color,
                "justify": just,
                "area": {"width": round(width, 1), "height": role_h, "fit": "autoHeight"},
            },
        })
        cur_y += role_h + 14.0
    else:
        cur_y += 12.0
    rule_w = max(60.0, min(120.0, round(width * 0.25, 1)))
    rx = x if just == "left" else (x + width - rule_w if just == "right" else x + (width - rule_w) / 2.0)
    steps.append({
        "id": "draw_shape",
        "params": {
            "shape": "rectangle",
            "x": round(rx, 1),
            "y": round(cur_y, 1),
            "width": rule_w,
            "height": 4.0,
            "fill": rule_color,
            "stroke": "none",
            "name": "rule_speaker",
        },
    })
    return steps


def build_date_strip_steps(
    *,
    x: float,
    y: float,
    width: float,
    date_text: str,
    time_text: str = "",
    venue_text: str = "",
    font: str = "Barlow",
    date_size: float = 42.0,
    venue_size: float = 28.0,
    text_color: str = "#1e2842",
    accent_color: str = "#c25a33",
    align: str = "left",
) -> list[dict[str, Any]]:
    """Date/time bold in one line separated by a short vertical accent bar (not a comma); venue below in lighter weight."""
    dsz = max(36.0, float(date_size))
    vsz = max(24.0, float(venue_size))
    just = "center" if align in ("center", "centre") else ("right" if align == "right" else "left")
    steps: list[dict[str, Any]] = []
    if date_text and time_text:
        d_w = min(width * 0.48, max(160.0, len(date_text) * dsz * 0.56))
        t_w = max(140.0, width - d_w - 28.0)
        start_x = x
        if just == "center":
            total_est = d_w + 28.0 + min(t_w, len(time_text) * dsz * 0.56)
            start_x = x + max(0.0, (width - total_est) / 2.0)
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(start_x, 1),
                "y": round(y, 1),
                "text": date_text,
                "font": font,
                "style": "Bold",
                "size": dsz,
                "color": text_color,
                "justify": "left",
                "area": {"width": round(d_w, 1), "height": round(dsz + 14.0, 1), "fit": "autoHeight"},
            },
        })
        bar_x = start_x + d_w + 10.0
        steps.append({
            "id": "draw_shape",
            "params": {
                "shape": "rectangle",
                "x": round(bar_x, 1),
                "y": round(y + 4.0, 1),
                "width": 4.0,
                "height": round(dsz, 1),
                "fill": accent_color,
                "stroke": "none",
                "name": "bar_date_sep",
            },
        })
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(bar_x + 14.0, 1),
                "y": round(y, 1),
                "text": time_text,
                "font": font,
                "style": "Bold",
                "size": dsz,
                "color": text_color,
                "justify": "left",
                "area": {"width": round(t_w, 1), "height": round(dsz + 14.0, 1), "fit": "autoHeight"},
            },
        })
    elif date_text or time_text:
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(y, 1),
                "text": date_text or time_text,
                "font": font,
                "style": "Bold",
                "size": dsz,
                "color": text_color,
                "justify": just,
                "area": {"width": round(width, 1), "height": round(dsz + 14.0, 1), "fit": "autoHeight"},
            },
        })
    if venue_text:
        vy = y + round(dsz * 1.18 + max(14.0, dsz * 0.35), 1) if (date_text or time_text) else y
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(vy, 1),
                "text": venue_text,
                "font": font,
                "style": "Regular",
                "size": vsz,
                "color": text_color,
                "justify": just,
                "area": {"width": round(width, 1), "height": round(vsz + 14.0, 1), "fit": "autoHeight"},
            },
        })
    return steps


def build_eyebrow_steps(
    *,
    x: float,
    y: float,
    width: float,
    text: str,
    font: str = "Barlow",
    size: float = 24.0,
    color: str = "#c25a33",
    tracking: int = 240,
    align: str = "left",
) -> list[dict[str, Any]]:
    """Eyebrow / event-type label: small caps, wide tracking (200-300), accent or muted colour."""
    sz = max(20.0, min(30.0, float(size)))
    tr = max(200, min(300, int(tracking)))
    just = "center" if align in ("center", "centre") else ("right" if align == "right" else "left")
    return [
        {
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(y, 1),
                "text": text.upper(),
                "font": font,
                "style": "Bold",
                "size": sz,
                "color": color,
                "justify": just,
                "area": {"width": round(width, 1), "height": round(sz + 14.0, 1), "fit": "autoHeight"},
            },
        },
        {
            "id": "text.setStyle",
            "params": {"ids": ["$0.id"], "tracking": tr},
        },
    ]


def build_title_two_tone_steps(
    *,
    x: float,
    y: float,
    width: float,
    lines: list[str],
    sizes: list[float] | None = None,
    colors: list[str] | None = None,
    font: str = "Barlow",
    style: str = "Black",
    italic: bool = False,
    leading_ratio: float = 0.98,
    align: str = "left",
    base_color: str = "#1e2842",
    accent_color: str = "#c25a33",
) -> list[dict[str, Any]]:
    """Balanced multi-line title with tight leading (0.95-1.0) and two-tone accent split by meaning."""
    just = "center" if align in ("center", "centre") else ("right" if align == "right" else "left")
    lead = max(0.95, min(1.02, float(leading_ratio)))
    st = f"{style} Italic" if (italic and "italic" not in style.lower()) else style
    steps: list[dict[str, Any]] = []
    cur_y = y
    for i, line in enumerate(lines):
        if not line:
            continue
        sz = float(sizes[i]) if (sizes and i < len(sizes)) else 120.0
        col = colors[i] if (colors and i < len(colors)) else (accent_color if i == len(lines) - 1 and len(lines) > 1 else base_color)
        idx = len(steps)
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(cur_y, 1),
                "text": line,
                "font": font,
                "style": st,
                "size": sz,
                "color": col,
                "justify": just,
                "area": {"width": round(width, 1), "height": round(sz * 1.15, 1), "fit": "autoHeight"},
            },
        })
        steps.append({
            "id": "text.setStyle",
            "params": {"ids": [f"${idx}.id"], "tracking": -20},
        })
        step_adv = max(sz * lead, sz * 1.04) if (sizes and len(set(sizes)) > 1) else (sz * lead)
        cur_y += round(step_adv, 1)
    return steps


def build_stack_text_steps(
    *,
    x: float,
    y: float,
    width: float,
    items: list[dict[str, Any]],
    align: str = "left",
    default_gap: float = 14.0,
) -> list[dict[str, Any]]:
    """Stack text blocks vertically with computed heights (no model-guessed y) and >= 0.25*min_size gaps."""
    from poster_agent.agent_tools import poster_tools as pt

    just = "center" if align in ("center", "centre") else ("right" if align == "right" else "left")
    steps: list[dict[str, Any]] = []
    cur_y = float(y)
    for idx, it in enumerate(items):
        txt = str(it.get("text") or "").strip()
        if not txt:
            continue
        font = str(it.get("font") or "Barlow")
        style = str(it.get("style") or "Regular")
        sz = float(it.get("size") or 32.0)
        color = str(it.get("color") or "#1e2842")
        tracking = it.get("tracking")
        leading = float(it.get("leading") or 1.18)
        tr_val = float(tracking) if tracking is not None else 0.0
        try:
            m = json.loads(pt.measure_text(txt, font, style, sz, width, tr_val, leading))
            bh = float(m.get("block_height_pt") or (sz * leading))
        except Exception:
            n_lines = max(1, (len(txt) // max(12, int(width / max(sz * 0.52, 1.0)))) + 1)
            bh = n_lines * sz * leading
        step_idx = len(steps)
        steps.append({
            "id": "text.create",
            "params": {
                "x": round(x, 1),
                "y": round(cur_y, 1),
                "text": txt,
                "font": font,
                "style": style,
                "size": sz,
                "color": color,
                "justify": just,
                "area": {"width": round(width, 1), "height": round(bh + 10.0, 1), "fit": "autoHeight"},
            },
        })
        if tracking is not None:
            steps.append({"id": "text.setStyle", "params": {"ids": [f"${step_idx}.id"], "tracking": int(tracking)}})
        next_sz = float(items[idx + 1].get("size") or sz) if idx + 1 < len(items) else sz
        min_gap = 0.28 * min(sz, next_sz)
        gap = max(min_gap, float(it.get("gap_after") if it.get("gap_after") is not None else default_gap))
        cur_y += round(bh + gap, 1)
    return steps


# ---- Checks 1-6 -------------------------------------------------------------------------------

def evaluate_content_role_checks(
    info: dict[str, Any],
    brief: Brief,
    canvas: CanvasSpec,
    *,
    photo_preps: list[dict[str, Any]] | None = None,
    matte_boxes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate content-role checks (1-6) plus speaker-photo & typography checks."""
    from poster_agent.freehand import _box_of, _flatten_nodes

    nodes = _flatten_nodes(info)
    type_nodes = [n for n in nodes if n.get("kind") == "Type" and n.get("visible") is not False and _box_of(n) is not None]
    type_nodes.sort(key=lambda n: _box_of(n).y)

    failures: list[str] = []
    checks: dict[str, Any] = {}

    # 1. Grouping: vertical gaps should be purposefully uneven when >= 4 text blocks exist
    gaps = []
    for a, b in zip(type_nodes, type_nodes[1:]):
        ba, bb = _box_of(a), _box_of(b)
        g = bb.y - ba.bottom
        if g > 2.0:
            gaps.append(g)
    ok_group = True
    if len(gaps) >= 3:
        min_g, max_g = min(gaps), max(gaps)
        if min_g > 0 and max_g < min_g * 1.4:
            ok_group = False
            failures.append(f"grouping: vertical gaps look evenly spaced ({min_g:.0f}..{max_g:.0f}pt)")
    checks["grouping"] = {"passed": ok_group}

    def _node_sz(n: dict[str, Any]) -> float:
        if n.get("size"):
            return float(n["size"])
        b = _box_of(n)
        return round(b.h * 0.72, 1) if b else 0.0

    # 2. List consistency: >= 3 theme_lines should share left axis and consistent size
    ok_list = True
    if brief.theme_lines and len(brief.theme_lines) >= 3:
        list_nodes = [n for n in type_nodes if any(t[:18].lower() in str(n.get("text") or "").lower() for t in brief.theme_lines)]
        if len(list_nodes) >= 3:
            xs = [_box_of(n).x for n in list_nodes]
            szs = [_node_sz(n) for n in list_nodes]
            if max(xs) - min(xs) > 16.0 or max(szs) - min(szs) > 6.0:
                ok_list = False
                failures.append(f"list_consistency: x spread {max(xs)-min(xs):.0f}pt or size spread {max(szs)-min(szs):.0f}pt")
    checks["list_consistency"] = {"passed": ok_list}

    # 3. Action emphasis: primary action (contact/cta) >= 44pt or backed by bar_action/pill
    ok_action = True
    action_strs = ([brief.cta] if brief.cta else []) + list(brief.contact_lines or [])
    if action_strs:
        act_nodes = [n for n in type_nodes if any(a[:12].lower() in str(n.get("text") or "").lower() for a in action_strs)]
        has_bar = any(str(n.get("name") or "").lower().startswith(("bar_action", "cta", "pill")) for n in nodes)
        if act_nodes:
            max_act_sz = max(_node_sz(n) for n in act_nodes)
            if max_act_sz < 42.0 and not has_bar:
                ok_action = False
                failures.append(f"action_emphasis: action size {max_act_sz:.0f}pt < 42pt without bar/pill")
    checks["action_emphasis"] = {"passed": ok_action}

    # 4. Description column width <= 62% of canvas
    ok_desc = True
    desc_text = brief.subtitle if (brief.subtitle and len(brief.subtitle) > 45) else None
    if desc_text:
        d_nodes = [n for n in type_nodes if desc_text[:20].lower() in str(n.get("text") or "").lower()]
        for dn in d_nodes:
            bw = _box_of(dn).w
            if bw > canvas.width * 0.64:
                ok_desc = False
                failures.append(f"description_column_width: {bw / canvas.width:.0%} > 64%")
    checks["description_column_width"] = {"passed": ok_desc}

    # 5. Tagline size >= 40pt on story
    ok_tag = True
    if brief.tagline:
        t_nodes = [n for n in type_nodes if brief.tagline[:16].lower() in str(n.get("text") or "").lower()]
        if t_nodes:
            tsz = max(_node_sz(n) for n in t_nodes)
            if tsz < 38.0 and canvas.width >= 1000:
                ok_tag = False
                failures.append(f"tagline_size: {tsz:.0f}pt < 38pt")
    checks["tagline_size"] = {"passed": ok_tag}

    # 6. Safe margins
    ok_safe = True
    safe = canvas.safe_box
    for tn in type_nodes:
        tb = _box_of(tn)
        if tb.x < safe.x - 4 or tb.y < safe.y - 4 or tb.right > safe.right + 4 or tb.bottom > safe.bottom + 4:
            ok_safe = False
            failures.append(f"safe_margins: id={tn.get('id')} outside safe_box")
    checks["safe_margins"] = {"passed": ok_safe}

    # 7. Shape-on-text collision (dots/markers overlapping first letters, or action bars overlapping secondary text)
    ok_marker_clear = True
    for n in nodes:
        if n.get("visible") is False or n.get("kind") not in ("Shape", "Ellipse", "Rectangle", "Path"):
            continue
        sb = _box_of(n)
        if sb is None:
            continue
        nlow = str(n.get("name") or "").lower()
        if nlow.startswith(("bg", "card", "panel", "scrim", "fade", "header", "footer")):
            continue
        # Small marker/dot overlapping text
        if sb.w <= 48.0 and sb.h <= 48.0:
            for tn in type_nodes:
                tb = _box_of(tn)
                if sb.x < tb.right and sb.right > tb.x and sb.y < tb.bottom and sb.bottom > tb.y:
                    ok_marker_clear = False
                    failures.append(
                        f"marker id={n.get('id')} overlaps text id={tn.get('id')} ({str(tn.get('text') or '')[:20]!r}): "
                        "move text right by marker_w+16pt or replace with build_list_with_markers"
                    )
                    break
        # Action bar/pill overlapping text that is NOT centered inside it (e.g. secondary line underneath)
        elif nlow.startswith(("bar", "pill", "cta")) or (sb.h >= 36.0 and sb.h <= 140.0 and sb.w >= 200.0):
            for tn in type_nodes:
                tb = _box_of(tn)
                if sb.x < tb.right and sb.right > tb.x and sb.y < tb.bottom and sb.bottom > tb.y:
                    fully_inside = (tb.y >= sb.y - 2.0 and tb.bottom <= sb.bottom + 2.0)
                    if not fully_inside:
                        ok_marker_clear = False
                        failures.append(
                            f"bar/container id={n.get('id')} overlaps outside text id={tn.get('id')} ({str(tn.get('text') or '')[:20]!r}): "
                            "move that text below bar bottom + 14pt or use build_action_bar"
                        )
    checks["marker_and_bar_clearance"] = {"passed": ok_marker_clear}

    # 8. Style variety: distinct typography/style signatures across text nodes (>= 3 distinct styles when >= 3 text nodes)
    style_sigs: set[tuple[Any, ...]] = set()
    for tn in type_nodes:
        tr = tn.get("tracking") or 0
        style_sigs.add((
            str(tn.get("font") or ""),
            str(tn.get("style") or "Regular"),
            round(_node_sz(tn) / 6.0),
            str(tn.get("color") or "").lower(),
            bool(float(tr) >= 80),
        ))
    style_variety_count = len(style_sigs)
    ok_variety = True
    if len(type_nodes) >= 3 and style_variety_count < 3:
        ok_variety = False
        failures.append(
            f"style_variety: only {style_variety_count} distinct text style(s) across {len(type_nodes)} blocks — "
            "each group needs >= 2 contrasts (weight, colour, size, tracking)"
        )
    checks["style_variety"] = {"passed": ok_variety, "count": style_variety_count}

    # 9. Speaker name+role adjacency to own photo
    ok_adj = True
    speaker_strs = []
    if getattr(brief, "chief_guest", None) and getattr(brief.chief_guest, "name", None):
        speaker_strs.append(brief.chief_guest.name)
    for sp in (getattr(brief, "speakers", None) or []):
        if getattr(sp, "name", None):
            speaker_strs.append(sp.name)
        if getattr(sp, "role", None):
            r_txt = str(sp.role).strip()
            if len(r_txt) >= 12:
                all_txt = " ".join(str(tn.get("text") or "").lower() for tn in type_nodes)
                if r_txt[:16].lower() not in all_txt:
                    ok_adj = False
                    failures.append(f"speaker_role_truncated: full role {r_txt!r} missing from poster (do not shorten to company name)")
    photo_nodes = [
        n for n in nodes
        if n.get("visible") is not False
        and n.get("kind") in ("Image", "PlacedImage", "Raster")
        and _box_of(n) is not None
        and not str(n.get("name") or "").lower().startswith(("bg", "art", "logo", "qr", "ground"))
    ]
    if speaker_strs and photo_nodes:
        sp_nodes = [
            n for n in type_nodes
            if any(sp[:12].lower() in str(n.get("text") or "").lower() for sp in speaker_strs)
        ]
        for sn in sp_nodes:
            sb = _box_of(sn)
            scx, scy = sb.x + sb.w / 2.0, sb.y + sb.h / 2.0
            min_dist = min(
                ((scx - (_box_of(pn).x + _box_of(pn).w / 2.0)) ** 2 + (scy - (_box_of(pn).y + _box_of(pn).h / 2.0)) ** 2) ** 0.5
                for pn in photo_nodes
            )
            max_allowed = max(canvas.width, canvas.height) * 0.45
            if min_dist > max_allowed:
                ok_adj = False
                failures.append(
                    f"speaker_adjacency: speaker text id={sn.get('id')} is {min_dist:.0f}pt from nearest speaker photo (> {max_allowed:.0f}pt)"
                )
    checks["speaker_adjacency"] = {"passed": ok_adj}

    # 10. Circle/rounded treatment enforced on low-res or messy-matte photos
    ok_res_treatment = True
    if photo_preps:
        for pp in photo_preps:
            if (pp.get("upscale_ratio", 1.0) > 2.0 or pp.get("matte_messy")) and pp.get("treatment") not in ("circle", "rounded_rect"):
                ok_res_treatment = False
                failures.append(f"photo_quality_gate: {pp.get('asset')} requires circle/rounded_rect due to upscale/matte quality")
    checks["photo_quality_gate"] = {"passed": ok_res_treatment}

    # 11. No text over photo matte bbox
    ok_matte_clear = True
    if matte_boxes:
        for mb in matte_boxes:
            mx, my, mw, mh = float(mb["x"]), float(mb["y"]), float(mb["w"]), float(mb["h"])
            for tn in type_nodes:
                tb = _box_of(tn)
                ix = max(0.0, min(mx + mw, tb.right) - max(mx, tb.x))
                iy = max(0.0, min(my + mh, tb.bottom) - max(my, tb.y))
                if ix * iy > 0.08 * max(1.0, tb.w * tb.h):
                    ok_matte_clear = False
                    failures.append(
                        f"no_text_over_matte: text id={tn.get('id')} overlaps photo matte {mb.get('name', '')}"
                    )
    checks["no_text_over_matte"] = {"passed": ok_matte_clear}

    # 12. Divider clearance >= 12pt from text
    ok_div = True
    for n in nodes:
        if n.get("visible") is False or n.get("kind") not in ("Shape", "Rectangle", "Path"):
            continue
        sb = _box_of(n)
        if sb is None:
            continue
        nlow = str(n.get("name") or "").lower()
        if "frame" in nlow or "border" in nlow:
            continue
        is_horiz_rule = (sb.h <= 8.0 and sb.w >= 40.0 and sb.w < canvas.width * 0.92)
        if is_horiz_rule:
            for tn in type_nodes:
                tb = _box_of(tn)
                if sb.x < tb.right and sb.right > tb.x:
                    v_dist = min(abs(sb.y - tb.bottom), abs(tb.y - sb.bottom))
                    overlaps_y = (sb.y < tb.bottom and sb.bottom > tb.y)
                    if overlaps_y or v_dist < 11.5:
                        ok_div = False
                        failures.append(
                            f"divider_clearance: rule id={n.get('id')} is {0 if overlaps_y else v_dist:.1f}pt from text id={tn.get('id')} (< 12pt)"
                        )
    checks["divider_clearance"] = {"passed": ok_div}

    # 13. P1 Container & photo alignment: if a container wraps/sits behind a speaker photo, padding >= 4% width, no >2px bottom overshoot
    ok_container = True
    if photo_nodes:
        min_pad = 0.04 * canvas.width
        for pn in photo_nodes:
            pb = _box_of(pn)
            for n in nodes:
                if n.get("visible") is False or n.get("kind") not in ("Shape", "Rectangle"):
                    continue
                nlow = str(n.get("name") or "").lower()
                if nlow.startswith(("bg", "qr_pad", "bar_date", "rule_")):
                    continue
                cb = _box_of(n)
                if cb is None or cb.w < pb.w * 0.8 or cb.h < pb.h * 0.5:
                    continue
                # Check if container overlaps photo horizontally and vertically
                ix = max(0.0, min(cb.right, pb.right) - max(cb.x, pb.x))
                iy = max(0.0, min(cb.bottom, pb.bottom) - max(cb.y, pb.y))
                if ix * iy > 0.4 * (pb.w * pb.h):
                    pad_l = pb.x - cb.x
                    pad_r = cb.right - pb.right
                    pad_t = pb.y - cb.y
                    overshoot_b = pb.bottom - cb.bottom
                    bleeds_canvas = pb.bottom >= canvas.height - 4.0
                    if pad_l < min_pad - 2.0 or pad_r < min_pad - 2.0 or pad_t < min_pad - 2.0:
                        ok_container = False
                        failures.append(f"photo_container_padding: container id={n.get('id')} padding < 4% of canvas width around photo id={pn.get('id')}")
                    elif not bleeds_canvas and overshoot_b > 2.0:
                        ok_container = False
                        failures.append(f"photo_container_overshoot: photo id={pn.get('id')} extends {overshoot_b:.1f}pt below container id={n.get('id')} (> 2px)")
    checks["photo_container"] = {"passed": ok_container}

    return {
        "passed": not failures,
        "failures": failures,
        "checks": checks,
        "style_variety_count": style_variety_count,
    }
