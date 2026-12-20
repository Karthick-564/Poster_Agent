"""Standalone deterministic Zone Solver spike (no LLM calls, no Stage 2/3 wiring).

Pipeline:
  1. Content inventory (field kinds, char counts, assets with face/quality metadata)
  2. Atomic content groups (identity, speaker_card, facts, about, list, action, art, logo)
  3. group.measure(width) -> {min_h, pref_h, max_h, min_w} from real font metrics
  4. Arrangement tree (stack | row/columns | bleed | overlay) across 6 catalogue families
  5. solve(arrangement, canvas, obstacles) -> zones[] or infeasible(reason) + fallback chain
  6. search_arrangements() -> ranked feasible solutions + infeasibility log
  7. render_wireframe() -> labelled wireframe PNG for review
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from poster_agent.agent_tools import poster_tools as pt
from poster_agent.ingest import Brief, InventoryItem
from poster_agent.spec import AssetKind, Box, CanvasSpec


# Story canvas role size tables: (min_pt, pref_pt, max_pt)
# Seeded from defaults and updated from corpus priors (data/design_priors.json) when present.
STORY_ROLE_SIZES: dict[str, tuple[float, float, float]] = {
    "title": (110.0, 130.0, 150.0),
    "tagline": (40.0, 46.0, 52.0),
    "speaker_name": (40.0, 46.0, 52.0),
    "speaker_role": (26.0, 28.0, 30.0),
    "body": (28.0, 31.0, 34.0),
    "date": (40.0, 46.0, 52.0),
    "label": (22.0, 24.0, 28.0),
}
try:
    from poster_agent.design_priors import role_size_table as _corpus_role_sizes
    _cs = _corpus_role_sizes(1080.0)
    for _rk in ("title", "tagline", "speaker_name", "speaker_role", "body", "date", "label"):
        if _rk in _cs:
            _mn, _pf, _mx = _cs[_rk]
            # Clamp extreme P90 spikes (e.g. giant single-word display) so story solver stays balanced
            STORY_ROLE_SIZES[_rk] = (round(max(18.0, min(_mn, 110.0)), 1), round(max(20.0, min(_pf, 136.0)), 1), round(max(24.0, min(_mx, 165.0)), 1))
except Exception:
    pass


@dataclass
class AssetMeta:
    id: str
    kind: str  # photo | logo | qr | art
    aspect: float = 1.0
    width: int = 0
    height: int = 0
    faces_count: int = 0
    quality_tier: str = "high"  # high | circle_only


@dataclass
class ContentInventory:
    canvas: CanvasSpec
    fields: dict[str, Any]
    char_counts: dict[str, int]
    assets: dict[str, AssetMeta]
    has_speaker_photos: bool
    has_art: bool
    has_qr: bool


@dataclass
class Group:
    id: str
    kind: str  # identity | speaker_card | facts | about | list | action | art | logo
    fields: list[str] = field(default_factory=list)
    assets: list[str] = field(default_factory=list)
    tier: int = 2
    atomic: bool = False
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class MeasureResult:
    min_h: float
    pref_h: float
    max_h: float
    min_w: float
    role_sizes: dict[str, float] = field(default_factory=dict)


@dataclass
class Zone:
    id: str
    group_id: str
    kind: str
    rect: Box
    pattern: str
    anchor: str
    fields: list[str]
    assets: list[str]
    role_sizes: dict[str, float]
    sub_rects: dict[str, Box] = field(default_factory=dict)


@dataclass
class ArrangementNode:
    kind: str  # group | stack | row | bleed | overlay
    group_id: str = ""
    children: list[ArrangementNode] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    align: str = "left"
    gap_pct: float = 0.022
    bleed_edge: str = "bottom"
    contrast_plan: str | None = None


@dataclass
class SolveResult:
    name: str
    family: str
    feasible: bool
    zones: list[Zone] = field(default_factory=list)
    obstacles: dict[str, Box] = field(default_factory=dict)
    infeasible_reason: str | None = None
    fallback_steps: list[str] = field(default_factory=list)
    solve_ms: float = 0.0
    score: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)


# ---- 1 & 2. Inventory & Atomic Groups -----------------------------------------------------------

def build_inventory(
    brief: Brief,
    canvas: CanvasSpec,
    inventory: dict[str, InventoryItem] | None = None,
    *,
    has_art: bool = True,
) -> ContentInventory:
    inv = inventory or {}
    fields: dict[str, Any] = {}
    char_counts: dict[str, int] = {}
    for k, v in brief.model_dump(exclude_none=True, exclude_defaults=True).items():
        if k in ("brand", "format", "style_notes", "meaning_hint", "photo_person"):
            continue
        if v:
            fields[k] = v
            if isinstance(v, str):
                char_counts[k] = len(v)
            elif isinstance(v, list):
                char_counts[k] = sum(len(str(x)) for x in v)

    assets: dict[str, AssetMeta] = {}
    has_speaker_photos = False
    has_qr = False
    for aid, item in inv.items():
        if item.kind in (AssetKind.headshot, AssetKind.photo):
            has_speaker_photos = True
            qtier = "circle_only" if min(item.width, item.height) < 420 else "high"
            asp = round(item.width / max(item.height, 1), 3) if item.width and item.height else 1.0
            assets[aid] = AssetMeta(
                id=aid, kind="photo", aspect=max(0.5, asp),
                width=item.width, height=item.height, faces_count=1, quality_tier=qtier,
            )
        elif item.kind == AssetKind.qr:
            has_qr = True
            assets[aid] = AssetMeta(id=aid, kind="qr", aspect=1.0, width=item.width, height=item.height)
        elif item.kind == AssetKind.logo:
            asp = round(item.width / max(item.height, 1), 3) if item.width and item.height else 1.0
            assets[aid] = AssetMeta(id=aid, kind="logo", aspect=max(0.5, asp), width=item.width, height=item.height)

    # If brief has speakers[] with no explicit photo files, still track speaker_card text
    return ContentInventory(
        canvas=canvas,
        fields=fields,
        char_counts=char_counts,
        assets=assets,
        has_speaker_photos=has_speaker_photos,
        has_art=has_art and not has_speaker_photos,
        has_qr=has_qr,
    )


def build_groups(brief: Brief, ci: ContentInventory) -> list[Group]:
    groups: list[Group] = []

    # Identity (organizer + event_title + tagline)
    id_fields = [f for f in ("organizer", "event_title", "tagline") if f in ci.fields]
    if id_fields:
        groups.append(Group(
            id="identity", kind="identity", fields=id_fields, tier=1, atomic=False,
            payload={f: ci.fields[f] for f in id_fields},
        ))

    # Speaker cards (atomic: photo + name + role in ONE group)
    photo_ids = [aid for aid, am in ci.assets.items() if am.kind == "photo"]
    speakers = list(brief.speakers or [])
    if brief.chief_guest:
        speakers = [brief.chief_guest] + speakers
    if speakers:
        for idx, sp in enumerate(speakers):
            pid = photo_ids[idx] if idx < len(photo_ids) else (photo_ids[0] if photo_ids else None)
            role_txt = getattr(sp, "role", None) or ", ".join(getattr(sp, "lines", None) or [])
            groups.append(Group(
                id=f"speaker_{idx + 1}", kind="speaker_card",
                fields=[f"speaker_{idx + 1}_name", f"speaker_{idx + 1}_role"],
                assets=[pid] if pid else [],
                tier=2, atomic=True,
                payload={"name": sp.name, "role": role_txt},
            ))
    elif photo_ids:
        groups.append(Group(
            id="speaker_1", kind="speaker_card", fields=[], assets=[photo_ids[0]],
            tier=2, atomic=True, payload={"name": "", "role": ""},
        ))

    # About (subtitle)
    if "subtitle" in ci.fields:
        groups.append(Group(
            id="about", kind="about", fields=["subtitle"], tier=3, atomic=False,
            payload={"subtitle": ci.fields["subtitle"]},
        ))

    # List (theme_lines)
    if "theme_lines" in ci.fields:
        groups.append(Group(
            id="list", kind="list", fields=["theme_lines"], tier=3, atomic=False,
            payload={"theme_lines": list(ci.fields["theme_lines"])},
        ))

    # Facts (atomic: date + time + venue)
    fact_fields = [f for f in ("date", "time", "venue") if f in ci.fields]
    if fact_fields:
        groups.append(Group(
            id="facts", kind="facts", fields=fact_fields, tier=2, atomic=True,
            payload={f: ci.fields[f] for f in fact_fields},
        ))

    # Action (cta + contact_lines + extra_lines)
    act_fields = [f for f in ("cta", "contact_lines", "extra_lines") if f in ci.fields]
    if act_fields:
        groups.append(Group(
            id="action", kind="action", fields=act_fields, tier=2, atomic=False,
            payload={f: ci.fields[f] for f in act_fields},
        ))

    # Art group when focal art is expected
    if ci.has_art:
        groups.append(Group(
            id="art", kind="art", fields=[], assets=["generated_art"], tier=1, atomic=True,
            payload={"aspect": 1.0},
        ))

    return groups


# ---- 3. Real Font Metric Measurement ------------------------------------------------------------

def _measure_text_h(text: str, font: str, style: str, size: float, width: float, leading: float = 1.15) -> float:
    if not text or width <= 20.0:
        return 0.0
    lines = pt._measurer.wrap(text, font, style, size, width, 0.0)
    return max(size * leading, len(lines) * size * leading)


def measure_group(group: Group, width: float, canvas: CanvasSpec, *, mode: str = "pref") -> MeasureResult:
    """Measure group {min_h, pref_h, max_h, min_w} using real font metrics."""
    scale = canvas.height / 1920.0
    idx = 0 if mode == "min" else (2 if mode == "max" else 1)

    def _sz(role: str) -> float:
        return round(STORY_ROLE_SIZES[role][idx] * scale, 1)

    if group.kind == "identity":
        t_sz = _sz("title")
        tag_sz = _sz("tagline")
        org_sz = _sz("label")
        title_txt = str(group.payload.get("event_title") or "")
        longest_word = max((w for w in title_txt.split() if w), key=len, default="")
        w_min = pt._measurer.widest([longest_word], "Montserrat", "ExtraBold", STORY_ROLE_SIZES["title"][0] * scale, 0.0) if longest_word else (320.0 * scale)
        h_org = _measure_text_h(str(group.payload.get("organizer") or ""), "Barlow", "Bold", org_sz, width, leading=1.20) + (14 * scale if group.payload.get("organizer") else 0)
        h_tit = _measure_text_h(title_txt, "Montserrat", "ExtraBold", t_sz, width, leading=1.20)
        h_tag = _measure_text_h(str(group.payload.get("tagline") or ""), "Barlow", "Bold", tag_sz, width, leading=1.20) + (16 * scale if group.payload.get("tagline") else 0)
        tot = h_org + h_tit + h_tag + 24.0 * scale
        return MeasureResult(
            min_h=round(tot, 1) if mode == "min" else round(tot, 1),
            pref_h=round(tot, 1),
            max_h=round(tot * 1.15, 1),
            min_w=max(320.0 * scale, w_min),
            role_sizes={"title": t_sz, "tagline": tag_sz, "label": org_sz},
        )

    if group.kind == "speaker_card":
        nsz = _sz("speaker_name")
        rsz = _sz("speaker_role")
        name = str(group.payload.get("name") or "")
        role = str(group.payload.get("role") or "")
        has_photo = bool(group.assets)
        photo_min_h = 190.0 * scale if has_photo else 0.0
        photo_pref_h = 300.0 * scale if has_photo else 0.0
        photo_max_h = 420.0 * scale if has_photo else 0.0
        text_w = max(200.0, width * 0.56) if (has_photo and width >= 540.0 * scale) else width
        h_name = _measure_text_h(name, "Barlow", "Bold", nsz, text_w, leading=1.12)
        h_role = _measure_text_h(role, "Barlow", "Regular", rsz, text_w, leading=1.2) + (12 * scale if role else 0)
        text_h = h_name + h_role + 18.0 * scale
        if has_photo and width >= 540.0 * scale:
            # Side-by-side photo + text
            return MeasureResult(
                min_h=round(max(photo_min_h, text_h), 1),
                pref_h=round(max(photo_pref_h, text_h), 1),
                max_h=round(max(photo_max_h, text_h), 1),
                min_w=360.0 * scale,
                role_sizes={"speaker_name": nsz, "speaker_role": rsz},
            )
        return MeasureResult(
            min_h=round(photo_min_h + text_h, 1),
            pref_h=round(photo_pref_h + text_h, 1),
            max_h=round(photo_max_h + text_h, 1),
            min_w=260.0 * scale,
            role_sizes={"speaker_name": nsz, "speaker_role": rsz},
        )

    if group.kind == "about":
        bsz = _sz("body")
        sub = str(group.payload.get("subtitle") or "")
        h = _measure_text_h(sub, "Barlow", "Regular", bsz, width, leading=1.22) + 14.0 * scale
        return MeasureResult(
            min_h=round(h, 1),
            pref_h=round(h, 1),
            max_h=round(h * 1.12, 1),
            min_w=320.0 * scale,
            role_sizes={"body": bsz},
        )

    if group.kind == "list":
        bsz = _sz("body")
        items = [str(x) for x in (group.payload.get("theme_lines") or [])]
        tw = max(180.0, width - 52.0 * scale)
        h = sum(_measure_text_h(it, "Barlow", "Regular", bsz, tw, leading=1.22) + 18.0 * scale for it in items) + 16.0 * scale
        return MeasureResult(
            min_h=round(h, 1), pref_h=round(h, 1), max_h=round(h * 1.15, 1),
            min_w=340.0 * scale, role_sizes={"body": bsz},
        )

    if group.kind == "facts":
        dsz = _sz("date")
        bsz = _sz("body")
        dt = " | ".join(x for x in (str(group.payload.get("date") or ""), str(group.payload.get("time") or "")) if x)
        vn = str(group.payload.get("venue") or "")
        h_dt = _measure_text_h(dt, "Barlow", "Bold", dsz, width, leading=1.15) if dt else 0.0
        h_vn = (_measure_text_h(vn, "Barlow", "Regular", bsz, width, leading=1.18) + 10.0 * scale) if vn else 0.0
        tot = h_dt + h_vn + 24.0 * scale
        return MeasureResult(
            min_h=round(max(tot, 138.0 * scale), 1), pref_h=round(max(tot * 1.15, 158.0 * scale), 1), max_h=round(max(tot * 1.25, 180.0 * scale), 1),
            min_w=300.0 * scale, role_sizes={"date": dsz, "body": bsz},
        )

    if group.kind == "action":
        bsz = _sz("body")
        lsz = _sz("label")
        lines = []
        if group.payload.get("cta"):
            lines.append(str(group.payload["cta"]))
        for cl in (group.payload.get("contact_lines") or []):
            lines.append(str(cl))
        for el in (group.payload.get("extra_lines") or []):
            lines.append(str(el))
        h = sum(_measure_text_h(ln, "Barlow", "Bold", bsz, width, leading=1.18) + 12.0 * scale for ln in lines) + 16.0 * scale
        return MeasureResult(
            min_h=round(h * 0.84, 1), pref_h=round(h, 1), max_h=round(h * 1.15, 1),
            min_w=280.0 * scale, role_sizes={"body": bsz, "label": lsz},
        )

    if group.kind == "art":
        return MeasureResult(
            min_h=round(canvas.height * 0.24, 1),
            pref_h=round(canvas.height * 0.36, 1),
            max_h=round(canvas.height * 0.48, 1),
            min_w=round(canvas.width * 0.30, 1),
        )

    return MeasureResult(min_h=40.0, pref_h=60.0, max_h=80.0, min_w=120.0)


# ---- 4 & 5. Arrangement Catalogue & Solver ------------------------------------------------------

def _obstacles_for(
    canvas: CanvasSpec,
    ci: ContentInventory,
    subject_box: dict[str, Any] | list[float] | None = None,
) -> dict[str, Box]:
    safe = canvas.safe_box
    obs: dict[str, Box] = {
        "logo": Box(x=safe.x, y=safe.y, w=round(canvas.width * 0.42, 1), h=round(canvas.height * 0.105, 1)),
    }
    if ci.has_qr:
        qr_sz = round(148.0 * (canvas.height / 1920.0), 1)
        obs["qr"] = Box(x=safe.right - qr_sz, y=safe.bottom - qr_sz, w=qr_sz, h=qr_sz)
    if isinstance(subject_box, (list, tuple)) and len(subject_box) == 4:
        sx, sy, sw, sh = [float(v) for v in subject_box]
        if sw > 10 and sh > 10:
            obs["subject"] = Box(x=round(sx, 1), y=round(sy, 1), w=round(sw, 1), h=round(sh, 1))
    elif isinstance(subject_box, dict) and all(k in subject_box for k in ("x", "y", "w", "h")):
        sx, sy, sw, sh = float(subject_box["x"]), float(subject_box["y"]), float(subject_box["w"]), float(subject_box["h"])
        if sw > 10 and sh > 10:
            obs["subject"] = Box(x=round(sx, 1), y=round(sy, 1), w=round(sw, 1), h=round(sh, 1))
    return obs


def _build_arrangements(groups: list[Group], ci: ContentInventory) -> list[tuple[str, str, ArrangementNode]]:
    gmap = {g.id: g for g in groups}
    sp_ids = [g.id for g in groups if g.kind == "speaker_card"]
    mid_ids = [g.id for g in groups if g.kind in ("about", "list")]
    bot_ids = [g.id for g in groups if g.kind in ("facts", "action")]
    out: list[tuple[str, str, ArrangementNode]] = []

    def _sp_node(align: str) -> ArrangementNode | None:
        if not sp_ids:
            return None
        if len(sp_ids) == 1:
            return ArrangementNode(kind="group", group_id=sp_ids[0], align=align)
        return ArrangementNode(
            kind="row",
            children=[ArrangementNode(kind="group", group_id=s, align=align) for s in sp_ids],
            weights=[1.0] * len(sp_ids),
            align=align,
        )

    # 1. Stack (left & center)
    for align in ("left", "center"):
        kids: list[ArrangementNode] = []
        if "identity" in gmap:
            kids.append(ArrangementNode(kind="group", group_id="identity", align=align))
        if "art" in gmap:
            kids.append(ArrangementNode(kind="group", group_id="art", align=align))
        spn = _sp_node(align)
        if spn:
            kids.append(spn)
        for mid in mid_ids:
            kids.append(ArrangementNode(kind="group", group_id=mid, align=align))
        for bid in bot_ids:
            kids.append(ArrangementNode(kind="group", group_id=bid, align=align))
        out.append((f"stack_{align}", "stack", ArrangementNode(kind="stack", children=kids, align=align)))

    # 2. Two-column (for mid content or 2 speakers)
    if len(mid_ids) >= 2 or len(sp_ids) >= 2:
        kids = []
        if "identity" in gmap:
            kids.append(ArrangementNode(kind="group", group_id="identity", align="left"))
        spn = _sp_node("left")
        if spn:
            kids.append(spn)
        if len(mid_ids) >= 2:
            kids.append(ArrangementNode(
                kind="row",
                children=[ArrangementNode(kind="group", group_id=m, align="left") for m in mid_ids[:2]],
                weights=[0.5, 0.5], align="left",
            ))
            for m in mid_ids[2:]:
                kids.append(ArrangementNode(kind="group", group_id=m, align="left"))
        else:
            for m in mid_ids:
                kids.append(ArrangementNode(kind="group", group_id=m, align="left"))
        if len(bot_ids) >= 2:
            kids.append(ArrangementNode(
                kind="row",
                children=[ArrangementNode(kind="group", group_id=b, align="left") for b in bot_ids[:2]],
                weights=[0.55, 0.45], align="left",
            ))
        else:
            for b in bot_ids:
                kids.append(ArrangementNode(kind="group", group_id=b, align="left"))
        out.append(("two_column", "two_column", ArrangementNode(kind="stack", children=kids, align="left")))

    # 3. Bleed corners (speakers/art anchored at bottom, text stacked above)
    if sp_ids or "art" in gmap:
        kids = []
        if "identity" in gmap:
            kids.append(ArrangementNode(kind="group", group_id="identity", align="center"))
        for m in mid_ids:
            kids.append(ArrangementNode(kind="group", group_id=m, align="center"))
        for b in bot_ids:
            kids.append(ArrangementNode(kind="group", group_id=b, align="center"))
        bleed_target = _sp_node("center") if sp_ids else ArrangementNode(kind="group", group_id="art", align="center")
        kids.append(ArrangementNode(kind="bleed", children=[bleed_target], bleed_edge="bottom", align="center"))
        out.append(("bleed_corners", "bleed_corners", ArrangementNode(kind="stack", children=kids, align="center")))

    # 4. Split 40/60 (hero/art/speaker left or right, text column on the other side)
    hero_node = ArrangementNode(kind="group", group_id="art", align="left") if "art" in gmap else _sp_node("left")
    if hero_node is not None:
        text_kids = [ArrangementNode(kind="group", group_id=gid, align="left") for gid in (["identity"] + mid_ids + bot_ids) if gid in gmap]
        text_col = ArrangementNode(kind="stack", children=text_kids, align="left")
        for side in ("left", "right"):
            row_kids = [hero_node, text_col] if side == "left" else [text_col, hero_node]
            wts = [0.40, 0.60] if side == "left" else [0.60, 0.40]
            out.append((f"split_40_60_hero_{side}", "split_40_60", ArrangementNode(kind="row", children=row_kids, weights=wts, align="left")))

    # 5. Banded (identity top, hero/speaker band middle, facts/action footer)
    kids = []
    if "identity" in gmap:
        kids.append(ArrangementNode(kind="group", group_id="identity", align="left"))
    if "art" in gmap:
        kids.append(ArrangementNode(kind="group", group_id="art", align="center"))
    spn = _sp_node("left")
    if spn:
        kids.append(spn)
    for m in mid_ids:
        kids.append(ArrangementNode(kind="group", group_id=m, align="left"))
    for b in bot_ids:
        kids.append(ArrangementNode(kind="group", group_id=b, align="left"))
    out.append(("banded", "banded", ArrangementNode(kind="stack", children=kids, align="left", gap_pct=0.026)))

    # 6. Offset (identity left, hero right, facts left)
    if "identity" in gmap and (sp_ids or "art" in gmap):
        top_hero = ArrangementNode(kind="group", group_id="art", align="right") if "art" in gmap else _sp_node("right")
        kids = [
            ArrangementNode(kind="row", children=[ArrangementNode(kind="group", group_id="identity", align="left"), top_hero], weights=[0.56, 0.44], align="left"),
        ]
        for m in mid_ids:
            kids.append(ArrangementNode(kind="group", group_id=m, align="left"))
        for b in bot_ids:
            kids.append(ArrangementNode(kind="group", group_id=b, align="left"))
        out.append(("offset", "offset", ArrangementNode(kind="stack", children=kids, align="left")))

    # 7. Sample-inspired: Top cards + bottom art (Koffee & Konversations)
    if "art" in gmap or sp_ids:
        kids = []
        if "identity" in gmap:
            kids.append(ArrangementNode(kind="group", group_id="identity", align="center"))
        if len(mid_ids) >= 2:
            kids.append(ArrangementNode(
                kind="row",
                children=[ArrangementNode(kind="group", group_id=m, align="left") for m in mid_ids[:2]],
                weights=[0.5, 0.5], align="left",
            ))
            for m in mid_ids[2:]:
                kids.append(ArrangementNode(kind="group", group_id=m, align="left"))
        else:
            for m in mid_ids:
                kids.append(ArrangementNode(kind="group", group_id=m, align="center"))
        for b in bot_ids:
            kids.append(ArrangementNode(kind="group", group_id=b, align="center"))
        bottom_hero = _sp_node("center") if sp_ids else ArrangementNode(kind="group", group_id="art", align="center")
        kids.append(ArrangementNode(kind="bleed", children=[bottom_hero], bleed_edge="bottom", align="center"))
        out.append(("top_cards_bottom_art", "top_cards_bottom_art", ArrangementNode(kind="stack", children=kids, align="center")))

    # 7b. Sample-inspired: Top art + bottom text (art first at top, all text in calm bottom half)
    if "art" in gmap and not sp_ids:
        kids = [ArrangementNode(kind="group", group_id="art", align="center")]
        if "identity" in gmap:
            kids.append(ArrangementNode(kind="group", group_id="identity", align="center"))
        for m in mid_ids:
            kids.append(ArrangementNode(kind="group", group_id=m, align="center"))
        for b in bot_ids:
            kids.append(ArrangementNode(kind="group", group_id=b, align="center"))
        out.append(("art_top_text_bottom", "art_top_text_bottom", ArrangementNode(kind="stack", children=kids, align="center", gap_pct=0.020)))

    # 7c. Identity + art + text
    if "art" in gmap and not sp_ids:
        kids = []
        if "identity" in gmap:
            kids.append(ArrangementNode(kind="group", group_id="identity", align="center"))
        kids.append(ArrangementNode(kind="group", group_id="art", align="center"))
        for m in mid_ids:
            kids.append(ArrangementNode(kind="group", group_id=m, align="center"))
        for b in bot_ids:
            kids.append(ArrangementNode(kind="group", group_id=b, align="center"))
        out.append(("top_art_bottom_type", "top_art_bottom_type", ArrangementNode(kind="stack", children=kids, align="center", gap_pct=0.028)))

    # 8. Sample-inspired: Left overlay column (Foundation of Audio Production)
    if "art" in gmap and not sp_ids:
        left_kids = [ArrangementNode(kind="group", group_id=gid, align="left") for gid in (["identity"] + mid_ids + bot_ids) if gid in gmap]
        left_col = ArrangementNode(kind="stack", children=left_kids, align="left")
        right_art = ArrangementNode(kind="group", group_id="art", align="right")
        out.append(("left_overlay_column", "left_overlay_column", ArrangementNode(kind="row", children=[left_col, right_art], weights=[0.50, 0.50], align="left")))

    # 9. Sample-inspired: Framed inner card (Expert Talk Session)
    kids = []
    if "identity" in gmap:
        kids.append(ArrangementNode(kind="group", group_id="identity", align="center"))
    spn = _sp_node("center")
    if spn:
        kids.append(spn)
    for m in mid_ids:
        kids.append(ArrangementNode(kind="group", group_id=m, align="center"))
    if "art" in gmap and not sp_ids:
        kids.append(ArrangementNode(kind="group", group_id="art", align="center"))
    for b in bot_ids:
        kids.append(ArrangementNode(kind="group", group_id=b, align="center"))
    out.append(("framed_inner_card", "framed_inner_card", ArrangementNode(kind="stack", children=kids, align="center", gap_pct=0.024)))

    # 10. Sample-inspired: Bottom bleed fade (Swagatham)
    if "art" in gmap or sp_ids:
        kids = []
        if "identity" in gmap:
            kids.append(ArrangementNode(kind="group", group_id="identity", align="center"))
        for b in bot_ids:
            kids.append(ArrangementNode(kind="group", group_id=b, align="center"))
        for m in mid_ids:
            kids.append(ArrangementNode(kind="group", group_id=m, align="center"))
        bleed_target = _sp_node("center") if sp_ids else ArrangementNode(kind="group", group_id="art", align="center")
        kids.append(ArrangementNode(kind="bleed", children=[bleed_target], bleed_edge="bottom", align="center"))
        out.append(("bottom_bleed_fade", "bottom_bleed_fade", ArrangementNode(kind="stack", children=kids, align="center")))

    return out


def _pattern_for(group: Group, rect: Box) -> str:
    if group.kind == "identity":
        return "eyebrow + title_two_tone + tagline"
    if group.kind == "speaker_card":
        return "speaker_card_row" if rect.w >= 540.0 else "speaker_card_stack"
    if group.kind == "facts":
        return "date_strip"
    if group.kind == "list":
        return "list_with_markers"
    if group.kind == "action":
        return "action_bar"
    if group.kind == "about":
        return "description_column"
    return group.kind


def _speaker_subrects(group: Group, rect: Box, canvas: CanvasSpec) -> dict[str, Box]:
    if not group.assets:
        return {"text_rect": rect}
    pad = 12.0 * (canvas.height / 1920.0)
    if rect.w >= 520.0 * (canvas.width / 1080.0):
        pw = min(rect.w * 0.40, rect.h * 0.92)
        photo_r = Box(x=rect.x, y=rect.y, w=round(pw, 1), h=round(min(rect.h, pw * 1.1), 1))
        text_r = Box(x=round(rect.x + pw + pad, 1), y=rect.y, w=round(max(120.0, rect.w - pw - pad), 1), h=rect.h)
        return {"photo_rect": photo_r, "text_rect": text_r}
    ph = round(min(rect.h * 0.62, rect.w * 0.78), 1)
    photo_r = Box(x=round(rect.x + (rect.w - ph) * 0.5, 1), y=rect.y, w=ph, h=ph)
    text_r = Box(x=rect.x, y=round(rect.y + ph + pad * 0.7, 1), w=rect.w, h=round(max(40.0, rect.h - ph - pad * 0.7), 1))
    return {"photo_rect": photo_r, "text_rect": text_r}


def solve(
    name: str,
    family: str,
    arrangement: ArrangementNode,
    groups: dict[str, Group],
    canvas: CanvasSpec,
    obstacles: dict[str, Box],
) -> SolveResult:
    """Solve arrangement into non-overlapping Zones or return infeasible(reason) with fallback chain."""
    t0 = time.monotonic()
    safe = canvas.safe_box
    logo_box = obstacles.get("logo")
    y_start = (logo_box.bottom + 18.0) if logo_box else safe.y
    qr_box = obstacles.get("qr")
    y_end = safe.bottom
    avail_box = Box(x=safe.x, y=round(y_start, 1), w=safe.w, h=round(y_end - y_start, 1))
    max_gap_cap = round(canvas.height * 0.08, 1)

    fallback_steps: list[str] = []

    def _try_solve(node: ArrangementNode, box: Box, size_mode: str, gap_scale: float, shrink_hero: bool) -> tuple[list[Zone], str | None]:
        if node.kind == "group":
            g = groups[node.group_id]
            eff_w = min(box.w, round(canvas.width * 0.60, 1)) if g.kind == "about" else box.w
            eff_x = box.x + (box.w - eff_w) * 0.5 if (g.kind == "about" and node.align == "center" and eff_w < box.w) else box.x
            m = measure_group(g, eff_w, canvas, mode=size_mode)
            if eff_w < m.min_w - 4.0:
                return [], f"{g.id} width {eff_w:.0f}pt < min_w {m.min_w:.0f}pt"
            need_h = m.min_h if (size_mode == "min" or (shrink_hero and g.kind in ("art", "speaker_card"))) else m.pref_h
            if need_h > box.h + 2.0:
                return [], f"{g.id} needs {need_h:.0f}pt > available {box.h:.0f}pt"
            h_final = min(box.h, m.max_h if not shrink_hero else m.min_h)
            rect = Box(x=round(eff_x, 1), y=round(box.y, 1), w=round(eff_w, 1), h=round(h_final, 1))
            subs = _speaker_subrects(g, rect, canvas) if g.kind == "speaker_card" else {}
            return [Zone(
                id=f"zone_{g.id}", group_id=g.id, kind=g.kind, rect=rect,
                pattern=_pattern_for(g, rect), anchor=node.align,
                fields=list(g.fields), assets=list(g.assets),
                role_sizes=m.role_sizes, sub_rects=subs,
            )], None

        if node.kind == "bleed":
            if not node.children:
                return [], None
            return _try_solve(node.children[0], box, size_mode, gap_scale, shrink_hero)

        if node.kind == "row":
            gutter = 24.0 * (canvas.width / 1080.0)
            tot_w = box.w - gutter * max(0, len(node.children) - 1)
            wts = node.weights if len(node.weights) == len(node.children) else [1.0 / len(node.children)] * len(node.children)
            w_sum = sum(wts) or 1.0
            cx = box.x
            all_z: list[Zone] = []
            for ch, wt in zip(node.children, wts):
                cw = tot_w * (wt / w_sum)
                cz, err = _try_solve(ch, Box(x=cx, y=box.y, w=cw, h=box.h), size_mode, gap_scale, shrink_hero)
                if err:
                    return [], err
                all_z.extend(cz)
                cx += cw + gutter
            return all_z, None

        if node.kind == "stack":
            kids = node.children
            base_gap = min(max_gap_cap, max((34.0 if gap_scale < 1.0 else 54.0) * (canvas.height / 1920.0), canvas.height * node.gap_pct * gap_scale))
            # Measure min and pref heights of each child
            child_bounds: list[tuple[float, float, float, str]] = []  # (min_h, pref_h, max_h, kind)
            for ch in kids:
                if ch.kind == "group":
                    g = groups[ch.group_id]
                    eff_w = min(box.w, round(canvas.width * 0.60, 1)) if g.kind == "about" else box.w
                    m = measure_group(g, eff_w, canvas, mode=size_mode)
                    if eff_w < m.min_w - 4.0:
                        return [], f"{g.id} width {eff_w:.0f}pt < min_w {m.min_w:.0f}pt"
                    need_ch = m.min_h if (size_mode == "min" or (shrink_hero and g.kind in ("art", "speaker_card"))) else m.pref_h
                    child_bounds.append((m.min_h, need_ch, m.max_h, g.kind))
                elif ch.kind == "row":
                    gutter = 24.0 * (canvas.width / 1080.0)
                    tot_w = box.w - gutter * max(0, len(ch.children) - 1)
                    wts = ch.weights if len(ch.weights) == len(ch.children) else [1.0] * len(ch.children)
                    w_sum = sum(wts) or 1.0
                    rm_min, rm_pref, rm_max = 0.0, 0.0, 0.0
                    for rc, wt in zip(ch.children, wts):
                        cw = tot_w * (wt / w_sum)
                        if rc.kind == "group":
                            gm = measure_group(groups[rc.group_id], cw, canvas, mode=size_mode)
                            if cw < gm.min_w - 4.0:
                                return [], f"{rc.group_id} width {cw:.0f}pt < min_w {gm.min_w:.0f}pt"
                            rm_min = max(rm_min, gm.min_h)
                            rm_pref = max(rm_pref, gm.pref_h)
                            rm_max = max(rm_max, gm.max_h)
                        else:
                            rm_min = max(rm_min, 240.0)
                            rm_pref = max(rm_pref, 340.0)
                            rm_max = max(rm_max, 460.0)
                    child_bounds.append((rm_min, rm_pref, rm_max, "row"))
                elif ch.kind == "bleed":
                    gm = measure_group(groups[ch.children[0].children[0].group_id] if ch.children[0].kind == "row" else groups[ch.children[0].group_id], box.w, canvas, mode=size_mode) if ch.children else MeasureResult(180, 260, 360, 200)
                    child_bounds.append((gm.min_h, gm.min_h if shrink_hero else gm.pref_h, gm.max_h, "art"))
                else:
                    child_bounds.append((120.0, 180.0, 240.0, "other"))

            n_gaps = max(0, len(kids) - 1)
            min_total = sum(b[0] for b in child_bounds) + n_gaps * base_gap
            if min_total > box.h + 2.0:
                return [], f"stack min_h {min_total:.0f}pt > available {box.h:.0f}pt"

            # Allocate minimums first, then slack: hero/art/speaker > title/identity > gaps (cap 8%)
            alloc = [b[0] for b in child_bounds]
            slack = box.h - min_total
            # Pass 1: hero/art/speaker up to pref_h (or max_h / subject_box bottom when art is at top)
            subj_obs = obstacles.get("subject")
            for idx_c, (mn, pf, mx, knd) in enumerate(child_bounds):
                if slack <= 0:
                    break
                if knd in ("art", "speaker_card"):
                    target_h = mn if shrink_hero else mx
                    if knd == "art" and idx_c == 0 and subj_obs is not None and not shrink_hero:
                        target_h = max(target_h, min(canvas.height * 0.45, subj_obs.bottom - box.y))
                    add = min(slack, max(0.0, target_h - alloc[idx_c]))
                    alloc[idx_c] += add
                    slack -= add
            # Pass 2: identity & other blocks up to pref_h
            for idx_c, (mn, pf, mx, knd) in enumerate(child_bounds):
                if slack <= 0:
                    break
                add = min(slack, max(0.0, pf - alloc[idx_c]))
                alloc[idx_c] += add
                slack -= add
            # Pass 3: expand between-group gaps (capped at 8% canvas height)
            gap_eff = base_gap
            if slack > 0 and n_gaps > 0:
                extra_gap = min(max_gap_cap - base_gap, slack / n_gaps)
                gap_eff += max(0.0, extra_gap)
                slack -= max(0.0, extra_gap) * n_gaps

            cy = box.y
            all_z = []
            for ch, ah in zip(kids, alloc):
                cbox = Box(x=box.x, y=round(cy, 1), w=box.w, h=round(ah, 1))
                # Avoid QR at bottom-right if overlapping
                if qr_box and cbox.intersection_area(qr_box) > 0 and ch.kind == "group" and groups[ch.group_id].kind in ("facts", "action"):
                    cbox = Box(x=cbox.x, y=cbox.y, w=round(max(220.0, qr_box.x - 16.0 - cbox.x), 1), h=cbox.h)
                cz, err = _try_solve(ch, cbox, size_mode, gap_scale, shrink_hero)
                if err:
                    return [], err
                all_z.extend(cz)
                cy += ah + gap_eff
            return all_z, None

        return [], f"unsupported node {node.kind}"

    # Fallback chain: pref -> shrink hero -> gaps to 60% -> role minimums -> infeasible
    attempts = [
        ("pref", 1.0, False, None),
        ("pref", 1.0, True, "shrink_hero"),
        ("pref", 0.6, True, "gaps_to_60pct"),
        ("min", 0.6, True, "role_minimums"),
    ]
    last_err = ""
    for sz_m, g_sc, sh_h, fb_label in attempts:
        if fb_label:
            fallback_steps.append(fb_label)
        zones, err = _try_solve(arrangement, avail_box, sz_m, g_sc, sh_h)
        if not err and zones:
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            return SolveResult(
                name=name, family=family, feasible=True, zones=zones, obstacles=obstacles,
                fallback_steps=fallback_steps, solve_ms=ms,
            )
        last_err = err or "empty"

    ms = round((time.monotonic() - t0) * 1000.0, 2)
    return SolveResult(
        name=name, family=family, feasible=False, obstacles=obstacles,
        infeasible_reason=f"text too long for this canvas ({last_err})",
        fallback_steps=fallback_steps, solve_ms=ms,
    )


# ---- 6 & 7. Search & Score ---------------------------------------------------------------------

def _score_solution(res: SolveResult, canvas: CanvasSpec, recent_families: list[str] | None = None) -> tuple[float, dict[str, float]]:
    if not res.feasible or not res.zones:
        return 0.0, {}
    canvas_area = canvas.width * canvas.height
    hero_area = sum(z.rect.w * z.rect.h for z in res.zones if z.kind in ("art", "speaker_card"))
    hero_share = hero_area / canvas_area
    # Ideal hero share 0.14..0.42
    s_hero = max(0.0, 1.0 - abs(hero_share - 0.28) / 0.28)

    # Balance: left vs right center of mass
    cx_weighted = sum((z.rect.x + z.rect.w * 0.5) * (z.rect.w * z.rect.h) for z in res.zones)
    tot_a = sum(z.rect.w * z.rect.h for z in res.zones) or 1.0
    cx_norm = (cx_weighted / tot_a) / canvas.width
    s_balance = max(0.0, 1.0 - abs(cx_norm - 0.5) * 2.5)

    # Alignment axes count
    axes = len({round(z.rect.x / 24.0) for z in res.zones})
    s_axes = 1.0 if axes <= 2 else max(0.2, 1.0 - (axes - 2) * 0.25)

    # Empty band <= 12%
    sorted_z = sorted(res.zones, key=lambda z: z.rect.y)
    max_band = 0.0
    for a, b in zip(sorted_z, sorted_z[1:]):
        gap = b.rect.y - a.rect.bottom
        if gap > max_band:
            max_band = gap
    band_frac = max_band / canvas.height
    s_band = 1.0 if band_frac <= 0.12 else max(0.0, 1.0 - (band_frac - 0.12) * 6.0)

    # Reading order: identity before about/list before facts/action
    order_map = {z.kind: z.rect.y for z in sorted_z}
    ok_order = True
    if "identity" in order_map and "facts" in order_map and order_map["identity"] > order_map["facts"]:
        ok_order = False
    s_order = 1.0 if ok_order else 0.2

    # Fallback penalty, recent layout penalty, & subject_box overlap penalty
    fb_pen = 0.10 * len(res.fallback_steps)
    rec_pen = 0.15 if (recent_families and res.family in recent_families) else 0.0
    subj_pen = 0.0
    subj_box = res.obstacles.get("subject")
    if subj_box is not None:
        subj_area = max(1.0, subj_box.w * subj_box.h)
        ov_area = 0.0
        for z in res.zones:
            if z.kind == "art":
                continue
            ix0 = max(z.rect.x, subj_box.x)
            iy0 = max(z.rect.y, subj_box.y)
            ix1 = min(z.rect.right, subj_box.right)
            iy1 = min(z.rect.bottom, subj_box.bottom)
            if ix1 > ix0 and iy1 > iy0:
                ov_area += (ix1 - ix0) * (iy1 - iy0)
        subj_pen = min(1.20, 2.5 * ov_area / subj_area)

    total = round(max(0.0, 0.22 * s_hero + 0.18 * s_balance + 0.20 * s_axes + 0.20 * s_band + 0.20 * s_order - fb_pen - rec_pen - subj_pen), 3)
    bd = {
        "hero_share": round(hero_share, 3),
        "s_balance": round(s_balance, 2),
        "s_axes": round(s_axes, 2),
        "max_band_pct": round(band_frac * 100, 1),
        "fallback_penalty": round(fb_pen, 2),
        "subject_penalty": round(subj_pen, 2),
    }
    return total, bd


def search_arrangements(
    brief: Brief,
    canvas: CanvasSpec,
    inventory: dict[str, InventoryItem] | None = None,
    *,
    has_art: bool = True,
    recent_families: list[str] | None = None,
    subject_box: dict[str, Any] | list[float] | None = None,
    genre: str | None = None,
) -> tuple[list[SolveResult], list[SolveResult]]:
    """Enumerate arrangement variants, solve each, return (ranked_feasible, infeasible)."""
    ci = build_inventory(brief, canvas, inventory, has_art=has_art)
    groups = build_groups(brief, ci)
    gmap = {g.id: g for g in groups}
    obstacles = _obstacles_for(canvas, ci, subject_box=subject_box)
    variants = _build_arrangements(groups, ci)

    # Corpus composition prior bonus (maps solver family -> corpus composition class)
    comp_w: dict[str, float] = {}
    if genre:
        try:
            from poster_agent.design_priors import composition_weights
            comp_w = composition_weights(genre)
        except Exception:
            comp_w = {}
    _fam_to_cls = {
        "two_column": "split",
        "split_left": "split",
        "split_right": "split",
        "stack_left": "stack",
        "stack_center": "centred",
        "top_art_stack": "banded",
        "bottom_bleed": "bleed",
        "editorial_offset": "offset",
    }

    feasible: list[SolveResult] = []
    infeasible: list[SolveResult] = []
    for name, family, arr in variants:
        res = solve(name, family, arr, gmap, canvas, obstacles)
        if res.feasible:
            res.score, res.score_breakdown = _score_solution(res, canvas, recent_families=recent_families)
            cls_key = _fam_to_cls.get(family, family)
            prior_bonus = round(0.18 * float(comp_w.get(cls_key, 0.0)), 3)
            if prior_bonus > 0:
                res.score = round(res.score + prior_bonus, 3)
                res.score_breakdown["corpus_prior_bonus"] = prior_bonus
            feasible.append(res)
        else:
            infeasible.append(res)

    feasible.sort(key=lambda r: (-r.score, len(r.fallback_steps), r.solve_ms))
    return feasible, infeasible


# ---- Wireframe Renderer -------------------------------------------------------------------------

KIND_COLORS: dict[str, tuple[int, int, int]] = {
    "identity": (30, 64, 175),
    "speaker_card": (15, 118, 110),
    "about": (109, 40, 217),
    "list": (180, 83, 9),
    "facts": (190, 24, 93),
    "action": (21, 128, 61),
    "art": (202, 138, 4),
}


def render_wireframe(res: SolveResult, canvas: CanvasSpec, out_path: Path, *, title: str = "") -> Path:
    """Render a labelled wireframe PNG of a SolveResult."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sc = 0.5
    W, H = int(canvas.width * sc), int(canvas.height * sc)
    im = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default()

    # Safe box
    sb = canvas.safe_box
    draw.rectangle([sb.x * sc, sb.y * sc, sb.right * sc, sb.bottom * sc], outline=(148, 163, 184), width=1)

    # Obstacles
    for oname, ob in res.obstacles.items():
        draw.rectangle([ob.x * sc, ob.y * sc, ob.right * sc, ob.bottom * sc], fill=(226, 232, 240), outline=(100, 116, 139), width=2)
        draw.text((ob.x * sc + 6, ob.y * sc + 6), f"OBSTACLE: {oname.upper()}", fill=(51, 65, 85), font=font)

    # Zones
    for z in res.zones:
        col = KIND_COLORS.get(z.kind, (30, 41, 59))
        r = z.rect
        x0, y0, x1, y1 = r.x * sc, r.y * sc, r.right * sc, r.bottom * sc
        fill_col = tuple(min(255, int(c * 0.14 + 255 * 0.86)) for c in col)
        draw.rectangle([x0, y0, x1, y1], fill=fill_col, outline=col, width=2)
        sz_txt = ", ".join(f"{k}:{v:.0f}" for k, v in z.role_sizes.items())
        lbl = f"{z.id} [{z.pattern}]\nfields={','.join(z.fields) or 'art'}"
        if sz_txt:
            lbl += f"\n{sz_txt}"
        draw.text((x0 + 6, y0 + 6), lbl, fill=col, font=font)
        for sname, sr in z.sub_rects.items():
            sx0, sy0, sx1, sy1 = sr.x * sc, sr.y * sc, sr.right * sc, sr.bottom * sc
            draw.rectangle([sx0, sy0, sx1, sy1], outline=col, width=1)
            draw.text((sx0 + 4, sy1 - 14), sname, fill=col, font=font)

    # Header summary banner
    hdr = f"{title} | {res.name} | score={res.score:.3f} | {res.solve_ms:.2f}ms"
    if res.fallback_steps:
        hdr += f" | fb={'>'.join(res.fallback_steps)}"
    draw.rectangle([0, H - 24, W, H], fill=(15, 23, 42))
    draw.text((8, H - 18), hdr[:92], fill=(255, 255, 255), font=font)

    im.save(out_path)
    return out_path
