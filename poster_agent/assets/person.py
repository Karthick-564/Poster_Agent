"""Reframe a supplied photo of a person (head, head and shoulders, half body) by CROPPING it. The photo is never generated or altered by a
model: the pixels inside the crop are the original pixels; only the framing changes (guardrail 4).

How the head is found (reported in `Framing.method`):
- `yunet`: OpenCV's YuNet face detector, when its ONNX file is at data/models/face_detection_yunet_2023mar.onnx (download once from
  opencv_zoo; the largest face is used).
- `silhouette`: without that file, from the person's matte (rembg, local): the head is the first bulge below the top of the silhouette,
  before the neck narrows and the shoulders widen. Works for a single person; a group photo needs YuNet.
- `none`: nothing usable was found: the photo is returned centred and uncropped and `Framing.note` says so.

The result says what was actually possible: `limited` is True when the photo does not extend as far as the preset asks (for example a tight
headshot cannot become head-and-shoulders), because a crop can never add pixels that are not in the photo."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from poster_agent.spec.brand import ROOT

YUNET = ROOT / "data" / "models" / "face_detection_yunet_2023mar.onnx"

# preset: (crop width in head-widths, headroom above the head in head-heights, space below the head in head-heights, default aspect w/h)
PRESETS: dict[str, tuple[float, float, float, float]] = {
    "face": (1.62, 0.13, 0.2, 1.0),  # just the face (hair to chin, a little neck room), square: made for a circle
    "head": (1.9, 0.25, 0.25, 1.0),
    "head_and_shoulders": (2.9, 0.22, 1.05, 0.8),
    "half_body": (4.0, 0.2, 2.6, 0.75),
}


@dataclass
class Head:
    x: float
    y: float
    w: float
    h: float


@dataclass
class Framing:
    box: tuple[int, int, int, int]  # left, top, right, bottom of the crop in the source photo
    method: str
    limited: bool
    note: str
    head: Head | None = None


def head_from_mask(mask: np.ndarray) -> Head | None:
    """The head of the single person in a boolean matte, from the width profile of the silhouette: it widens to the head, narrows at the
    neck, widens again at the shoulders. A silhouette with no neck (a tight headshot) is returned whole."""
    rows = np.where(mask.any(axis=1))[0]
    if len(rows) < 8:
        return None
    top, bottom = int(rows[0]), int(rows[-1])
    height = bottom - top + 1
    width = np.array([mask[r].sum() for r in range(top, bottom + 1)], dtype=float)
    k = max(height // 50, 1)
    sm = np.convolve(width, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    limit = max(int(0.6 * height), 4)  # the head is within the upper 60% of the person
    neck, peak_val, peak_r = None, 0.0, 0
    for r in range(limit):  # walk down from the top: widest so far = the head; the first clear narrowing after it = the neck
        if sm[r] > peak_val:
            peak_val, peak_r = sm[r], r
        elif r > peak_r and sm[r] < 0.82 * peak_val:
            neck = r
            break
    if neck is None:
        end = height  # no neck found: the whole silhouette is the head (a tight crop)
    else:
        end = neck
        while end + 1 < limit and sm[end + 1] <= sm[end]:  # to the narrowest row of the neck
            end += 1
    ys = slice(top, top + max(end, 1))
    cols = np.where(mask[ys].any(axis=0))[0]
    if len(cols) == 0:
        return None
    return Head(x=float(cols[0]), y=float(top), w=float(cols[-1] - cols[0] + 1), h=float(max(end, 1)))


def head_from_yunet(img: Image.Image) -> Head | None:
    """Largest face from YuNet, widened to include the hair (None if the model file is missing or finds nothing)."""
    if not YUNET.exists():
        return None
    import cv2
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    det = cv2.FaceDetectorYN.create(str(YUNET), "", (bgr.shape[1], bgr.shape[0]), 0.7)
    _, faces = det.detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
    return Head(x=float(x - 0.1 * w), y=float(y - 0.35 * h), w=float(1.2 * w), h=float(1.55 * h))  # face box -> head incl. hair


def plan_crop(size: tuple[int, int], head: Head, preset: str, aspect: float | None = None) -> tuple[tuple[int, int, int, int], bool]:
    """Crop box (left, top, right, bottom) for `preset` around `head`, kept inside the photo; (box, limited)."""
    cw_f, above, below, default_aspect = PRESETS[preset]
    aspect = aspect or default_aspect
    W, H = size
    cw = cw_f * head.w
    top = head.y - above * head.h
    bottom = head.y + head.h + below * head.h
    ch = bottom - top
    if cw / ch < aspect:  # too narrow for the aspect: widen
        cw = ch * aspect
    else:  # too wide: add height below (never above the headroom)
        bottom = top + cw / aspect
        ch = bottom - top
    cx = head.x + head.w / 2
    left, right = cx - cw / 2, cx + cw / 2
    limited = left < 0 or top < 0 or right > W or bottom > H
    if limited:  # keep the aspect; shrink to what the photo has, keeping the head's place
        s = min(1.0, W / cw, H / ch, (min(cx, W - cx) * 2) / cw if min(cx, W - cx) > 0 else 1.0)
        cw, ch = cw * s, ch * s
        left, right = min(max(cx - cw / 2, 0), W - cw), min(max(cx - cw / 2, 0), W - cw) + cw
        top = min(max(top, 0), H - ch)
        bottom = top + ch
    return (int(round(left)), int(round(top)), int(round(right)), int(round(bottom))), limited


def frame_person(img: Image.Image, preset: str = "head_and_shoulders", aspect: float | None = None, mask: np.ndarray | None = None
                 ) -> tuple[Image.Image, Framing]:
    """Crop `img` to the preset framing. `mask` (bool matte of the person) is computed with rembg when not given and no face is found."""
    if preset not in PRESETS:
        raise ValueError(f"unknown framing {preset!r}; use one of {sorted(PRESETS)}")
    img = img.convert("RGB")
    head, method = head_from_yunet(img), "yunet"
    if head is None:
        if mask is None:
            from .matting import subject_mask  # local rembg; the matte only LOCATES the person, the pixels cropped are the photo's own
            mask = subject_mask(img)
        head, method = head_from_mask(mask), "silhouette"
    if head is None:
        side = min(img.size)
        box = ((img.width - side) // 2, (img.height - side) // 2, (img.width + side) // 2, (img.height + side) // 2)
        fr = Framing(box, "none", True, "no person found; the photo was centre-cropped, not reframed")
        return img.crop(box), fr
    box, limited = plan_crop(img.size, head, preset, aspect)
    note = (f"{preset} framing from {method}" + ("; the photo does not extend that far, so the crop is as wide as the photo allows"
                                                  if limited else ""))
    return img.crop(box), Framing(box, method, limited, note, head)


def apply_framing(spec, out_dir: Path) -> list[str]:
    """Swap every headshot / photo element that asks for `framing` onto a reframed COPY of its supplied photo. Idempotent. Returns notes."""
    import hashlib
    from poster_agent.spec import AssetRef, ElementKind
    notes: list[str] = []
    for el in spec.placed:
        preset = el.props.get("framing")
        if el.kind != ElementKind.image or not preset or el.asset_id not in spec.assets:
            continue
        src = spec.assets[el.asset_id]
        if src.treatment.get("framing"):
            continue
        key = hashlib.sha1(f"{src.path}|{preset}".encode()).hexdigest()[:10]
        aid = f"{src.id}__{preset}_{key}"
        if aid not in spec.assets:
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / f"{aid}.png"
            with Image.open(ROOT / src.path) as im:
                cropped, fr = frame_person(im, preset)
            cropped.save(dest)
            spec.assets[aid] = AssetRef(id=aid, kind=src.kind, path=dest.resolve().relative_to(ROOT).as_posix(), provenance=src.provenance,
                                        treatment={"framing": preset, "method": fr.method, "limited": fr.limited, "source": src.path})
            notes.append(f"{el.id}: {fr.note}")
        el.asset_id = aid
    return notes


GROUP_BBOX_SYSTEM = """You locate ONE specific person in a group photograph.
First scan all people from left to right, then pick the ONE person matching `selector`.
Return ONE JSON object with normalized coordinates in [0, 1000] (origin top-left):
{
  "people_left_to_right": [{"index": 1, "desc": "short gender/clothing description", "x_center": int}],
  "matched_index": int,
  "found": true or false,
  "bbox_norm": [x1, y1, x2, y2],
  "face_norm": [fx1, fy1, fx2, fy2],
  "reason": "short confirmation of which person was matched"
}
Keep bbox_norm TIGHT around ONLY the matched person (do NOT include neighboring people's faces or shoulders).
face_norm must tightly bound ONLY the matched person's head/face."""


def extract_person_from_group(
    img: Image.Image,
    llm: Any,
    selector: str,
    *,
    src_path: Path | None = None,
    pad_pct: float = 0.04,
) -> tuple[Image.Image, dict[str, Any]]:
    """Use a VL model to get tight [x1, y1, x2, y2] + face_norm (0..1000) for `selector`, centered on their face."""
    import tempfile

    rgb = img.convert("RGB")
    tmp_file: Path | None = None
    img_path = src_path
    if img_path is None or not Path(img_path).exists():
        tf = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tf.close()
        tmp_file = Path(tf.name)
        rgb.save(tmp_file)
        img_path = tmp_file

    try:
        res = llm.generate_json(
            GROUP_BBOX_SYSTEM,
            f"Find ONLY this person and return tight bbox_norm and face_norm in 0..1000 (exclude neighbors): {selector}",
            images=[Path(img_path)],
            temperature=0.0,
            reasoning_effort="none",
        )
    finally:
        if tmp_file is not None and tmp_file.exists():
            tmp_file.unlink(missing_ok=True)

    bbox = (res or {}).get("bbox_norm") if isinstance(res, dict) else None
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return rgb, {"found": False, "selector": selector, "bbox_norm": None, "bbox_px": [0, 0, rgb.width, rgb.height], "reason": "no valid bbox returned"}

    x1n, y1n, x2n, y2n = [max(0.0, min(1000.0, float(v))) for v in bbox]
    if x2n <= x1n + 10.0 or y2n <= y1n + 10.0:
        return rgb, {"found": False, "selector": selector, "bbox_norm": bbox, "bbox_px": [0, 0, rgb.width, rgb.height], "reason": "degenerate bbox"}

    W, H = rgb.size
    px0 = max(0, int(round(x1n / 1000.0 * W)))
    py0 = max(0, int(round(y1n / 1000.0 * H - pad_pct * (y2n - y1n) / 1000.0 * H)))
    px1 = min(W, int(round(x2n / 1000.0 * W)))
    py1 = min(H, int(round(y2n / 1000.0 * H)))

    # Center horizontally on face_norm if provided so neighboring faces are excluded symmetrically
    face = (res or {}).get("face_norm") if isinstance(res, dict) else None
    if isinstance(face, (list, tuple)) and len(face) == 4:
        fx1, fy1, fx2, fy2 = [max(0.0, min(1000.0, float(v))) for v in face]
        if fx2 > fx1 + 4.0:
            fcx = ((fx1 + fx2) * 0.5) / 1000.0 * W
            fw = (fx2 - fx1) / 1000.0 * W
            half_w = min(fcx - px0, px1 - fcx, max(1.45 * fw, 0.45 * (px1 - px0)))
            if half_w >= fw * 0.7:
                px0 = max(0, int(round(fcx - half_w)))
                px1 = min(W, int(round(fcx + half_w)))
            py0 = max(0, min(py0, int(round((fy1 / 1000.0 * H) - 0.18 * (fy2 - fy1) / 1000.0 * H))))

    cropped = rgb.crop((px0, py0, px1, py1))
    return cropped, {
        "found": bool((res or {}).get("found", True)),
        "selector": selector,
        "bbox_norm": [x1n, y1n, x2n, y2n],
        "face_norm": face,
        "bbox_px": [px0, py0, px1, py1],
        "reason": str((res or {}).get("reason") or ""),
    }


def refine_group_cutout(rgba: Image.Image) -> Image.Image:
    """Strip overlapping neighboring sleeves/shoulders from a group-photo cutout using OpenCV GrabCut seeded on the center person."""
    import cv2

    im = rgba.convert("RGBA")
    arr = np.array(im)
    h, w = arr.shape[:2]
    if h < 24 or w < 24:
        return im
    rgb = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = arr[:, :, 3]

    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    mask[alpha > 200] = cv2.GC_PR_FGD
    mask[alpha < 20] = cv2.GC_BGD

    # Sure foreground: center head (incl. hair from y=2%) & central torso column
    cx = w // 2
    head_y0, head_y1 = max(1, int(0.02 * h)), int(0.32 * h)
    head_roi = mask[head_y0:head_y1, max(0, cx - int(0.18 * w)):min(w, cx + int(0.18 * w))]
    head_alpha = alpha[head_y0:head_y1, max(0, cx - int(0.18 * w)):min(w, cx + int(0.18 * w))]
    head_roi[head_alpha > 100] = cv2.GC_FGD
    torso_y0, torso_y1 = int(0.32 * h), int(0.88 * h)
    mask[torso_y0:torso_y1, max(0, cx - int(0.10 * w)):min(w, cx + int(0.10 * w))] = cv2.GC_FGD

    # Sure background: outer left/right edges below shoulder level where neighbors intrude
    edge_y0 = int(0.28 * h)
    edge_w = max(2, int(0.12 * w))
    mask[edge_y0:, :edge_w] = cv2.GC_BGD
    mask[edge_y0:, w - edge_w:] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(rgb, mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
    except Exception:
        return im

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # Keep only the connected component touching the center head/torso
    n_labels, labels = cv2.connectedComponents(fg)
    if n_labels > 1:
        seed_lbl = labels[int(0.22 * h), cx] or labels[int(0.50 * h), cx]
        if seed_lbl > 0:
            fg = np.where(labels == seed_lbl, 255, 0).astype(np.uint8)

    new_alpha = np.minimum(alpha, fg)
    out = arr.copy()
    out[:, :, 3] = new_alpha
    res_im = Image.fromarray(out, mode="RGBA")
    bbox = res_im.getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox()
    return res_im.crop(bbox) if bbox else res_im


def detect_all_faces_sorted(img: Image.Image, llm: Any = None) -> tuple[list[Head], str]:
    """Detect all faces with classical YuNet/Haar (or VL face-box fallback if model files absent), sorted left-to-right."""
    import cv2
    import tempfile

    rgb = img.convert("RGB")
    W, H = rgb.size
    faces_out: list[Head] = []
    method = "none"

    if YUNET.exists():
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        det = cv2.FaceDetectorYN.create(str(YUNET), "", (W, H), 0.6)
        _, faces = det.detect(bgr)
        if faces is not None and len(faces) > 0:
            for f in faces:
                x, y, w, h = [float(v) for v in f[:4]]
                faces_out.append(Head(x=max(0.0, x - 0.1 * w), y=max(0.0, y - 0.35 * h), w=1.2 * w, h=1.55 * h))
            method = "yunet"

    if not faces_out:
        haar_xml = Path(getattr(cv2.data, "haarcascades", "")) / "haarcascade_frontalface_default.xml"
        if haar_xml.exists():
            gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
            clf = cv2.CascadeClassifier(str(haar_xml))
            dets = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
            if len(dets) > 0:
                for (x, y, w, h) in dets:
                    faces_out.append(Head(x=max(0.0, x - 0.1 * w), y=max(0.0, y - 0.35 * h), w=1.2 * w, h=1.55 * h))
                method = "haar"

    if not faces_out and llm is not None:
        tf = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        tf.close()
        tmp_p = Path(tf.name)
        try:
            rgb.save(tmp_p, format="JPEG", quality=92)
            try:
                res = llm.generate_json(
                    "Detect ALL human faces. Reply ONLY with a JSON object: {\"faces_norm\": [[fx1, fy1, fx2, fy2], ...]} in 0..1000. Never return a bare array.",
                    "Return {\"faces_norm\": [[fx1, fy1, fx2, fy2], ...]} with every face box in 0..1000.",
                    images=[tmp_p],
                    temperature=0.0,
                    reasoning_effort="none",
                )
            except Exception:
                res = {}
            for fb in (res or {}).get("faces_norm") or []:
                if isinstance(fb, dict):
                    fb = fb.get("box") or fb.get("bbox") or fb.get("coords")
                if isinstance(fb, (list, tuple)) and len(fb) == 4:
                    fx1, fy1, fx2, fy2 = [max(0.0, min(1000.0, float(v))) for v in fb]
                    if fx2 > fx1 + 5.0 and fy2 > fy1 + 5.0:
                        x0, y0 = fx1 / 1000.0 * W, fy1 / 1000.0 * H
                        fw, fh = (fx2 - fx1) / 1000.0 * W, (fy2 - fy1) / 1000.0 * H
                        faces_out.append(Head(x=max(0.0, x0 - 0.1 * fw), y=max(0.0, y0 - 0.25 * fh), w=1.2 * fw, h=1.35 * fh))
            if faces_out:
                method = "vl_faces"
        finally:
            tmp_p.unlink(missing_ok=True)

    faces_out.sort(key=lambda hd: hd.x + hd.w * 0.5)
    return faces_out, method


def _parse_ordinal(val: str | int, total: int) -> int | None:
    if total <= 0:
        return None
    if isinstance(val, int):
        return max(1, min(total, val))
    s = str(val).strip().lower()
    if s.isdigit():
        return max(1, min(total, int(s)))
    mapping = {"first": 1, "1st": 1, "leftmost": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}
    for k, idx in mapping.items():
        if k in s:
            return min(total, idx)
    if "rightmost" in s or "last" in s:
        return total
    if "middle" in s or "center" in s or "centre" in s:
        return (total + 1) // 2
    return None


def _draw_numbered_overlay(img: Image.Image, faces: list[Head]) -> Image.Image:
    from PIL import ImageDraw
    ov = img.convert("RGB").copy()
    draw = ImageDraw.Draw(ov)
    for idx, hd in enumerate(faces, 1):
        box = [int(hd.x), int(hd.y), int(hd.x + hd.w), int(hd.y + hd.h)]
        draw.rectangle(box, outline=(255, 64, 32), width=3)
        draw.rectangle([box[0], max(0, box[1] - 20), box[0] + 28, box[1]], fill=(255, 64, 32))
        draw.text((box[0] + 6, max(2, box[1] - 16)), str(idx), fill=(255, 255, 255))
    return ov


def _decontaminate_light_fringe(rgba_arr: np.ndarray, edge_px: int = 6, lum_thresh: float = 235.0) -> np.ndarray:
    """Decontaminate bright edge pixels (alpha>0, lum>235 within 6px edge band) toward nearest interior colour."""
    import cv2

    out = rgba_arr.copy()
    alpha = out[:, :, 3]
    fg = (alpha > 16).astype(np.uint8)
    if not np.any(fg):
        return out
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_px * 2 + 1, edge_px * 2 + 1))
    interior = cv2.erode(fg, k)
    edge_band = (fg > 0) & (interior == 0)
    lum = 0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]
    fringe = edge_band & (lum > lum_thresh)
    if not np.any(fringe):
        return out

    # Nearest interior non-fringe pixel via distanceTransformWithLabels
    good_src = ((interior > 0) & (lum <= lum_thresh)).astype(np.uint8)
    if not np.any(good_src):
        good_src = interior
    if not np.any(good_src):
        return out
    inv = (1 - good_src).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(good_src > 0)
    # Map label (1-based index into foreground pixels of inv==0) back to coordinates
    # distanceTransformWithLabels assigns labels 1..K to zero-pixels in row-major order
    max_lbl = int(labels.max())
    if max_lbl <= len(ys):
        lut_y = np.zeros(max_lbl + 1, dtype=np.int32)
        lut_x = np.zeros(max_lbl + 1, dtype=np.int32)
        lut_y[1:len(ys) + 1] = ys
        lut_x[1:len(xs) + 1] = xs
        fy, fx = np.where(fringe)
        lbls = labels[fy, fx]
        valid = (lbls >= 1) & (lbls <= len(ys))
        out[fy[valid], fx[valid], :3] = out[lut_y[lbls[valid]], lut_x[lbls[valid]], :3]
        out[fy[valid], fx[valid], 3] = np.minimum(out[fy[valid], fx[valid], 3], 180)
    return out


def _fill_mask_holes(fg_u8: np.ndarray) -> np.ndarray:
    """Fill interior holes in a 0/255 uint8 mask using floodFill."""
    import cv2

    h, w = fg_u8.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = fg_u8
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(fg_u8, holes)


def process_speaker_photo(
    src_path: Path,
    out_dir: Path,
    asset_id: str,
    *,
    llm: Any = None,
    selection: dict[str, Any] | None = None,
    photo_person: str | None = None,
    crop_preset: str = "head_and_shoulders",
    requested_treatment: str = "cutout_bleed",
    person_override: int | None = None,
    run_dir: Path | None = None,
    target_face_px: float = 190.0,
    photo_zone_px: float = 760.0,
) -> dict[str, Any]:
    """Full speaker photo pipeline (P0): detect -> select -> isolate single person -> matte cleanup -> quality gate + previews."""
    import json
    import cv2
    from poster_agent.assets.matting import alpha_coverage, cutout

    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im_raw:
        img = im_raw.convert("RGB")
    W, H = img.size

    faces, det_method = detect_all_faces_sorted(img, llm=llm)
    chosen_idx: int | None = None
    pick_reason = ""
    photo_selection = "single"
    confidence = "high"

    # P0.1-P0.3 selection order: brief.photo_person -> --person N -> single face -> explicit selection -> ambiguous guess
    eff_val = (photo_person or "").strip()
    sel = selection or {}
    sel_method = str(sel.get("method") or "").lower()
    sel_val = str(sel.get("value") or "").strip()

    if faces:
        overlay_img = _draw_numbered_overlay(img, faces)
        overlay_path = out_dir / f"{asset_id}__numbered_overlay.jpg"
        overlay_img.save(overlay_path, format="JPEG", quality=92)

        if eff_val:
            low = eff_val.lower()
            if "all" in low or "group" in low:
                photo_selection = "group"
                chosen_idx = 1
                pick_reason = f"brief photo_person={eff_val!r} -> group union"
            else:
                ord_idx = _parse_ordinal(eff_val, len(faces))
                if ord_idx is not None:
                    chosen_idx = ord_idx
                    photo_selection = "ordinal"
                    pick_reason = f"brief photo_person={eff_val!r} -> person #{chosen_idx}"
                elif llm is not None:
                    try:
                        pick = llm.generate_json(
                            "Pick ONE person number from the numbered boxes in the image. Return JSON with person_number (integer) and reason (string).",
                            f"Which numbered person box matches: {eff_val!r}?",
                            images=[overlay_path],
                            temperature=0.2,
                            reasoning_effort="none",
                        )
                        if isinstance(pick, dict) and pick.get("person_number"):
                            chosen_idx = max(1, min(len(faces), int(pick["person_number"])))
                            photo_selection = "description"
                            pick_reason = f"VL picked #{chosen_idx} for {eff_val!r} ({pick.get('reason', '')})"
                    except Exception as e:
                        pick_reason = f"VL overlay fallback ({str(e)[:80]})"
        elif person_override is not None:
            chosen_idx = max(1, min(len(faces), int(person_override)))
            photo_selection = "flag"
            pick_reason = f"manual --person {person_override} override"
        elif len(faces) == 1:
            chosen_idx = 1
            photo_selection = "single"
            pick_reason = "single face detected"
        elif sel_method in ("ordinal", "description") and sel_val:
            if sel_method == "ordinal":
                chosen_idx = _parse_ordinal(sel_val, len(faces))
                if chosen_idx is not None:
                    photo_selection = "ordinal"
                    pick_reason = f"ordinal {sel_val!r} -> person #{chosen_idx}"
            elif llm is not None:
                try:
                    pick = llm.generate_json(
                        "Pick ONE person number from the numbered boxes in the image. Return JSON with person_number (integer) and reason (string).",
                        f"Which numbered person box matches: {sel_val!r}?",
                        images=[overlay_path],
                        temperature=0.2,
                        reasoning_effort="none",
                    )
                    if isinstance(pick, dict) and pick.get("person_number"):
                        chosen_idx = max(1, min(len(faces), int(pick["person_number"])))
                        photo_selection = "description"
                        pick_reason = f"VL picked #{chosen_idx} from numbered overlay ({pick.get('reason', '')})"
                except Exception as e:
                    pick_reason = f"VL overlay fallback ({str(e)[:80]})"

        if chosen_idx is None:
            # P0.3 Ambiguous: pick largest, most central face; mark photo_selection="guessed"
            def _central_area_score(hd: Head) -> float:
                area = hd.w * hd.h
                cx = (hd.x + hd.w * 0.5) / max(W, 1)
                cy = (hd.y + hd.h * 0.5) / max(H, 1)
                dist = ((cx - 0.5) ** 2 + (cy - 0.45) ** 2) ** 0.5
                return area * max(0.25, 1.0 - 0.65 * dist)

            best_i = max(range(len(faces)), key=lambda idx: _central_area_score(faces[idx]))
            chosen_idx = best_i + 1
            photo_selection = "guessed"
            confidence = "low"
            pick_reason = f"ambiguous group ({len(faces)} faces, no selection): guessed largest/most central face #{chosen_idx}"

        chosen_head = faces[chosen_idx - 1]
    else:
        chosen_head = Head(x=W * 0.25, y=H * 0.1, w=W * 0.5, h=H * 0.3)
        photo_selection = "guessed"
        confidence = "low"
        pick_reason = "no faces detected; guessed central region"

    # P0.4 Isolate selected person with tight neighbour boundaries, run matting, then derive crop from mask
    preset = crop_preset if crop_preset in PRESETS else "head_and_shoulders"
    if faces and photo_selection != "group" and len(faces) > 1:
        i = chosen_idx - 1
        cx = chosen_head.x + chosen_head.w * 0.5
        left_mid = 0.5 * ((faces[i - 1].x + faces[i - 1].w * 0.5) + cx) if i > 0 else 0.0
        right_mid = 0.5 * (cx + (faces[i + 1].x + faces[i + 1].w * 0.5)) if i < len(faces) - 1 else float(W)
        # Never cross into adjacent face's box
        if i > 0:
            left_mid = max(left_mid, faces[i - 1].x + faces[i - 1].w + 2.0)
        if i < len(faces) - 1:
            right_mid = min(right_mid, faces[i + 1].x - 2.0)
        raw_box, _ = plan_crop(img.size, chosen_head, preset)
        rx0 = max(0, int(max(raw_box[0], left_mid)))
        ry0 = max(0, int(raw_box[1]))
        rx1 = min(W, int(min(raw_box[2], right_mid)))
        ry1 = min(H, int(raw_box[3]))
        if rx1 - rx0 < int(chosen_head.w * 1.15):
            rx0 = max(0, int(cx - chosen_head.w * 0.85))
            rx1 = min(W, int(cx + chosen_head.w * 0.85))
        work_crop = img.crop((rx0, ry0, rx1, ry1))
        local_head_cx = cx - rx0
        local_head_cy = (chosen_head.y + chosen_head.h * 0.5) - ry0
    elif faces and photo_selection == "group":
        x0 = max(0, int(min(f.x - f.w * 0.6 for f in faces)))
        y0 = max(0, int(min(f.y - f.h * 0.5 for f in faces)))
        x1 = min(W, int(max(f.x + f.w * 1.6 for f in faces)))
        y1 = min(H, int(max(f.y + f.h * 3.2 for f in faces)))
        work_crop = img.crop((x0, y0, x1, y1))
        local_head_cx = work_crop.width * 0.5
        local_head_cy = work_crop.height * 0.3
    else:
        raw_box, _ = plan_crop(img.size, chosen_head, preset)
        work_crop = img.crop(raw_box)
        local_head_cx = (chosen_head.x + chosen_head.w * 0.5) - raw_box[0]
        local_head_cy = (chosen_head.y + chosen_head.h * 0.5) - raw_box[1]

    # Cutout + P0.5 matte cleanup (largest/nearest component, fill holes, 1-2px erode/feather, 6px light fringe removal)
    final_treatment = requested_treatment
    matte_messy = False
    try:
        rgba = cutout(work_crop, feather=1.5, erode_px=1, pad_pct=0.02)
        arr = np.array(rgba)
        fg = (arr[:, :, 3] > 24).astype(np.uint8) * 255
        if photo_selection != "group":
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
            if n_lbl > 1:
                # Pick connected component nearest chosen_head center (with area tiebreak)
                hx_c = max(0, min(arr.shape[1] - 1, int(local_head_cx)))
                hy_c = max(0, min(arr.shape[0] - 1, int(local_head_cy)))
                lbl_at_face = int(labels[hy_c, hx_c])
                if lbl_at_face > 0:
                    best_lbl = lbl_at_face
                else:
                    best_lbl = max(range(1, n_lbl), key=lambda k: stats[k, cv2.CC_STAT_AREA])
                fg = np.where(labels == best_lbl, 255, 0).astype(np.uint8)
        fg = _fill_mask_holes(fg)
        arr[:, :, 3] = np.where(fg > 0, arr[:, :, 3], 0)
        arr = _decontaminate_light_fringe(arr, edge_px=6, lum_thresh=235.0)
        rgba = Image.fromarray(arr, mode="RGBA")
        # Derive tight crop from selected mask + symmetric padding centered on the face
        ys_nz, xs_nz = np.where(arr[:, :, 3] > 16)
        if len(xs_nz) > 20 and len(ys_nz) > 20:
            face_cx_local = local_head_cx
            half_w = max(
                abs(face_cx_local - float(xs_nz.min())),
                abs(float(xs_nz.max()) - face_cx_local),
                chosen_head.w * 0.85,
            ) + max(8.0, chosen_head.w * 0.2)
            mx0 = max(0, int(round(face_cx_local - half_w)))
            mx1 = min(work_crop.width, int(round(face_cx_local + half_w)))
            pad_y = max(6, int((ys_nz.max() - ys_nz.min()) * 0.04))
            my0 = max(0, int(ys_nz.min()) - pad_y)
            my1 = min(work_crop.height, int(ys_nz.max()) + pad_y)
            cropped_rgb = work_crop.crop((mx0, my0, mx1, my1))
            rgba = rgba.crop((mx0, my0, mx1, my1))
            local_head_cx = face_cx_local - mx0
            local_head_cy = local_head_cy - my0
        else:
            cropped_rgb = work_crop
        cov = alpha_coverage(rgba)
        if cov < 0.12 or cov > 0.94:
            matte_messy = True
    except Exception:
        cropped_rgb = work_crop
        rgba = work_crop.convert("RGBA")
        matte_messy = True

    crop_preview = out_dir / f"{asset_id}__crop_preview.png"
    cropped_rgb.save(crop_preview)
    matte_preview = out_dir / f"{asset_id}__matte_preview.png"
    rgba.save(matte_preview)

    # P0.6 Resolution gate: required px = photo_zone_px at poster scale (>2x upscale or messy matte -> circle/rounded)
    upscale_ratio = max(
        float(photo_zone_px) / max(float(cropped_rgb.height), 1.0),
        float(target_face_px) / max(float(chosen_head.h), 1.0),
    )
    if upscale_ratio > 2.0 or matte_messy:
        if final_treatment in ("cutout_bleed", "cutout"):
            final_treatment = "circle"
        # Clean, filled studio-tinted circle portrait (background removed, face centered, anti-aliased, >=360px)
        from PIL import ImageDraw, ImageFilter
        side = max(1, min(rgba.size))
        cx0 = max(0, min(rgba.width - side, int(round(local_head_cx - side * 0.5))))
        cy0 = max(0, min(rgba.height - side, int(round(local_head_cy - side * 0.36))))
        sq = rgba.crop((cx0, cy0, cx0 + side, cy0 + side)).convert("RGBA")
        out_sz = max(360, side)
        if out_sz != side:
            sq = sq.resize((out_sz, out_sz), Image.Resampling.LANCZOS)
            sq_rgb = sq.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=3))
            sq = Image.merge("RGBA", (*sq_rgb.split(), sq.split()[3]))
        studio_bg = Image.new("RGBA", (out_sz, out_sz), (232, 238, 246, 255))
        studio_bg.alpha_composite(sq)
        # Anti-aliased circle mask (render 4x then downsample)
        hi = out_sz * 4
        cmask_hi = Image.new("L", (hi, hi), 0)
        ImageDraw.Draw(cmask_hi).ellipse((2, 2, hi - 3, hi - 3), fill=255)
        cmask = cmask_hi.resize((out_sz, out_sz), Image.Resampling.LANCZOS)
        studio_bg.putalpha(cmask)
        final_path = out_dir / f"{asset_id}__circle.png"
        studio_bg.save(final_path)
    else:
        final_path = matte_preview

    # P0.7 Write crop.png, matte.png, and selection.json to run_dir (or out_dir.parent)
    rdir = run_dir or out_dir.parent
    rdir.mkdir(parents=True, exist_ok=True)
    cropped_rgb.save(rdir / "crop.png")
    rgba.save(rdir / "matte.png")
    sel_doc = {
        "asset_id": asset_id,
        "det_method": det_method,
        "all_boxes": [{"id": idx, "x": round(f.x, 1), "y": round(f.y, 1), "w": round(f.w, 1), "h": round(f.h, 1)} for idx, f in enumerate(faces, 1)],
        "chosen_id": chosen_idx,
        "method": photo_selection,
        "photo_selection": photo_selection,
        "confidence": confidence,
        "reason": pick_reason,
        "upscale_ratio": round(upscale_ratio, 2),
        "matte_messy": matte_messy,
        "treatment": final_treatment,
    }
    (rdir / "selection.json").write_text(json.dumps(sel_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "path": str(final_path.resolve()),
        "crop_preview": str(crop_preview.resolve()),
        "matte_preview": str(matte_preview.resolve()),
        "crop_run_path": str((rdir / "crop.png").resolve()),
        "matte_run_path": str((rdir / "matte.png").resolve()),
        "selection_json": str((rdir / "selection.json").resolve()),
        "width": Image.open(final_path).width,
        "height": Image.open(final_path).height,
        "faces_detected": len(faces),
        "det_method": det_method,
        "chosen_person": chosen_idx,
        "photo_selection": photo_selection,
        "confidence": confidence,
        "reason": pick_reason,
        "upscale_ratio": round(upscale_ratio, 2),
        "matte_messy": matte_messy,
        "treatment": final_treatment,
        "cutout": final_treatment in ("cutout_bleed", "cutout"),
    }
