#!/usr/bin/env python3
"""Prepare Nano Banana 3 layered assets for the Cece Live2D + 2.5D stage.

- copies source assets into hero/ and scene/ (raw/ is read-only)
- normalizes hero layers to 832x1248 and studio layers to 1920x1080
- verifies true RGBA alpha; mattes opaque-white backgrounds via border flood fill
- splits P10 earrings (L/R) and P04 (sleeve back / hand front)
- computes rig pivots -> app/rig_pivots.json
- writes QA contact sheets into qa/
"""
import json
import os
import shutil
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/Users/celestevega/.gemini/antigravity-cli/brain/15505a44-7c5f-4892-b268-9a72be06405d"
HERO_W, HERO_H = 832, 1248
STAGE_W, STAGE_H = 1920, 1080

HERO_ORIGINAL = os.path.join(ROOT, "raw", "cece_v6_solidpink_2.png")
PERCEPTION = {
    "clay.jpg": "clay_1796891201979.jpg",
    "depth.jpg": "witch_depth_map_1796891198164.jpg",
    "part_seg.jpg": "part_seg_1796891205284.jpg",
}
HERO_LAYERS = {
    "P01_boots_socks.png": "p01_boots_socks_1796891268843.png",
    "P02_cloak_body.png": "p02_cloak_body_1796891482301.png",
    "P03_left_sleeve_hand.png": "p03_left_sleeve_hand_1796891284114.png",
    "P04_right_sleeve_hand.png": "p04_right_sleeve_hand_1796891324442.png",
    "P05_magic_staff.png": "p05_magic_staff_1796891200297.png",
    "P06_collar_bow.png": "p06_collar_bow_1796891195167.png",
    "P07_head_neck_hair.png": "p07_head_neck_hair_1796891200679.png",
    "P08_face_wink.png": "p08_face_wink_1796891345933.png",
    "P09_face_blink.png": "p09_face_blink_1796891345899.png",
    "P10_earrings.png": "p10_earrings_1796891283131.png",
    "P11_witch_hat.png": "p11_witch_hat_1796891193470.png",
    "P12_face_happy_open.png": "p12_face_happy_open_1796893588979.png",
    "P13_face_starry_awe.png": "p13_face_starry_awe_1796893582591.png",
    "P14_face_happy_squint.png": "p14_face_happy_squint_1796893584157.png",
    "P07_face_base_clean.png": "p07_face_base_clean_1796895127435.png",
}
FULL_SLEEVE = "p04_right_sleeve_full_1796895052210.png"   # V3: full shoulder-to-cuff wand sleeve -> P04a
EXPRESSIONS = [("Neutral", "P07_head_neck_hair"), ("Blink", "P09_face_blink"), ("Wink", "P08_face_wink"),
               ("Happy", "P12_face_happy_open"), ("Starry", "P13_face_starry_awe"), ("Squint", "P14_face_happy_squint")]
SCENE_LAYERS = {
    "studio_master.jpg": "studio_master_1796891382640.jpg",
    "S1_far_room.jpg": "s1_far_room_1796891458040.jpg",
    "S2_mid_desks_props.png": "s2_mid_desks_props_1796891457632.png",
    "S3_fg_curtains_stars.png": "s3_fg_curtains_stars_1796891460064.png",
    "S0_outer_sky.jpg": "s0_outer_sky_1796895175693.jpg",
    "S1_room_open_window.png": "s1_room_open_window_1796895031769.png",
}


def p(*a):
    path = os.path.join(ROOT, *a)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def border_flood_matte(img):
    """Remove an opaque near-white background connected to the image border only.
    Interior white paper speckles are untouched because they are not border-connected."""
    a = np.array(img.convert("RGBA"))
    rgb = a[..., :3].astype(np.int16)
    whiteish = (rgb.min(axis=2) > 232) & (np.ptp(rgb, axis=2) < 18)
    lab, _ = ndimage.label(whiteish)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    border = border[border > 0]
    bg = np.isin(lab, border)
    # soft 1px edge feather
    edge = ndimage.binary_dilation(bg) & ~bg
    a[bg, 3] = 0
    a[edge, 3] = np.minimum(a[edge, 3], 170)
    return Image.fromarray(a, "RGBA")


def ensure_rgba(path, size, report, name):
    im = Image.open(path).convert("RGBA")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    a = np.array(im)[..., 3]
    ratio = float((a == 0).mean())
    matted = False
    if ratio < 0.02:  # opaque background -> matte it
        im = border_flood_matte(im)
        ratio = float((np.array(im)[..., 3] == 0).mean())
        matted = True
    report[name] = {"alpha0_ratio": round(ratio, 4), "matted": matted, "size": list(im.size)}
    return im


def bbox(alpha, thr=16):
    ys, xs = np.where(alpha > thr)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def split_earrings(im):
    a = np.array(im)
    mask = a[..., 3] > 16
    lab, n = ndimage.label(ndimage.binary_dilation(mask, iterations=3))
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.argsort(sizes)[::-1][:2] + 1
    comps = []
    for k in keep:
        m = (lab == k)
        ys, xs = np.where(m & mask)
        comps.append((xs.mean(), m))
    comps.sort(key=lambda c: c[0])
    out = {}
    pivots = {}
    # viewer-left component = character's right ear; name by screen side for clarity
    for side, (_, m) in zip(["L", "R"], comps):
        b = a.copy()
        b[~m, 3] = 0
        out[side] = Image.fromarray(b, "RGBA")
        bb = bbox(b[..., 3])
        pivots[side] = [round((bb[0] + bb[2]) / 2, 1), float(bb[1])]  # hoop hangs from top centre
    return out, pivots


def split_sleeve_hand(im):
    a = np.array(im).astype(np.int16)
    r, g, bch, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    vis = al > 8
    # peach skin: warm, green relatively high vs pink (pink has low G, high B)
    skin = vis & (r > 170) & (g > 0.58 * r) & (bch < g + 12) & (r - bch > 30)
    skin = ndimage.binary_opening(skin, iterations=1)
    lab, n = ndimage.label(skin)
    if n:
        sizes = ndimage.sum(skin, lab, range(1, n + 1))
        big = np.argmax(sizes) + 1
        hand = lab == big
        # also absorb small skin blobs near main hand (finger tips)
        for k in range(1, n + 1):
            if k != big and sizes[k - 1] > 25:
                hand |= lab == k
    else:
        hand = skin
    hand = ndimage.binary_fill_holes(hand)
    # include dark outlines bordering the hand (dilate within visible, non-pink)
    grown = ndimage.binary_dilation(hand, iterations=3) & vis
    pinkish = (r > 150) & (bch > g + 5)
    hand_full = hand | (grown & ~pinkish)
    soft = ndimage.gaussian_filter(hand_full.astype(np.float32), 0.7)
    av = al.astype(np.float32)
    front = np.array(im).copy()
    back = np.array(im).copy()
    front[..., 3] = np.clip(av * soft, 0, 255).astype(np.uint8)
    back[..., 3] = np.clip(av * (1 - np.clip(soft * 1.0, 0, 1)), 0, 255).astype(np.uint8)
    # back sleeve keeps full alpha where only sleeve is (pixels fully non-hand)
    return Image.fromarray(back, "RGBA"), Image.fromarray(front, "RGBA")


def split_hat(hat_im, orig_im, seg_path, head_im):
    """V3: front = bright crown + ribbon + top brim band strictly above the forehead hairline;
    back = whole dark-magenta brim underside + anything overlapping the head below the hairline."""
    bk0, fr0 = split_hat_v2(hat_im, orig_im, seg_path)
    h = np.array(hat_im).astype(np.float32)
    vis = h[..., 3] > 16
    lum = 0.299 * h[..., 0] + 0.587 * h[..., 1] + 0.114 * h[..., 2]
    under = ndimage.binary_opening(vis & (lum < 118), iterations=2)
    lab, n = ndimage.label(under)
    if n:
        sizes = ndimage.sum(under, lab, range(1, n + 1))
        under = np.isin(lab, np.where(sizes > 400)[0] + 1)
    under = ndimage.binary_dilation(under, iterations=1)
    hd = np.array(head_im).astype(np.int16)
    head = hd[..., 3] > 40
    skin = head & (hd[..., 0] > 200) & (hd[..., 1] > 120) & (hd[..., 2] > 90) & (hd[..., 0] - hd[..., 2] > 40)
    hb = bbox(hd[..., 3])
    cx = (hb[0] + hb[2]) // 2
    band = skin[:, cx - 40: cx + 40]
    rows = np.where(band.any(axis=1))[0]
    hairline = int(rows.min()) if len(rows) else hb[1] + 40
    yy = np.arange(HERO_H)[:, None] * np.ones((1, HERO_W))
    behind = under | (head & (yy > hairline - 4))
    f = np.array(fr0)[..., 3].astype(np.float32) / 255.0
    soft_b = np.clip(ndimage.gaussian_filter(behind.astype(np.float32), 0.8), 0, 1)
    f = f * (1 - soft_b)
    # keep only the main crown + ribbon body in front; stray bright brim fragments go back (no holes in the brim)
    fl, fn = ndimage.label(f > 0.5)
    if fn:
        fs = ndimage.sum(f > 0.5, fl, range(1, fn + 1))
        keep = np.isin(fl, np.where(fs >= 0.2 * fs.max())[0] + 1)
        keep = ndimage.binary_dilation(keep, iterations=2)
        f = f * keep
    a = h[..., 3]
    fr = np.array(hat_im).copy(); bk = np.array(hat_im).copy()
    fr[..., 3] = np.clip(a * f, 0, 255).astype(np.uint8)
    # back brim = the WHOLE continuous brim (no holes when exploded); only the narrow cone rows are excluded.
    # the front band simply overdraws it in the assembled stack.
    rw = vis.sum(axis=1).astype(np.float32)
    cone_rows = (rw > 0) & (rw < 0.55 * rw.max())
    cone_rows[np.argmax(rw):] = False                 # only rows above the widest (brim) row
    cone = np.clip(ndimage.gaussian_filter((cone_rows[:, None] & (f > 0.5)).astype(np.float32), 1.0) * 1.5, 0, 1)
    bk[..., 3] = np.clip(a * (1 - np.maximum(cone, f * (1 - vis.astype(np.float32)))), 0, 255).astype(np.uint8)
    return Image.fromarray(bk, "RGBA"), Image.fromarray(fr, "RGBA"), hairline


# ---------------- V5 articulated legs ----------------
def split_legs(layers, ext=110, band=14):
    """Split P01 into independent L/R legs; extend the lime Risograph tights upward behind the cloak by
    mirror-tiling the real sock texture; split each leg at the ankle into thigh_shin + boot_foot."""
    a = np.array(layers["P01_boots_socks"]).copy()
    al = a[..., 3] > 24
    lab, n = ndimage.label(ndimage.binary_dilation(al, iterations=2))
    sizes = ndimage.sum(al, lab, range(1, n + 1))
    keep = np.argsort(sizes)[::-1][:2] + 1
    comps = sorted([(np.where(lab == k)[1].mean(), lab == k) for k in keep], key=lambda c: c[0])
    rgb = a[..., :3].astype(np.int16)
    lime_all = al & (rgb[..., 1] > 140) & (rgb[..., 2] < 130) & (rgb[..., 1] > rgb[..., 0] * 0.9)
    piv = {}
    for side, (_, region) in zip("LR", comps):
        leg = a.copy(); leg[~region, 3] = 0
        lime = lime_all & region
        ys, xs = np.where(lime)
        ytop, ybot = int(ys.min()), int(ys.max())
        # extension: mirror-tile the top band of real sock pixels upward
        thigh = np.zeros_like(a)
        thigh[lime] = a[lime]
        src_rows = [ytop + i for i in range(band)]
        for k in range(1, ext + 1):
            y = ytop - k
            if y < 0:
                break
            period = 2 * band
            j = (k - 1) % period
            sr = src_rows[j] if j < band else src_rows[period - 1 - j]
            row = lime[sr]
            thigh[y, row] = a[sr, row]
        # include the top 6 rows of the boot under the sock so the ankle never cracks when the foot rotates
        boot = region & al & ~lime
        by = np.where(boot)[0]
        cuff = boot & (np.arange(HERO_H)[:, None] <= ybot + 6)
        thigh[cuff] = a[cuff]
        foot = np.zeros_like(a); foot[boot] = a[boot]
        Image.fromarray(thigh, "RGBA").save(p("hero", "layers", f"P01{side}_thigh_shin.png"))
        Image.fromarray(foot, "RGBA").save(p("hero", "layers", f"P01{side}_boot_foot.png"))
        layers[f"P01{side}_thigh_shin"] = Image.fromarray(thigh, "RGBA")
        layers[f"P01{side}_boot_foot"] = Image.fromarray(foot, "RGBA")
        topx = np.where(lime[ytop])[0].mean()
        botx = np.where(lime[ybot])[0].mean()
        hip = [round(float(topx), 1), float(ytop - ext + 10)]
        ankle = [round(float(botx), 1), float(ybot)]
        knee = [round((hip[0] + ankle[0]) / 2, 1), round((hip[1] + ankle[1]) / 2, 1)]
        bys, bxs = np.where(boot)
        low = bys > by.max() - 10
        tx = bxs[low].min() if side == "L" else bxs[low].max()
        piv[f"hip_{side}"], piv[f"knee_{side}"], piv[f"ankle_{side}"] = hip, knee, ankle
        piv[f"toe_{side}"] = [float(tx), float(by.max())]
    return piv


# ---------------- V3 facial rig extraction ----------------
def _lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _soft_diff(a, b):
    d = np.abs(a[..., :3] - b[..., :3]).mean(axis=2)
    return np.maximum(d, np.abs(a[..., 3] - b[..., 3]) * 0.5)


def _save_feat(src, soft, name):
    m = soft > 0.03
    ys, xs = np.where(m)
    x0, y0 = max(0, xs.min() - 2), max(0, ys.min() - 2)
    x1, y1 = min(HERO_W, xs.max() + 3), min(HERO_H, ys.max() + 3)
    out = src.copy()
    out[..., 3] = np.clip(np.clip(soft, 0, 1) * src[..., 3], 0, 255)
    Image.fromarray(out[y0:y1, x0:x1].astype(np.uint8), "RGBA").save(p("hero", "layers", "face", name + ".png"))
    return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def extract_face(layers):
    """Diff each expression head against the clean face base inside the face rect; split into
    brows / sclera / pupils / lashes (open, closed, squint) / mouths with pixel-locked crops."""
    base = np.array(layers["P07_face_base_clean"]).astype(np.float32)
    P = {k: np.array(layers[k]).astype(np.float32) for k in
         ["P07_head_neck_hair", "P09_face_blink", "P12_face_happy_open", "P13_face_starry_awe", "P14_face_happy_squint"]}
    neu = P["P07_head_neck_hair"]
    hb = bbox(neu[..., 3])
    hh = hb[3] - hb[1]
    cx = (hb[0] + hb[2]) / 2
    rect = np.zeros((HERO_H, HERO_W), bool)
    rect[int(hb[1] + 0.15 * hh): int(hb[1] + 0.66 * hh), int(cx - 115): int(cx + 115)] = True
    d = _soft_diff(neu, base)
    m = (d > 26) & rect
    lab, n = ndimage.label(ndimage.binary_dilation(m, iterations=1))
    lum = _lum(neu)
    sat = neu[..., :3].max(axis=2) - neu[..., :3].min(axis=2)
    white = (lum > 185) & (sat < 60)
    comps = []
    for k in range(1, n + 1):
        cm = lab == k
        area = int((cm & m).sum())
        if area < 12:
            continue
        ys, xs = np.where(cm)
        comps.append({"k": k, "mask": cm, "area": area, "white": int((cm & white & m).sum()),
                      "cx": xs.mean(), "cy": ys.mean(), "box": [xs.min(), ys.min(), xs.max(), ys.max()]})
    eyes = sorted([c for c in comps if c["white"] >= 4], key=lambda c: -c["white"])[:2]
    eyes.sort(key=lambda c: c["cx"])
    soft = np.clip((d - 14) / 24, 0, 1)
    meta = {}
    used = set(c["k"] for c in eyes)
    ey_top = min(e["box"][1] for e in eyes)
    ey_bot = max(e["box"][3] for e in eyes)
    midx = (eyes[0]["cx"] + eyes[1]["cx"]) / 2
    brow_masks = {}
    leak = np.zeros_like(m)
    for side, e in zip("LR", eyes):
        eb = e["box"]
        brow = [c for c in comps if c["k"] not in used and eb[1] - 48 < c["cy"] < eb[1] + 2
                and eb[0] - 22 < c["cx"] < eb[2] + 22]
        if brow:
            bm = np.zeros_like(m)
            for c in brow:
                bm |= c["mask"]; used.add(c["k"])
            brow_masks[side] = bm
        R = e["mask"]
        w = R & white & m
        wy, wx = np.where(w)
        box = np.zeros_like(m)
        box[wy.min() - 1: wy.max() + 2, wx.min() - 1: wx.max() + 2] = True
        dark = R & (lum < 115) & m
        ball = ndimage.binary_fill_holes(ndimage.binary_closing(w | (dark & box), iterations=2)) & box
        pup = dark & ball
        pl, pn = ndimage.label(pup)
        if pn:
            ps = ndimage.sum(pup, pl, range(1, pn + 1))
            pup = pl == (np.argmax(ps) + 1)
        pup = ndimage.binary_dilation(pup, iterations=1) & ball
        med = np.median(neu[w][:, :3], axis=0)
        scl = neu.copy()
        scl[pup, :3] = med
        ball_soft = np.clip(ndimage.gaussian_filter(ball.astype(np.float32), 0.5) * 1.3, 0, 1)
        meta[f"sclera_{side}"] = _save_feat(scl, ball_soft, f"F_sclera_{side}")
        meta[f"pupil_{side}"] = _save_feat(neu, np.clip(ndimage.gaussian_filter(pup.astype(np.float32), 0.5) * 1.4, 0, 1) * ball_soft, f"F_pupil_{side}")
        meta[f"lash_{side}"] = _save_feat(neu, soft * R * (1 - ball_soft), f"F_lash_{side}")
        ex = np.zeros_like(m)
        top = eb[1] - 10
        if side in brow_masks:                       # crop strictly below the eyebrow -> no double brows
            top = max(top, int(np.where(brow_masks[side].any(axis=1))[0].max()) + 2)
        ex[top: eb[3] + 12, eb[0] - 10: eb[2] + 11] = True
        for key, nm in [("P09_face_blink", "closed"), ("P14_face_happy_squint", "squint")]:
            dd = _soft_diff(P[key], base)
            ms = (dd > 26) & ex
            ll, ln = ndimage.label(ms)                      # keep thin lash strokes, drop specks
            if ln:
                ls = ndimage.sum(ms, ll, range(1, ln + 1))
                ms = np.isin(ll, np.where(ls > 8)[0] + 1)
            meta[f"lash_{nm}_{side}"] = _save_feat(P[key], np.clip((dd - 14) / 24, 0, 1) * ndimage.binary_dilation(ms, iterations=1), f"F_lash_{nm}_{side}")
        sk = base[ex & (base[..., 3] > 200)][:, :3]
        meta[f"lid_{side}"] = [int(v) for v in np.median(sk, axis=0)]
        meta[f"eye_{side}"] = [int(wx.min() - 1), int(wy.min() - 1), int(wx.max() - wx.min() + 3), int(wy.max() - wy.min() + 3)]
    # V4: mask each brow strictly to the arch using the mirrored opposite brow; leaked bang strokes -> static
    def mirror(mask):
        ys, xs = np.where(mask)
        out = np.zeros_like(mask)
        xm = np.clip(np.round(2 * midx - xs).astype(int), 0, HERO_W - 1)
        out[ys, xm] = True
        return out
    clean = {}
    for side, other in (("L", "R"), ("R", "L")):
        if side in brow_masks and other in brow_masks:
            mir = mirror(brow_masks[other])          # slide mirrored clean brow to its best match -> isolates the arch
            bm = brow_masks[side]
            best, bdy = -1, 0
            bdx = 0
            for dy in range(-10, 11):
                for dx in range(-8, 9):
                    ov = (np.roll(np.roll(mir, dy, axis=0), dx, axis=1) & bm).sum()
                    if ov > best:
                        best, bdy, bdx = ov, dy, dx
            sm = np.roll(np.roll(mir, bdy, axis=0), bdx, axis=1)
            cols = np.where(sm.any(axis=0))[0]
            tops = np.array([np.where(sm[:, x])[0].min() for x in cols]); bots = np.array([np.where(sm[:, x])[0].max() for x in cols])
            xs_all = np.arange(HERO_W)
            tt = np.interp(xs_all, cols, tops); bt = np.interp(xs_all, cols, bots)
            yy = np.arange(HERO_H)[:, None]
            clean[side] = bm & (yy >= tt[None, :] - 1) & (yy <= bt[None, :] + 2)   # clip to the arch outline only
            if clean[side].sum() < 0.5 * brow_masks[side].sum() * 0.5:
                clean[side] = brow_masks[side]
        elif side in brow_masks:
            clean[side] = brow_masks[side]
    for side, bm in clean.items():
        leak |= brow_masks[side] & ~bm
        meta[f"brow_{side}"] = _save_feat(neu, soft * bm, f"F_brow_{side}")
    mouth = [c for c in comps if c["k"] not in used and c["cy"] > ey_bot + 25 and abs(c["cx"] - midx) < 70]
    mm = np.zeros_like(m)
    for c in mouth:
        mm |= c["mask"]; used.add(c["k"])
    meta["mouth_closed"] = _save_feat(neu, soft * mm, "F_mouth_closed")
    mys, mxs = np.where(mm)
    mbox = np.zeros_like(m)
    mbox[mys.min() - 14: mys.max() + 44, mxs.min() - 30: mxs.max() + 31] = True
    for key, nm in [("P12_face_happy_open", "open"), ("P13_face_starry_awe", "o")]:
        dd = _soft_diff(P[key], base)
        ms = ndimage.binary_opening((dd > 26) & mbox, iterations=1)
        ms = ndimage.binary_fill_holes(ndimage.binary_closing(ms, iterations=2))
        meta[f"mouth_{nm}"] = _save_feat(P[key], np.clip((dd - 14) / 24, 0, 1) * ndimage.binary_dilation(ms, iterations=1), f"F_mouth_{nm}")
    rest = leak.copy()
    for c in comps:
        if c["k"] not in used:
            rest |= c["mask"]
    if rest.any():
        meta["static"] = _save_feat(neu, soft * rest, "F_static")
    return meta


def render_face(layers, meta, pr):
    """Python mirror of the app facial rig (for QA): pr = dict(openL, openR, squint, mouthOpen, mouthO, eyeX, eyeY, star)."""
    out = layers["P07_face_base_clean"].copy()
    F = lambda n: Image.open(p("hero", "layers", "face", n + ".png")).convert("RGBA")
    def put(img, box, alpha=1.0, dx=0, dy=0, sy=1.0):
        if alpha <= 0.01:
            return
        im = img
        if sy != 1.0:
            im = im.resize((im.width, max(1, int(round(im.height * sy)))), Image.LANCZOS)
        if alpha < 1:
            a = np.array(im); a[..., 3] = (a[..., 3] * alpha).astype(np.uint8); im = Image.fromarray(a)
        layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
        layer.paste(im, (int(round(box[0] + dx)), int(round(box[1] + dy))))
        out.alpha_composite(layer)
    if "static" in meta:
        put(F("F_static"), meta["static"])
    for s in "LR":
        o = pr["open" + s] * (1 - pr["squint"])
        eb = meta[f"eye_{s}"]
        sc, sb = F(f"F_sclera_{s}"), meta[f"sclera_{s}"]
        eye = Image.new("RGBA", out.size, (0, 0, 0, 0))
        eye.paste(sc, (sb[0], sb[1]))
        mask = np.array(eye)[..., 3]
        pu, pb = F(f"F_pupil_{s}"), meta[f"pupil_{s}"]
        pl = Image.new("RGBA", out.size, (0, 0, 0, 0))
        pl.paste(pu, (int(pb[0] + pr["eyeX"] * eb[2] * 0.26), int(pb[1] + pr["eyeY"] * eb[3] * 0.18)))
        eye.alpha_composite(pl)
        ea = np.array(eye).astype(np.float32)
        if pr["star"] > 0:
            cx = pb[0] + pb[2] / 2 + pr["eyeX"] * eb[2] * 0.26 - 2; cy = pb[1] + pb[3] / 2 + pr["eyeY"] * eb[3] * 0.18 - 2
            yy, xx = np.mgrid[0:HERO_H, 0:HERO_W]
            g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 6.0)) * pr["star"]
            ea[..., 0] = ea[..., 0] * (1 - g) + 210 * g; ea[..., 1] = ea[..., 1] * (1 - g) + 255 * g; ea[..., 2] = ea[..., 2] * (1 - g) + 70 * g
        ea[..., 3] = mask
        # V4 (mirrors app): compress sclera+pupil vertically toward the lower-lid anchor instead of a flat lid clip
        if o > 0.04:
            x0, y0, w0, h0 = eb[0] - 6, eb[1] - 6, eb[2] + 12, eb[3] + 12
            crop = Image.fromarray(ea.astype(np.uint8), "RGBA").crop((x0, y0, x0 + w0, y0 + h0))
            nh = max(1, int(round(h0 * min(o, 1.03))))
            anchor = y0 + 6 + eb[3] * 0.62
            crop = crop.resize((w0, nh), Image.LANCZOS)
            layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
            layer.paste(crop, (x0, int(round(anchor - (anchor - y0) * min(o, 1.03)))))
            out.alpha_composite(layer)
        put(F(f"F_lash_{s}"), meta[f"lash_{s}"], np.clip((o - 0.2) / 0.3, 0, 1), dy=(1 - o) * eb[3] * 0.55, sy=0.6 + 0.4 * min(o, 1))
        put(F(f"F_lash_closed_{s}"), meta[f"lash_closed_{s}"], (1 - np.clip((o - 0.05) / 0.35, 0, 1)) * (1 - pr["squint"]))
        put(F(f"F_lash_squint_{s}"), meta[f"lash_squint_{s}"], pr["squint"])
        if f"brow_{s}" in meta:
            put(F(f"F_brow_{s}"), meta[f"brow_{s}"], dy=-pr.get("brow", 0) * 5 + (1 - min(o, 1)) * 2.5)
    mo, mO = pr["mouthOpen"], pr["mouthO"]
    put(F("F_mouth_closed"), meta["mouth_closed"], 1 - max(mo, mO))
    put(F("F_mouth_open"), meta["mouth_open"], mo, sy=0.6 + 0.4 * mo)
    put(F("F_mouth_o"), meta["mouth_o"], mO, sy=0.6 + 0.4 * mO)
    return out


def split_hat_v2(hat_im, orig_im, seg_path):
    """Split the hat into back (underside brim hidden by the head) and front (cone, ribbon, front brim).
    A hat pixel is 'front' where the original artwork shows the hat itself (colour matches);
    pixels the original covers with hair/face become 'back'."""
    h = np.array(hat_im).astype(np.float32)
    o = np.array(orig_im.convert("RGB")).astype(np.float32)
    vis = h[..., 3] > 128
    d = np.abs(h[..., :3] - o).mean(axis=2)
    # strict semantic gate from part_seg: yellow hat region (dilated ~3px) minus warm-peach face skin,
    # so blush patches on the cheeks can never be classified as front-of-hat
    seg = np.array(Image.open(seg_path).convert("RGB").resize((HERO_W, HERO_H), Image.NEAREST)).astype(np.int16)
    sr, sg, sb = seg[..., 0], seg[..., 1], seg[..., 2]
    hat_seg = ndimage.binary_dilation((sr > 170) & (sg > 170) & (sb < 100), iterations=3)
    face_seg = (sr > 215) & (sg > 160) & (sg < 235) & (sb > 105) & (sb < 205) & (sr - sb > 35)
    face_seg = ndimage.binary_dilation(face_seg, iterations=1)
    front = vis & (d < 38) & hat_seg & ~face_seg
    front = ndimage.binary_closing(front, iterations=3)
    front = ndimage.binary_opening(front, iterations=2)
    lab, n = ndimage.label(front)
    if n:
        sizes = ndimage.sum(front, lab, range(1, n + 1))
        front = np.isin(lab, np.where(sizes > 300)[0] + 1)
    front = ndimage.binary_fill_holes(front) & hat_seg & ~face_seg
    soft = np.clip(ndimage.gaussian_filter(front.astype(np.float32), 0.8), 0, 1)
    a = h[..., 3]
    fr = np.array(hat_im).copy()
    bk = np.array(hat_im).copy()
    fr[..., 3] = np.clip(a * soft, 0, 255).astype(np.uint8)
    bk[..., 3] = np.clip(a * (1 - soft), 0, 255).astype(np.uint8)
    return Image.fromarray(bk, "RGBA"), Image.fromarray(fr, "RGBA")


def label_font(size):
    for f in ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf",
              "/Library/Fonts/Arial.ttf"]:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                pass
    return ImageFont.load_default()


def checker(size, s=16):
    w, h = size
    im = Image.new("RGB", size, (235, 235, 235))
    d = ImageDraw.Draw(im)
    for y in range(0, h, s):
        for x in range(0, w, s):
            if (x // s + y // s) % 2:
                d.rectangle([x, y, x + s - 1, y + s - 1], fill=(205, 205, 205))
    return im


def main():
    report = {}
    # ---- hero original + perception ----
    orig = Image.open(HERO_ORIGINAL).convert("RGB").resize((HERO_W, HERO_H), Image.LANCZOS)
    orig.save(p("hero", "original.png"))
    for dst, src in PERCEPTION.items():
        im = Image.open(os.path.join(SRC, src)).convert("RGB")
        if im.size != (HERO_W, HERO_H):
            im = im.resize((HERO_W, HERO_H), Image.LANCZOS)
        im.save(p("hero", "perception", dst), quality=94)

    # ---- hero layers ----
    layers = {}
    for dst, src in HERO_LAYERS.items():
        im = ensure_rgba(os.path.join(SRC, src), (HERO_W, HERO_H), report, dst)
        im.save(p("hero", "layers", dst))
        layers[dst[:-4]] = im

    ear, ear_piv = split_earrings(layers["P10_earrings"])
    ear["L"].save(p("hero", "layers", "P10L_earring_left.png"))
    ear["R"].save(p("hero", "layers", "P10R_earring_right.png"))
    layers["P10L_earring_left"], layers["P10R_earring_right"] = ear["L"], ear["R"]

    back, front = split_sleeve_hand(layers["P04_right_sleeve_hand"])
    back.save(p("hero", "layers", "P04a_right_sleeve_back.png"))
    front.save(p("hero", "layers", "P04b_right_hand_front.png"))
    layers["P04a_right_sleeve_back"], layers["P04b_right_hand_front"] = back, front
    # V3: full shoulder-to-cuff wand sleeve replaces the detached oval cuff
    sleeve = ensure_rgba(os.path.join(SRC, FULL_SLEEVE), (HERO_W, HERO_H), report, "P04a_right_sleeve_back.png")
    sleeve.save(p("hero", "layers", "P04a_right_sleeve_back.png"))
    layers["P04a_right_sleeve_back"] = sleeve
    # V3: hanging left sleeve + independent wrist/hand
    s3a, s3b = split_sleeve_hand(layers["P03_left_sleeve_hand"])
    s3a.save(p("hero", "layers", "P03a_left_sleeve.png"))
    s3b.save(p("hero", "layers", "P03b_left_hand.png"))
    layers["P03a_left_sleeve"], layers["P03b_left_hand"] = s3a, s3b
    leg_piv = split_legs(layers)
    hb, hf, hairline = split_hat(layers["P11_witch_hat"], orig, p("hero", "perception", "part_seg.jpg"),
                                 layers["P07_head_neck_hair"])
    hb.save(p("hero", "layers", "P11a_hat_back.png"))
    hf.save(p("hero", "layers", "P11b_hat_front.png"))
    layers["P11a_hat_back"], layers["P11b_hat_front"] = hb, hf
    for k in ["P10L_earring_left", "P10R_earring_right", "P04b_right_hand_front", "P03a_left_sleeve",
              "P03b_left_hand", "P11a_hat_back", "P11b_hat_front"]:
        al = np.array(layers[k])[..., 3]
        report[k + ".png"] = {"alpha0_ratio": round(float((al == 0).mean()), 4), "matted": False,
                              "size": [HERO_W, HERO_H], "derived": True}

    # ---- pivots ----
    A = {k: np.array(v)[..., 3] for k, v in layers.items()}
    bb = {k: bbox(v) for k, v in A.items()}
    head, hat, cloak = bb["P07_head_neck_hair"], bb["P11_witch_hat"], bb["P02_cloak_body"]
    boots, bow, staff = bb["P01_boots_socks"], bb["P06_collar_bow"], bb["P05_magic_staff"]
    s3, s4 = bb["P03_left_sleeve_hand"], bb["P04a_right_sleeve_back"]
    hand = bb["P04b_right_hand_front"]

    # star: largest-width row band in the top 18% of the staff
    st = A["P05_magic_staff"] > 16
    top = staff[1]
    star_h = int((staff[3] - staff[1]) * 0.14)
    sy, sx = np.where(st[top: top + star_h])
    star_center = [round(float(sx.mean()), 1), round(float(sy.mean() + top), 1)]

    neck_y = head[3] - (head[3] - head[1]) * 0.12
    pivots = {
        "canvas": [HERO_W, HERO_H],
        "neck": [round((head[0] + head[2]) / 2, 1), round(float(neck_y), 1)],
        "hat_base": [round((head[0] + head[2]) / 2, 1), round(float(head[1] + (head[3] - head[1]) * 0.22), 1)],
        "left_earlobe": ear_piv["L"],
        "right_earlobe": ear_piv["R"],
        "collar_bow": [round((bow[0] + bow[2]) / 2, 1), round((bow[1] + bow[3]) / 2, 1)],
        # P03 hangs on the viewer-right; shoulder = its top centre
        "left_shoulder": [round(s3[0] + (s3[2] - s3[0]) * 0.3, 1), float(s3[1] + 6)],
        # full sleeve hangs from its top (shoulder seam) -> pivot near the top-right of its bbox
        "right_shoulder": [round(s4[2] - (s4[2] - s4[0]) * 0.22, 1), round(s4[1] + 14.0, 1)],
        "left_wrist": [round((bb["P03b_left_hand"][0] + bb["P03b_left_hand"][2]) / 2, 1), float(bb["P03b_left_hand"][1] + 4)],
        "hairline_y": hairline,
        "staff_grip": [round((hand[0] + hand[2]) / 2, 1), round((hand[1] + hand[3]) / 2, 1)],
        "star_center": star_center,
        "boots_ground": [round((boots[0] + boots[2]) / 2, 1), float(boots[3])],
        "bboxes": bb,
    }
    # V5 anatomical skeleton joints (hero px)
    pivots.update(leg_piv)
    cx_b = round((cloak[0] + cloak[2]) / 2, 1)
    pel = [round((leg_piv["hip_L"][0] + leg_piv["hip_R"][0]) / 2, 1), round((leg_piv["hip_L"][1] + leg_piv["hip_R"][1]) / 2 - 6, 1)]
    chest = [cx_b, round(cloak[1] + (cloak[3] - cloak[1]) * 0.12, 1)]
    sR, wR = pivots["right_shoulder"], pivots["staff_grip"]
    sL, wL = pivots["left_shoulder"], pivots["left_wrist"]
    pivots.update({
        "pelvis": pel, "chest": chest,
        "spine_mid": [round((pel[0] + chest[0]) / 2, 1), round((pel[1] + chest[1]) / 2, 1)],
        "head_center": [round((head[0] + head[2]) / 2, 1), round(head[1] + (head[3] - head[1]) * 0.42, 1)],
        "shoulder_R": sR, "wrist_R": wR, "elbow_R": [round((sR[0] + wR[0]) / 2 - 16, 1), round((sR[1] + wR[1]) / 2, 1)],
        "shoulder_L": sL, "wrist_L": wL, "elbow_L": [round((sL[0] + wL[0]) / 2 + 12, 1), round((sL[1] + wL[1]) / 2, 1)],
    })
    os.makedirs(os.path.join(ROOT, "hero", "layers", "face"), exist_ok=True)
    face_meta = extract_face(layers)
    pivots["face"] = face_meta
    with open(p("app", "rig_pivots.json"), "w") as f:
        json.dump(pivots, f, indent=2)
    with open(p("qa", "alpha_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # ---- studio layers ----
    for dst, src in SCENE_LAYERS.items():
        im = Image.open(os.path.join(SRC, src))
        if dst.endswith(".png"):
            im = ensure_rgba(os.path.join(SRC, src), (STAGE_W, STAGE_H), report, dst)
            im.save(p("scene", "layers", dst))
        else:
            im.convert("RGB").resize((STAGE_W, STAGE_H), Image.LANCZOS).save(p("scene", "layers", dst), quality=93)
    with open(p("qa", "alpha_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # ---- QA hero composite ----
    # z-order shared with app/index.html (back -> front)
    order = ["P01_boots_socks", "P11a_hat_back", "P07_head_neck_hair", "P10L_earring_left",
             "P10R_earring_right", "P02_cloak_body", "P03a_left_sleeve", "P03b_left_hand", "P04a_right_sleeve_back",
             "P05_magic_staff", "P04b_right_hand_front", "P06_collar_bow", "P11b_hat_front"]
    comp = Image.new("RGBA", (HERO_W, HERO_H), (255, 255, 255, 255))
    for k in order:
        comp.alpha_composite(layers[k])
    diff = np.abs(np.array(comp.convert("RGB")).astype(int) - np.array(orig).astype(int)).mean()
    font, fsm = label_font(34), label_font(20)
    grid_keys = ["P01_boots_socks", "P02_cloak_body", "P03a_left_sleeve", "P03b_left_hand", "P04a_right_sleeve_back",
                 "P04b_right_hand_front", "P05_magic_staff", "P06_collar_bow", "P07_head_neck_hair",
                 "P08_face_wink", "P09_face_blink", "P10L_earring_left", "P10R_earring_right", "P11a_hat_back",
                 "P11b_hat_front"]
    cw, ch = 277, 416
    cols = 5
    rows = (len(grid_keys) + cols - 1) // cols
    grid = Image.new("RGB", (cw * cols, max(HERO_H, ch * rows)), (250, 246, 240))
    for i, k in enumerate(grid_keys):
        lay = layers[k]
        b = bbox(np.array(lay)[..., 3])
        cell = checker((cw - 8, ch - 34), 12)
        crop = lay.crop((max(0, b[0] - 10), max(0, b[1] - 10), min(HERO_W, b[2] + 10), min(HERO_H, b[3] + 10)))
        crop.thumbnail((cw - 16, ch - 44), Image.LANCZOS)
        cell.paste(crop, ((cell.width - crop.width) // 2, (cell.height - crop.height) // 2), crop)
        x, y = (i % cols) * cw, (i // cols) * ch
        grid.paste(cell, (x + 4, y + 30))
        ImageDraw.Draw(grid).text((x + 6, y + 6), k, fill=(40, 30, 40), font=fsm)
    W = HERO_W * 2 + grid.width + 40
    sheet = Image.new("RGB", (W, HERO_H + 80), (255, 255, 255))
    sheet.paste(orig, (0, 80))
    sheet.paste(comp.convert("RGB"), (HERO_W + 20, 80))
    sheet.paste(grid, (HERO_W * 2 + 40, 80))
    d = ImageDraw.Draw(sheet)
    d.text((10, 20), "Original", fill=(0, 0, 0), font=font)
    d.text((HERO_W + 30, 20), f"Re-Composited RGBA Stack (mean |diff| = {diff:.2f})", fill=(0, 0, 0), font=font)
    d.text((HERO_W * 2 + 50, 20), "Layer Grid (checker = true alpha)", fill=(0, 0, 0), font=font)
    for k in ["neck", "hat_base", "left_earlobe", "right_earlobe", "collar_bow", "left_shoulder",
              "right_shoulder", "staff_grip", "star_center", "boots_ground"]:
        x, y = pivots[k]
        x += HERO_W + 20
        y += 80
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(20, 160, 60), width=3)
        d.text((x + 8, y - 10), k, fill=(20, 120, 40), font=fsm)
    sheet.save(p("qa", "qa_hero_composite.png"))
    # close-up: hat hairline + collar gem, original vs recomposite
    box = (230, 100, 680, 560)
    zoom = Image.new("RGB", (920, 510), (255, 255, 255))
    zoom.paste(orig.crop(box), (0, 50))
    zoom.paste(comp.convert("RGB").crop(box), (470, 50))
    dz = ImageDraw.Draw(zoom)
    dz.text((10, 10), "Original", fill=(0, 0, 0), font=fsm)
    dz.text((480, 10), "Recomposite (hat split + neck behind cloak)", fill=(0, 0, 0), font=fsm)
    zoom.save(p("qa", "qa_hero_hat_collar_zoom.png"))

    # ---- expression alignment (pixel-lock vs P07 neutral head) + contact strip ----
    base_a = A["P07_head_neck_hair"] > 128
    hb7 = bb["P07_head_neck_hair"]
    fx0, fy0, fx1 = hb7[0] - 10, hb7[1] - 10, hb7[2] + 10
    fy1 = hb7[1] + int((hb7[3] - hb7[1]) * 0.78)
    tile = 300
    strip = Image.new("RGB", (tile * 6 + 70, tile + 120), (255, 250, 246))
    ds = ImageDraw.Draw(strip)
    ds.text((10, 8), "6 pixel-locked expressions (IoU of alpha vs P07 neutral)", fill=(40, 20, 30), font=fsm)
    expr_report = {}
    for i, (name, k) in enumerate(EXPRESSIONS):
        a = A[k] > 128
        iou = float((a & base_a).sum() / max(1, (a | base_a).sum()))
        expr_report[k] = round(iou, 4)
        bg = Image.new("RGBA", (HERO_W, HERO_H), (255, 250, 246, 255))
        bg.alpha_composite(layers[k])
        crop = bg.crop((fx0, fy0, fx1, fy1)).convert("RGB")
        crop.thumbnail((tile, tile), Image.LANCZOS)
        x = 10 + i * (tile + 10)
        strip.paste(crop, (x + (tile - crop.width) // 2, 44 + (tile - crop.height) // 2))
        ds.text((x + 8, tile + 56), f"{name}  ({k[:3]})  IoU {iou:.3f}", fill=(60, 20, 40), font=fsm)
    strip.save(p("qa", "qa_expressions.png"))
    report["expression_alpha_iou_vs_P07"] = expr_report
    with open(p("qa", "alpha_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"expression_iou": expr_report}))

    # ---- QA studio composite ----
    S = {k: Image.open(p("scene", "layers", k)).convert("RGBA") for k in SCENE_LAYERS}
    # V3 window-portal stack: S0 sky behind the open-window room
    s1a = np.array(S["S1_room_open_window.png"])[..., 3]
    sc = S["S0_outer_sky.jpg"].copy()
    sc.alpha_composite(S["S1_room_open_window.png"])
    sc.alpha_composite(S["S2_mid_desks_props.png"])
    sc.alpha_composite(S["S3_fg_curtains_stars.png"])
    # halo check: bright near-white semi-transparent fringe pixels around the window panes
    s1 = np.array(S["S1_room_open_window.png"]).astype(np.int16)
    fringe = (s1a > 0) & (s1a < 250) & (s1[..., :3].min(axis=2) > 235)
    report["S1_room_open_window.png"]["window_alpha0_px"] = int((s1a == 0).sum())
    report["S1_room_open_window.png"]["white_halo_px"] = int(fringe.sum())
    tw, th = 960, 540
    sheet2 = Image.new("RGB", (tw * 3 + 40, th * 2 + 120), (255, 255, 255))
    tiles = [("studio_master (reference)", S["studio_master.jpg"]), ("S0+S1open+S2+S3 window-portal composite", sc),
             ("S0_outer_sky  Z=3800", S["S0_outer_sky.jpg"]), ("S1_room_open_window  Z=2400 (checker = alpha)", S["S1_room_open_window.png"]),
             ("S2_mid_desks_props  Z=1450", S["S2_mid_desks_props.png"]), ("S3_fg_curtains_stars  Z=560", S["S3_fg_curtains_stars.png"])]
    d2 = ImageDraw.Draw(sheet2)
    for i, (name, im) in enumerate(tiles):
        x, y = (i % 3) * (tw + 20), (i // 3) * (th + 60) + 50
        bg = checker((tw, th), 20)
        t = im.resize((tw, th), Image.LANCZOS)
        bg.paste(t, (0, 0), t)
        sheet2.paste(bg, (x, y))
        d2.text((x + 4, y - 40), name, fill=(0, 0, 0), font=font)
    sdiff = np.abs(np.array(sc.convert("RGB")).astype(int) - np.array(S["studio_master.jpg"].convert("RGB")).astype(int)).mean()
    d2.text((2 * (tw + 20) + 10, th + 140), f"master vs recomposite mean|diff| = {sdiff:.2f}", fill=(0, 0, 0), font=fsm)
    sheet2.save(p("qa", "qa_studio_composite.png"))

    # ---- V3 facial rig QA ----
    pose = lambda **kw: dict({"openL": 1, "openR": 1, "squint": 0, "mouthOpen": 0, "mouthO": 0, "eyeX": 0, "eyeY": 0, "star": 0, "brow": 0}, **kw)
    poses = [("Neutral Gaze Center", pose()),
             ("Look Left at Wand + Starlight", pose(eyeX=-1, eyeY=-0.3, star=1, mouthO=0.8, brow=1)),
             ("Half-Blink 50%", pose(openL=0.5, openR=0.5)),
             ("Smooth Asymmetric Wink", pose(openR=0.0, mouthOpen=0.25)),
             ("Joyful Open Laugh", pose(squint=1, mouthOpen=1, brow=1))]
    hb7 = bb["P07_head_neck_hair"]
    fbox = (hb7[0] + 10, hb7[1] + int((hb7[3] - hb7[1]) * 0.12), hb7[2] - 10, hb7[1] + int((hb7[3] - hb7[1]) * 0.7))
    fw, fh = fbox[2] - fbox[0], fbox[3] - fbox[1]
    S2X = 2
    feats = ["F_brow_L", "F_brow_R", "F_sclera_L", "F_sclera_R", "F_pupil_L", "F_pupil_R", "F_lash_L", "F_lash_R",
             "F_lash_closed_L", "F_lash_closed_R", "F_lash_squint_L", "F_lash_squint_R", "F_mouth_closed", "F_mouth_open", "F_mouth_o"]
    sheetF = Image.new("RGB", (max(6 * (fw * S2X + 16), 8 * 210) + 20, fh * S2X * 2 + 420), (255, 250, 246))
    dF = ImageDraw.Draw(sheetF)
    def face_tile(img):
        bgc = Image.new("RGBA", (HERO_W, HERO_H), (255, 250, 246, 255)); bgc.alpha_composite(img)
        return bgc.crop(fbox).resize((fw * S2X, fh * S2X), Image.LANCZOS).convert("RGB")
    sheetF.paste(face_tile(layers["P07_face_base_clean"]), (10, 40)); dF.text((10, 8), "Blank face base", fill=(40, 20, 30), font=fsm)
    sheetF.paste(face_tile(layers["P07_head_neck_hair"]), (10 + fw * S2X + 16, 40)); dF.text((10 + fw * S2X + 16, 8), "Original P07 (target)", fill=(40, 20, 30), font=fsm)
    fx = 10 + 2 * (fw * S2X + 16)
    for i, n in enumerate(feats):                    # extracted feature crops on checker
        fp = p("hero", "layers", "face", n + ".png")
        if not os.path.exists(fp):
            continue
        im = Image.open(fp).convert("RGBA")
        im = im.resize((im.width * 3, im.height * 3), Image.NEAREST)
        cell = checker((150, 110), 8); im.thumbnail((146, 96))
        cell.paste(im, ((150 - im.width) // 2, (110 - im.height) // 2), im)
        x, y = fx + (i % 5) * 160, 40 + (i // 5) * 140
        sheetF.paste(cell, (x, y)); dF.text((x, y + 112), n, fill=(60, 20, 40), font=label_font(14))
    y0 = max(fh * S2X + 110, 40 + 3 * 140 + 40)
    grown = Image.new("RGB", (sheetF.width, max(sheetF.height, y0 + fh * S2X + 90)), (255, 250, 246))
    grown.paste(sheetF, (0, 0)); sheetF = grown
    dF = ImageDraw.Draw(sheetF)
    drift = []
    for i, (name, pr) in enumerate(poses):
        img = render_face(layers, face_meta, pr)
        if i == 0:
            a1 = np.array(Image.alpha_composite(Image.new("RGBA", (HERO_W, HERO_H), (255, 255, 255, 255)), img).convert("RGB")).astype(int)
            a0 = np.array(Image.alpha_composite(Image.new("RGBA", (HERO_W, HERO_H), (255, 255, 255, 255)), layers["P07_head_neck_hair"]).convert("RGB")).astype(int)
            drift = float(np.abs(a1 - a0)[fbox[1]:fbox[3], fbox[0]:fbox[2]].mean())
        x = 10 + i * (fw * S2X + 16)
        sheetF.paste(face_tile(img), (x, y0 + 34)); dF.text((x, y0 + 6), name, fill=(40, 20, 30), font=fsm)
    dF.text((10, sheetF.height - 30), f"Neutral rig vs original P07 face mean|diff| = {drift:.2f} (pixel drift check)", fill=(40, 20, 30), font=fsm)
    sheetF.save(p("qa", "qa_facial_rig.png"))
    print(json.dumps({"face_neutral_drift": round(drift, 2), "face_features": sorted(face_meta.keys())}))
    print(json.dumps({"hero_diff": round(float(diff), 2), "studio_diff": round(float(sdiff), 2)}))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
