"""Editorial look: big magazine words BEHIND the person, a framed poster on the wall, floating photo cards,
a hand-drawn line wipe, a glowing "scan" of the body, and a studio canvas that shows the raw clip next to the edit.

These effects need the person matte (matte.py). render.py computes it every frame and fills CTX before drawing.
Layers: 'behind' = between the wall and the person, 'video' = over the person (inside the card when the studio is on),
'screen' = over everything, in screen coordinates.
"""
import math, random
from functools import lru_cache
import numpy as np, cv2
from PIL import Image, ImageDraw
import mg
from mg import (cl, out_cubic, in_out, out_back, life, col, isar, font, text_sprite, rrect_sprite, comp, stroke_path, pm,
                star_sprite, emoji_sprite, grad_rgb)

CTX = {}          # per-frame context: alpha (H,W float), frame (BGR uint8 after camera), raw (BGR uint8), W, H
DEFAULT_LAYER = {'title': 'behind', 'poster': 'behind', 'halftone': 'behind', 'photos': 'video', 'line': 'video',
                 'scan': 'video', 'chip': 'video', 'broll': 'video'}

mg.THEMES['brand'].update(b3=(234, 88, 12), c1=(248, 245, 252), c2=(236, 230, 246), mute=(120, 108, 140), pill=(30, 16, 46),
                          star=(255, 186, 73), blob1=(255, 186, 73), blob2=(214, 198, 255), scan=(124, 58, 237), scan_light=(196, 176, 255),
                          scan_bg=(14, 7, 26))
# warm editorial palette: rust words with a light-to-dark shade, white/grey canvas, beige star, dark pills, cyan scan
mg.THEMES['terracotta'] = dict(a=(184, 82, 42), a2=(132, 52, 24), b=(226, 104, 52), b2=(244, 170, 120), b3=(200, 86, 40), ink=(30, 26, 24),
                               white=(255, 255, 255), soft=(250, 238, 228), money=(46, 204, 113), red=(229, 57, 53), bg1=(40, 24, 18),
                               bg2=(120, 60, 36), c1=(253, 253, 253), c2=(226, 226, 226), mute=(130, 120, 112), pill=(34, 30, 28),
                               star=(236, 224, 210), title1=(216, 114, 66), title2=(122, 44, 16), radial=1,
                               scan=(40, 150, 235), scan_light=(150, 235, 255), scan_bg=(16, 10, 8))
THEME_DEFAULTS = mg.THEMES['brand']


def tc(k):
    """theme colour with a fallback to the brand theme for keys the active theme does not set"""
    return mg.T.get(k, THEME_DEFAULTS.get(k))


# ---------------------------------------------------------------- helpers
def shear(spr, k):
    """Italic look: slant a premultiplied sprite by k (x shift per pixel of height)."""
    if abs(k) < 1e-3: return spr
    h, w = spr.shape[:2]; ext = int(abs(k) * h) + 2
    M = np.array([[1, k, ext / 2 - k * h / 2], [0, 1, 0]], np.float32)
    return cv2.warpAffine(spr, M, (w + ext, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _pad(size, stroke=0): return int(size * 0.45) + stroke


@lru_cache(maxsize=64)
def _title_base(text, fname, size, colour, shadow, grad=None):
    return text_sprite(text, fname, size, colour, 0, 'ink', shadow, None, grad)


def letter_edges(text, fname, size):
    """x positions (inside the text sprite) where each letter ends, for typing a Latin word letter by letter."""
    f = font(fname, size); bb = f.getbbox(text); pad = _pad(size)
    return [pad - bb[0] + f.getlength(text[:i + 1]) for i in range(len(text))]


def reveal(spr, x_edge, rtl, soft=10):
    """Keep only the part of the sprite before x_edge (from the left, or from the right when rtl)."""
    h, w = spr.shape[:2]
    xs = np.arange(w, dtype=np.float32)
    m = np.clip((x_edge - xs) / soft + 0.5, 0, 1) if not rtl else np.clip((xs - (w - x_edge)) / soft + 0.5, 0, 1)
    return spr * m[None, :, None]


def text_box(text, fname, size):
    """(width, height) of the ink of one line of text."""
    f = font(fname, size); bb = f.getbbox(text, **mg._kw(text)); return bb[2] - bb[0], bb[3] - bb[1]


# ---------------------------------------------------------------- placement (called by render.py before rendering)
def place_title(e, masks, W=1080, H=1920):
    """Choose size and centre for a title so it sits behind the person but stays readable.
    masks: low-res person masks (h, w) sampled over the title's time. Writes e['_x'], e['_y'], e['_size']."""
    M = np.max(np.stack(masks), 0).astype(np.float32); mh, mw = M.shape; s = W / mw
    zone = e.get('zone', 'top')
    y0, y1, ypref = {'top': (235, 900, 290), 'middle': (560, 1320, 900), 'bottom': (1000, 1480, 1250)}.get(zone, (235, 900, 290))
    if 'y_range' in e: y0, y1 = e['y_range']; ypref = e.get('y_pref', (y0 + y1) / 2)
    target = e.get('cover', 0.07); cmax = e.get('cover_max', 0.3)
    fname = e.get('font', 'display'); txt = _display_text(e, final=True)
    best = None
    for size in range(int(e.get('size_max', 320)), int(e.get('size_min', 110)) - 1, -10):
        spr = _title_base(txt, fname, size, (255, 255, 255), 0.0)
        A = spr[..., 3]
        if e.get('skew', _default_skew(txt)): A = shear(spr, e.get('skew', _default_skew(txt)))[..., 3]
        aw, ah = A.shape[1], A.shape[0]
        ink_w, ink_h = text_box(txt, fname, size)
        if ink_w > W - 90: continue
        k = cv2.resize(A, (max(1, int(aw / s)), max(1, int(ah / s))), interpolation=cv2.INTER_AREA)
        k = k / max(1e-6, k.sum())
        cov = cv2.filter2D(M, -1, k, anchor=(k.shape[1] // 2, k.shape[0] // 2), borderType=cv2.BORDER_CONSTANT)
        yy, xx = np.mgrid[0:mh, 0:mw].astype(np.float32) * s
        ok = (xx - ink_w / 2 >= 45) & (xx + ink_w / 2 <= W - 45) & (yy >= y0) & (yy <= y1) & (cov <= cmax)
        if not ok.any(): continue
        score = np.abs(cov - target) * 3 + np.abs(yy - ypref) / H + np.abs(xx - W / 2) / W * 0.6
        score[~ok] = 1e9
        iy, ix = np.unravel_index(np.argmin(score), score.shape)
        best = (size, float(xx[iy, ix]), float(yy[iy, ix]), float(cov[iy, ix])); break
    if best is None:
        for size in range(int(e.get('size_max', 320)), 59, -10):
            if text_box(txt, fname, size)[0] <= W - 90: break
        best = (size, W / 2, ypref, -1)
    e['_size'], e['_x'], e['_y'] = best[0], best[1], best[2]
    return best


def _default_skew(txt): return 0.0 if isar(txt) else -0.16


def _display_text(e, t=None, final=False):
    c = e.get('count')
    if c:
        if final: v = max(abs(c.get('to', 0)), abs(c.get('from', 1000)))
        else:
            q = out_cubic(cl((t - e['t0'] - c.get('delay', 0.05)) / c.get('dur', 0.9)))
            v = c.get('from', 1000) + (c.get('to', 0) - c.get('from', 1000)) * q
        return f"{c.get('prefix', '')}{int(round(v))}{c.get('suffix', '')}"
    return e['text']


# ---------------------------------------------------------------- effects
def _pixels(F, cx, cy, t, t0, seed, n=8, spread=90, alpha=1.0):
    rnd = random.Random(seed)
    cols = ['b', 'b2', 'a', 'a2', tc('soft')]
    for i in range(n):
        x = cx + rnd.uniform(-spread, spread); y = cy + rnd.uniform(-spread * 0.6, spread * 0.6)
        s = rnd.choice([12, 16, 20, 26, 30])
        ph = rnd.uniform(0, 6.28); sp = rnd.uniform(9, 16)
        on = (math.sin((t - t0) * sp + ph) > -0.2)
        if not on: continue
        c = col(rnd.choice(cols))
        sq = np.ones((s, s, 3), np.float32) * (np.array(c, np.float32) / 255)
        comp(F, pm(sq, np.ones((s, s), np.float32)), x, y, 1, 0, alpha * rnd.uniform(0.6, 1.0))


def fx_title(F, t, e):
    t0, t1 = e['t0'], e['t1']
    if t < t0 or t > t1: return
    txt = _display_text(e, t)
    rtl = isar(txt)
    size = int(e.get('_size', e.get('size', 220))); fname = e.get('font', 'display')
    x, y = e.get('_x', e.get('x', 540)), e.get('_y', e.get('y', 430))
    grad = None
    if e.get('color'): colour = tuple(col(e['color']))
    elif mg.T.get('title1'): colour = tuple(mg.T['title2']); grad = (tuple(mg.T['title1']), tuple(mg.T['title2']))
    else: colour = tuple(col('a2' if rtl else 'b3'))
    if e.get('grad'): grad = tuple(tuple(col(c)) for c in e['grad'])
    spr = _title_base(txt, fname, size, colour, e.get('shadow', 0.12), grad)
    din = e.get('din', 0.5 if not e.get('count') else 0.2); anim = e.get('anim', 'wipe' if rtl or e.get('count') else 'type')
    q = cl((t - t0) / din)
    h, w = spr.shape[:2]; pad = _pad(size)
    edge_x = None
    if anim == 'type' and not rtl:
        edges = letter_edges(txt, fname, size); n = len(edges)
        i = min(n - 1, int(q * n)) if q < 1 else n - 1
        xe = edges[i] if q < 1 else w
        part = reveal(spr, xe + 2, False, 3); edge_x = xe
    elif anim == 'wipe':
        xe = pad * 0.6 + (w - pad * 1.2) * out_cubic(q) if q < 1 else w
        part = reveal(spr, xe, rtl, 18); edge_x = (w - xe) if rtl else xe
    else:
        part = spr
    a, sc = 1.0, 1.0
    if anim == 'pop': sc = 0.4 + 0.6 * out_back(q, 2.0); a = cl(q * 3)
    out = e.get('out', 'dissolve'); dout = e.get('dout', 0.3)
    po = cl((t - (t1 - dout)) / dout) if t1 - t0 > dout else 0
    if po > 0:
        if out == 'dissolve': a *= 1 - in_out(po); sc *= 1 + 0.05 * po
        elif out == 'wipe':
            part = reveal(part, w * (1 - in_out(po)), not rtl, 18)
    sk = e.get('skew', _default_skew(txt))
    drift = e.get('drift', 0.025) * (t - t0) / max(0.5, t1 - t0)
    comp(F, shear(part, sk), x, y, sc * (1 + drift), 0, a)
    # small pre / post lines
    ink_w, ink_h = text_box(txt, fname, size)
    used = []
    for key in ('pre', 'post'):
        sub = e.get(key)
        if not sub: continue
        if isinstance(sub, str): sub = {'text': sub}
        st = sub.get('t', t0 + (0.12 if key == 'pre' else din * 0.8))
        if t < st: continue
        qa = out_cubic(cl((t - st) / 0.25))
        ck = '_pos_' + key
        if ck not in e: e[ck] = _place_sub(e, key, sub, x, y, ink_w, ink_h, size, rtl, used)
        used.append(e[ck][3])
        mode, sx, sy, _, ss = e[ck]
        if mode == 'plain':
            sp = text_sprite(sub['text'], sub.get('font', 'bold'), ss, tuple(col(sub.get('color', 'a' if mg.T.get('title1') else ('ink' if rtl else 'b3')))), 0, 'ink', 0.0)
            comp(F, sp, sx, sy + 14 * (1 - qa), 1, 0, a * qa)
        else:
            dark = key == 'pre'
            FRONT.append(lambda G, sub=sub, sx=sx, sy=sy, ss=ss, dark=dark, al=a * qa, sc=0.6 + 0.4 * out_back(cl((t - st) / 0.3), 1.8):
                         _pill(G, sub['text'], ss, sx, sy, dark, al, sc, sub.get('color')))
    if e.get('pixels', True) and t - t0 < din + 0.7:
        side = 1 if rtl else -1
        px = x + side * (ink_w / 2 - 10); py = y - ink_h / 2 - 20
        _pixels(F, px, py, t, t0, sum(map(ord, txt)) % 997, 7, 70, a * (1 - cl((t - t0 - din - 0.3) / 0.4)))
        if edge_x is not None and q < 1:
            ex = x - w / 2 + edge_x
            _pixels(F, ex, y, t, t0, 7 + int(q * 9), 4, 40, a)
    st = e.get('strike')
    if st and t >= st['t']:
        qs = cl((t - st['t']) / st.get('dur', 0.3)); half = ink_w / 2 + 25
        rnd = random.Random(5)
        pts = [(x + (half if rtl else -half) * (1 - 2 * i / 10), y + rnd.uniform(-8, 8) - 4 + 18 * (i / 10 - 0.5)) for i in range(11)]
        stroke_path(F, pts, qs, st.get('color', 'red'), st.get('thick', max(12, size // 9)), a)


FRONT = []        # drawings that must sit in front of the person (filled by behind-layer effects, drawn by render.py)


def _pill_sprite(text, ss, dark, colour=None):
    ts = text_sprite(text, 'bold', ss, (255, 255, 255) if dark else tuple(col('ink')), 0, 'ink', 0)
    tw, th = ts.shape[1] - 2 * _pad(ss), ts.shape[0] - 2 * _pad(ss)
    bw, bh = int(tw + ss * 1.1), int(ss * 1.75)
    bg = col(colour) if colour else ((tc('pill') if mg.T.get('title1') else col('b3')) if dark else (255, 255, 255))
    return _rr(bw, bh, bh // 2, tuple(bg), 0.28), ts, bw, bh


def _pill(F, text, ss, x, y, dark, alpha, sc=1.0, colour=None):
    box, ts, bw, bh = _pill_sprite(text, ss, dark, colour)
    comp(F, box, x, y, sc, 0, alpha); comp(F, ts, x, y, sc, 0, alpha)


def _cover(A, x, y, w, h):
    if A is None: return 0.0
    y0, y1 = int(max(0, y - h / 2)), int(min(A.shape[0], y + h / 2)); x0, x1 = int(max(0, x - w / 2)), int(min(A.shape[1], x + w / 2))
    return float(A[y0:y1, x0:x1].mean()) if (y1 > y0 and x1 > x0) else 1.0


def _place_sub(e, key, sub, x, y, ink_w, ink_h, size, rtl, used):
    """Plain small text next to the title when that spot is free wall; otherwise a pill in front of the person
    on a corner of the title, choosing the corner that covers the person least."""
    A = CTX.get('alpha')
    ss = int(sub.get('size', max(44, size * 0.21)))
    sp = text_sprite(sub['text'], sub.get('font', 'bold'), ss, (0, 0, 0), 0, 'ink', 0.0)
    sw = sp.shape[1] - 2 * _pad(ss)
    ys = []
    yu = y - (ink_h / 2 + ss * 0.75)
    if key == 'pre' and yu - ss * 0.6 > e.get('top_margin', 60): ys.append(yu)
    ys.append(y + ink_h / 2 + ss * 0.75)
    best = None
    for sy in ys:
        for j, sx in enumerate([x + ink_w / 2 - sw / 2, x - ink_w / 2 + sw / 2]):
            if sx - sw / 2 < 30 or sx + sw / 2 > 1050: continue
            c = _cover(A, sx, sy, sw + 70, ss * 1.2 + 60) + (0 if (j == 0) == rtl else 0.03)
            if best is None or c < best[0]: best = (c, sx, sy)
    if best and best[0] < e.get('plain_max', 0.02): return ('plain', best[1], best[2], 'plain', ss)
    ps = int(sub.get('pill_size', max(32, size * 0.13)))
    _, _, bw, bh = _pill_sprite(sub['text'], ps, key == 'pre')
    corners = {'tr': (x + ink_w / 2 - bw / 2 + 10, y - ink_h / 2 + bh * 0.1), 'tl': (x - ink_w / 2 + bw / 2 - 10, y - ink_h / 2 + bh * 0.1),
               'br': (x + ink_w / 2 - bw / 2 + 10, y + ink_h / 2 + bh * 0.25), 'bl': (x - ink_w / 2 + bw / 2 - 10, y + ink_h / 2 + bh * 0.25)}
    order = (['tr', 'tl', 'br', 'bl'] if rtl else ['tl', 'tr', 'bl', 'br']) if key == 'pre' else (['br', 'bl', 'tr', 'tl'] if rtl else ['bl', 'br', 'tl', 'tr'])
    best = None
    for j, name in enumerate(order):
        if name in used: continue
        cx, cy = corners[name]
        cx = min(max(cx, bw / 2 + 25), 1055 - bw / 2)
        if cy - bh / 2 < e.get('top_margin', 60) - 20: continue
        c = _cover(A, cx, cy, bw, bh) + 0.025 * j
        if best is None or c < best[0]: best = (c, cx, cy, name)
    if best is None: best = (0, x, y + ink_h / 2 + bh * 0.3, 'c')
    return ('pill', best[1], best[2], best[3], ps)


def _still(e):
    """RGB float image (and matte) for a poster/photo source prepared by render.py."""
    return e.get('_img'), e.get('_matte')


@lru_cache(maxsize=4)
def _halftone(r, colour):
    S = 2 * r + 4; yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); d = np.sqrt((xx - S / 2) ** 2 + (yy - S / 2) ** 2) / r
    step = 22; gx = (xx % step) - step / 2; gy = (yy % step) - step / 2
    rad = np.clip(1 - d, 0, 1) * step * 0.42
    A = np.clip(rad - np.sqrt(gx ** 2 + gy ** 2) + 0.5, 0, 1) * (d < 1)
    return pm(np.ones((S, S, 3), np.float32) * (np.array(colour, np.float32) / 255), A * 0.75)


def _framed(img, w, h, r, border, border_col, mat=0, mat_col=(255, 255, 255)):
    """Premultiplied sprite: picture fitted (cover) into w x h with rounded corners, a mat and a thin border."""
    ih, iw = img.shape[:2]; s = max(w / iw, h / ih)
    im = cv2.resize(img, (int(iw * s) + 1, int(ih * s) + 1), interpolation=cv2.INTER_AREA)
    oy, ox = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2; im = im[oy:oy + h, ox:ox + w]
    TW, TH = w + 2 * (mat + border), h + 2 * (mat + border)
    base = rrect_sprite(TW, TH, r + mat + border, border_col, shadow=0.38)
    pad = (base.shape[1] - TW) // 2
    out = base.copy()
    if mat:
        ms = rrect_sprite(w + 2 * mat, h + 2 * mat, r + mat, mat_col, shadow=0)
        p2 = (ms.shape[1] - (w + 2 * mat)) // 2
        y0 = pad + border - p2; x0 = pad + border - p2
        a = ms[..., 3:4]; out[y0:y0 + ms.shape[0], x0:x0 + ms.shape[1]] = out[y0:y0 + ms.shape[0], x0:x0 + ms.shape[1]] * (1 - a) + ms
    m = Image.new('L', (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=255)
    A = np.asarray(m, np.float32)[..., None] / 255
    y0 = pad + border + mat; x0 = pad + border + mat
    out[y0:y0 + h, x0:x0 + w, :3] = out[y0:y0 + h, x0:x0 + w, :3] * (1 - A) + im * A
    out[y0:y0 + h, x0:x0 + w, 3:] = np.maximum(out[y0:y0 + h, x0:x0 + w, 3:], A)
    return out


_SPR = {}


def fx_poster(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], 0.45, 0.25)
    if not vis: return
    x, y, w, h = e.get('x', 760), e.get('y', 520), e.get('w', 300), e.get('h', 400)
    key = ('poster', id(e))
    if key not in _SPR:
        img, mat = _still(e)
        if img is None: return
        if e.get('cutout', True) and mat is not None:
            fill = grad_rgb(img.shape[0], img.shape[1], e.get('fill1', (255, 236, 214)), e.get('fill2', (255, 205, 160)))
            img = img * mat[..., None] + fill * (1 - mat[..., None])
        _SPR[key] = _framed(img, w, h, 22, 6, tuple(col(e.get('border', 'b'))), e.get('mat', 0))
    spr = _SPR[key]
    a = cl(pi * 2.5) * (1 - po)
    if e.get('halftone', True):
        hq = out_cubic(cl((t - e['t0']) / 0.35))
        comp(F, _halftone(int(max(w, h) * 0.85), tuple(col(e.get('dots', 'b')))), x - w * 0.18, y - h * 0.05, 0.5 + 0.5 * hq, 0, a * 0.9)
    sc = 0.86 + 0.14 * out_back(cl((t - e['t0'] - 0.08) / 0.4), 1.6)
    comp(F, spr, x, y, sc, e.get('rot', 0), a * cl((t - e['t0'] - 0.08) / 0.12))


def fx_broll(F, t, e):
    """A still picture over the video while she says the matching words: slow push-in, quick zoom-in entrance."""
    t0, t1 = e['t0'], e['t1']
    if not (t0 <= t <= t1): return
    H, W = F.shape[:2]
    key = ('broll', id(e))
    if key not in _SPR:
        img = e.get('_img')
        if img is None: return
        ih, iw = img.shape[:2]; s = max(W * 1.12 / iw, H * 1.12 / ih)
        _SPR[key] = cv2.resize(img, (int(iw * s) + 2, int(ih * s) + 2), interpolation=cv2.INTER_AREA)
    B = _SPR[key]; bh, bw = B.shape[:2]
    q = (t - t0) / max(0.1, t1 - t0)
    zin = out_cubic(cl((t - t0) / 0.22))
    z = (1.0 + e.get('push', 0.07) * q) * (1.12 - 0.1 * zin) / 1.12        # crop fraction of the enlarged picture
    vw = bw / 1.12 / z; vh = vw * H / W
    if vh > bh: vh = bh; vw = vh * W / H
    if vw > bw: vw = bw; vh = vw * H / W
    fx, fy = e.get('focus', (0.5, 0.5))
    cx = min(max(bw * fx, vw / 2), bw - vw / 2); cy = min(max(bh * fy, vh / 2), bh - vh / 2)
    x0, y0 = int(cx - vw / 2), int(cy - vh / 2)
    crop = B[max(0, y0):y0 + int(vh), max(0, x0):x0 + int(vw)]
    img = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
    a = cl((t - t0) / 0.1) * (1 - cl((t - (t1 - e.get('dout', 0.08))) / e.get('dout', 0.08)))
    F[:] = F * (1 - a) + img * a


def fx_photos(F, t, e):
    for j, ph in enumerate(e['items']):
        ts = ph.get('t', e['t0'] + 0.12 * j)
        vis, pi, po = life(t, ts, e['t1'], 0.35, 0.2)
        if not vis: continue
        key = ('photo', id(e), j)
        if key not in _SPR:
            img = ph.get('_img')
            if img is None: continue
            _SPR[key] = _framed(img, ph.get('w', 230), ph.get('h', 290), 14, 8, (255, 255, 255))
        sc = 0.2 + 0.8 * out_back(pi, 1.8); a = cl(pi * 3) * (1 - po)
        fl = 8 * math.sin((t - ts) * 2.4 + j)
        comp(F, _SPR[key], ph['x'], ph['y'] + fl, sc * (1 - 0.2 * po), ph.get('rot', (-6, 5, -3, 7)[j % 4]), a)


def fx_line(F, t, e):
    t0, d = e['t'], e.get('dur', 0.5)
    if not (t0 <= t <= t0 + d): return
    q = (t - t0) / d
    head = out_cubic(cl(q / 0.62)); tail = in_out(cl((q - 0.3) / 0.7))
    H, W = F.shape[:2]; x = e.get('x', W * 0.5); amp = e.get('amp', 70)
    ys = np.linspace(-60, H + 60, 160)
    xs = x + amp * np.sin(ys / H * math.pi * e.get('waves', 2.3) + 0.6) + 25 * np.sin(ys / 97)
    pts = np.stack([xs, ys], 1)
    i0, i1 = int(tail * 159), int(head * 159)
    if i1 - i0 < 2: return
    stroke_path(F, pts[i0:i1 + 1], 1, (0, 0, 0), e.get('thick', 14) + 6, 0.12)
    stroke_path(F, pts[i0:i1 + 1], 1, e.get('color', 'white'), e.get('thick', 14), 1)


def fx_scan(F, t, e):
    """Glowing pixel silhouette of the person on a dark screen. mode 'in' starts on it, 'mid' goes real -> scan -> real."""
    t0, t1 = e['t0'], e['t1']
    if not (t0 <= t <= t1): return
    A = CTX.get('alpha'); fr = CTX.get('frame')
    if A is None or fr is None: return
    q = (t - t0) / max(0.05, t1 - t0); mode = e.get('mode', 'mid')
    if mode == 'in': k = 1 - in_out(cl((q - 0.45) / 0.55))
    else: k = in_out(cl(q / 0.25)) * (1 - in_out(cl((q - 0.6) / 0.4)))
    if k <= 0.002: return
    H, W = F.shape[:2]
    cell = e.get('cell', 14)
    L = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    sm = (W // cell, H // cell)
    Ls = cv2.resize(L, sm, interpolation=cv2.INTER_AREA); As = cv2.resize(A, sm, interpolation=cv2.INTER_AREA)
    Ls = cv2.resize(Ls, (W, H), interpolation=cv2.INTER_NEAREST); As = cv2.resize(As, (W, H), interpolation=cv2.INTER_NEAREST)
    c1 = np.array(col(e.get('color', tc('scan'))), np.float32) / 255; c2 = np.array(e.get('light', tc('scan_light')), np.float32) / 255
    sil = (c1 * (1 - Ls[..., None]) + c2 * Ls[..., None]) * (0.45 + 0.9 * Ls[..., None])
    glow = cv2.GaussianBlur(As, (0, 0), 28)[..., None] * c1 * 0.9
    lines = (0.82 + 0.18 * np.sin(np.arange(H, dtype=np.float32) * 0.9 + t * 40))[:, None, None]
    bg = np.array(e.get('bg', tc('scan_bg')), np.float32) / 255
    S = bg + glow + (sil * lines - bg) * As[..., None]
    sweep = int(cl((t - t0) / max(0.05, t1 - t0)) * H)
    if 0 < sweep < H:
        S[max(0, sweep - 4):sweep + 4] += c2 * 0.5
    F[:] = F * (1 - k) + np.clip(S, 0, 1) * k


def fx_chip(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], 0.3, 0.2)
    if not vis: return
    dark = e.get('style', 'dark') == 'dark'
    size = e.get('size', 34)
    ts = text_sprite(e['text'], e.get('font', 'bold'), size, (255, 255, 255) if dark else tuple(col('ink')), 0, 'ink', 0)
    tw = ts.shape[1] - 2 * _pad(size)
    icon = e.get('icon'); iw = int(size * 1.25) if icon else 0
    bw, bh = int(tw + iw + size * 1.3), int(size * 1.9)
    box = _rr(bw, bh, bh // 2, tuple(tc('pill')) if dark else (255, 255, 255), 0.3)
    x, y = e.get('x', 540), e.get('y', 220)
    dy = -40 * (1 - out_back(pi, 1.6)); a = cl(pi * 3) * (1 - po)
    sc = 1 - 0.15 * po
    comp(F, box, x, y + dy, sc, e.get('rot', 0), a)
    rtl = isar(e['text'])
    tx = x - iw / 2 if rtl else x + iw / 2
    comp(F, ts, tx, y + dy, sc, e.get('rot', 0), a)
    if icon:
        ix = x + bw / 2 - size * 0.95 if rtl else x - bw / 2 + size * 0.95
        if icon == 'dot':
            d = int(size * 0.55); sq = rrect_sprite(d, d, d // 2, 'red', shadow=0)
            comp(F, sq, ix, y + dy, sc * (0.85 + 0.15 * math.sin(t * 7)), 0, a)
        elif icon == 'spark':
            comp(F, star_sprite(int(size * 1.3), col('b'), 4, False), ix, y + dy, sc, 10 * math.sin(t * 2), a)
        else:
            comp(F, emoji_sprite(icon, int(size * 1.15)), ix, y + dy, sc, 0, a)


# ---------------------------------------------------------------- studio canvas (raw next to edit)
@lru_cache(maxsize=2)
def _canvas(W, H, key=None):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if mg.T.get('radial'):
        d = np.clip(np.sqrt(((xx - W * 0.55) / (W * 0.75)) ** 2 + ((yy - H * 0.45) / (H * 0.7)) ** 2), 0, 1)[..., None] ** 1.6
        c1 = np.array(tc('c1'), np.float32) / 255; c2 = np.array(tc('c2'), np.float32) / 255
        return (c1 * (1 - d) + c2 * d).astype(np.float32)
    g = grad_rgb(H, W, 'c1', 'c2')
    for (bx, by, r, c, s) in ((0.85, 0.15, 520, tc('blob1'), 0.16), (0.1, 0.85, 620, tc('blob2'), 0.3)):
        d = np.exp(-(((xx - bx * W) ** 2 + (yy - by * H) ** 2) / (2 * r * r)))[..., None] * s
        g = g * (1 - d) + (np.array(col(c), np.float32) / 255) * d
    return g.astype(np.float32)


@lru_cache(maxsize=4)
def _big_star(size, colour):
    return star_sprite(size, colour, 4, False)


@lru_cache(maxsize=8)
def _round_mask(w, h, r):
    m = Image.new('L', (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=255)
    return np.asarray(m, np.float32) / 255


def _rounded(img, r):
    h, w = img.shape[:2]
    return pm(img, _round_mask(w, h, int(r)))


@lru_cache(maxsize=16)
def _rr(w, h, r, fill, shadow, alpha=1.0):
    return rrect_sprite(w, h, r, fill, shadow=shadow, alpha=alpha)


def studio(F_video, t, st, raw_bgr=None):
    """Shrink the edited video into a card on a light canvas, with the raw clip (grey) beside it."""
    vis, pi, po = life(t, st['t0'], st['t1'], st.get('din', 0.5), st.get('dout', 0.4))
    if not vis: return F_video, 0.0
    k = out_cubic(pi) * (1 - in_out(po))
    if k <= 0.002: return F_video, 0.0
    H, W = F_video.shape[:2]
    bg = _canvas(W, H, mg.T.get('c2')).copy()
    comp(bg, _big_star(1500, tuple(tc('star'))), W * 0.52, H * 0.44, 1, (t * 6) % 360, (0.55 if mg.T.get('radial') else 0.22) * k)
    s_end = st.get('scale', 0.6); cx_end, cy_end = st.get('x', 612), st.get('y', 815)
    # raw card first (behind)
    if raw_bgr is not None and st.get('raw', True):
        rk = out_cubic(cl((t - st['t0'] - 0.12) / 0.45)) * (1 - in_out(po))
        if rk > 0.01:
            rs = st.get('raw_scale', 0.285); rw, rh = int(W * rs), int(H * rs)
            g = cv2.cvtColor(cv2.resize(raw_bgr, (rw, rh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
            g = 0.12 + g * 0.82
            spr = _rounded(np.repeat(g[..., None], 3, 2), 26)
            border = _rr(rw + 10, rh + 10, 30, (255, 255, 255), 0.3)
            rx, ry = st.get('raw_x', 200) - 260 * (1 - rk), st.get('raw_y', 700)
            comp(bg, border, rx, ry, 1, st.get('raw_rot', -3), rk)
            comp(bg, spr, rx, ry, 1, st.get('raw_rot', -3), rk)
            lab = st.get('raw_label', 'الخام')
            if lab: fx_chip(bg, t, dict(text=lab, t0=st['t0'] + 0.3, t1=st['t1'], x=rx, y=ry - rh / 2 - 46, style='light', icon='dot', size=28))
    s = 1 - (1 - s_end) * k; cx = W / 2 + (cx_end - W / 2) * k; cy = H / 2 + (cy_end - H / 2) * k
    r = int(46 * k / max(s, 0.3))
    card = _rounded(F_video, r) if r > 0 else pm(F_video, np.ones((H, W), np.float32))
    if k > 0.02:
        sh = _rr(int(W * s) // 4 * 4, int(H * s) // 4 * 4, int(46 * k), (0, 0, 0), round(0.45 * k, 2), 0.0)
        comp(bg, sh, cx, cy + 10, 1, st.get('rot', 0) * k, 1)
        bd = _rr(int(W * s) // 4 * 4 + 12, int(H * s) // 4 * 4 + 12, int(46 * k) + 6, (255, 255, 255), 0)
        comp(bg, bd, cx, cy, 1, st.get('rot', 0) * k, k)
    comp(bg, card, cx, cy, s, st.get('rot', 0) * k, 1)
    if st.get('pill'):
        fx_chip(bg, t, dict(text=st['pill'], t0=st['t0'] + 0.35, t1=st['t1'], x=cx_end, y=cy_end - H * s_end / 2 - 60, style='dark', icon='spark', size=32))
    return bg, k


mg.EFFECTS.update({'title': fx_title, 'poster': fx_poster, 'photos': fx_photos, 'line': fx_line, 'scan': fx_scan, 'chip': fx_chip,
                   'broll': fx_broll})
mg.SFX_FOR.update({'broll': ('whoosh', -0.05, -15), 'title': None, 'poster': ('pop', 0.05, -14), 'photos': None, 'line': ('whoosh', 0, -15), 'scan': ('sparkle', 0, -13),
                   'chip': ('pop', 0, -16)})


def title_sfx(ev):
    """Typing ticks for a typed word, a soft swipe for a wiped one."""
    if ev.get('sfx') is False: return []
    if isinstance(ev.get('sfx'), str): return [(ev['t0'], ev['sfx'], ev.get('sfx_db', -14))]
    txt = ev.get('text', '')
    if ev.get('count'): return [(ev['t0'], 'tick_roll', -17)]
    if isar(txt) or ev.get('anim') == 'wipe': return [(ev['t0'], 'swipe', -15)]
    n = len(txt); din = ev.get('din', 0.5)
    return [(ev['t0'] + din * i / n, 'tick', -17) for i in range(n)]


def photos_sfx(ev):
    return [(ph.get('t', ev['t0'] + 0.12 * j), 'pop', -15) for j, ph in enumerate(ev['items'])]
