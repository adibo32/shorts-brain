"""Motion-graphics engine for vertical talking-head reels. Pure Python (Pillow + numpy + OpenCV), no browser.

Everything is drawn in code: kinetic words, counters, particles (money, coins, hearts, confetti, stars, emoji),
hand-drawn underlines / circles / arrows, LIVE badge, notifications, stamps, buttons with a clicking cursor,
a typing prompt bar, a stopwatch ring, a checklist, emoji pops and karaoke captions.
Frames are float32 RGB in 0..1. Sprites are premultiplied RGBA float32.
"""
import os, math, random
from functools import lru_cache
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, features

HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(HERE, '..', 'fonts')
ED = os.path.join(HERE, '..', 'assets', 'emoji')

try:
    RAQM = bool(features.check('raqm'))
except Exception:
    RAQM = False

FONTS = {'display': ('Alexandria[wght].ttf', 900), 'bold': ('Alexandria[wght].ttf', 800), 'semi': ('Alexandria[wght].ttf', 600),
         'regular': ('Alexandria[wght].ttf', 400), 'caption': ('IBMPlexSansArabic-Bold.ttf', None), 'fun': ('Lalezar-Regular.ttf', None)}

THEMES = {
    'brand': dict(a=(124, 58, 237), a2=(91, 33, 182), b=(255, 138, 0), b2=(255, 186, 73), ink=(34, 10, 58), white=(255, 255, 255),
                  soft=(240, 232, 255), money=(46, 204, 113), red=(239, 47, 70), bg1=(28, 8, 52), bg2=(86, 30, 160)),
}
T = dict(THEMES['brand'])


def set_theme(name='brand', **over):
    T.clear(); T.update(THEMES.get(name, THEMES['brand'])); T.update({k: tuple(v) for k, v in over.items()})


def col(c):
    if c is None: return None
    if isinstance(c, str): return T.get(c, (255, 255, 255))
    return tuple(c)


def isar(s): return any('؀' <= ch <= 'ۿ' for ch in s)


def _kw(s):
    if isar(s):
        if not RAQM: raise RuntimeError('Arabic needs Pillow with raqm (pip install -U pillow, or apt-get install libraqm0)')
        return dict(direction='rtl', language='ar')
    return dict(direction='ltr', language='en') if RAQM else {}


def AR(n):
    return str(n).translate(str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩'))


# ---------------------------------------------------------------- easing
def cl(x): return 0.0 if x < 0 else 1.0 if x > 1 else x
def out_cubic(x): x = cl(x); return 1 - (1 - x) ** 3
def in_out(x): x = cl(x); return x * x * (3 - 2 * x)
def out_back(x, s=1.9): x = cl(x) - 1; return 1 + (s + 1) * x ** 3 + s * x ** 2
def out_elastic(x):
    x = cl(x)
    if x in (0, 1): return x
    return 2 ** (-10 * x) * math.sin((x * 10 - 0.75) * (2 * math.pi) / 3) + 1
def out_bounce(x):
    x = cl(x); n, d = 7.5625, 2.75
    if x < 1 / d: return n * x * x
    if x < 2 / d: x -= 1.5 / d; return n * x * x + 0.75
    if x < 2.5 / d: x -= 2.25 / d; return n * x * x + 0.9375
    x -= 2.625 / d; return n * x * x + 0.984375


def life(t, t0, t1, din=0.25, dout=0.15):
    """(visible, p_in 0..1, p_out 0..1)"""
    if t < t0 or t > t1: return False, 0, 0
    return True, cl((t - t0) / din), cl((t - (t1 - dout)) / dout) if t1 - t0 > dout else 0


# ---------------------------------------------------------------- fonts / sprites
@lru_cache(maxsize=96)
def font(name, size):
    fn, w = FONTS[name]
    f = ImageFont.truetype(os.path.join(FD, fn), int(size), layout_engine=ImageFont.Layout.RAQM if RAQM else ImageFont.Layout.BASIC)
    if w:
        try:
            axes = f.get_variation_axes(); f.set_variation_by_axes([w] + [a.get('default', 0) for a in axes[1:]])
        except Exception:
            pass
    return f


def pm(rgb, a):
    a = np.clip(a, 0, 1).astype(np.float32)
    return np.dstack([rgb * a[..., None], a]).astype(np.float32)


def grad_rgb(h, w, c1, c2, horizontal=False):
    c1 = np.array(col(c1), np.float32) / 255; c2 = np.array(col(c2), np.float32) / 255
    if horizontal:
        v = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]; g = c1 * (1 - v) + c2 * v
        return np.repeat(g, h, 0)
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]; g = c1 * (1 - v) + c2 * v
    return np.repeat(g, w, 1)


@lru_cache(maxsize=600)
def text_sprite(text, fname='display', size=140, fill='white', stroke=0, stroke_fill='ink', shadow=0.55, glow=None, grad=None):
    """Premultiplied RGBA sprite of one line of text. fill: theme key / rgb; grad=(c1,c2) vertical gradient fill."""
    f = font(fname, size); kw = _kw(text)
    bb = f.getbbox(text, stroke_width=stroke, **kw)
    pad = int(size * 0.45) + stroke
    w, h = bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad
    org = (pad - bb[0], pad - bb[1])
    m = Image.new('L', (w, h), 0); ImageDraw.Draw(m).text(org, text, font=f, fill=255, **kw)
    A = np.asarray(m, np.float32) / 255
    out_rgb = np.zeros((h, w, 3), np.float32); out_a = np.zeros((h, w), np.float32)
    if glow:
        ga = np.clip(cv2.GaussianBlur(A, (0, 0), size * 0.16) * 1.6, 0, 1) * 0.85
        out_rgb = np.ones((h, w, 3), np.float32) * (np.array(col(glow), np.float32) / 255); out_a = ga
    if shadow:
        base = A
        if stroke:
            ms = Image.new('L', (w, h), 0); ImageDraw.Draw(ms).text(org, text, font=f, fill=255, stroke_width=stroke, stroke_fill=255, **kw)
            base = np.asarray(ms, np.float32) / 255
        sa = cv2.GaussianBlur(np.roll(np.roll(base, int(size * 0.05), 0), int(size * 0.02), 1), (0, 0), size * 0.07) * shadow
        out_rgb = out_rgb * (out_a[..., None]) / np.maximum(1e-6, np.maximum(out_a, sa))[..., None]
        out_a = np.maximum(out_a, sa)
    if stroke:
        ms = Image.new('L', (w, h), 0); ImageDraw.Draw(ms).text(org, text, font=f, fill=255, stroke_width=stroke, stroke_fill=255, **kw)
        S = np.asarray(ms, np.float32) / 255
        sc = np.array(col(stroke_fill), np.float32) / 255
        out_rgb = out_rgb * (1 - S[..., None]) + sc * S[..., None]; out_a = np.maximum(out_a, S)
    fc = grad_rgb(h, w, *grad) if grad else np.ones((h, w, 3), np.float32) * (np.array(col(fill), np.float32) / 255)
    out_rgb = out_rgb * (1 - A[..., None]) + fc * A[..., None]; out_a = np.maximum(out_a, A)
    return pm(out_rgb, out_a)


@lru_cache(maxsize=64)
def emoji_sprite(name, size=150):
    p = os.path.join(ED, name + '.png')
    if not os.path.exists(p): raise SystemExit(f'emoji "{name}" not found in assets/emoji (see SKILL.md for the list)')
    im = Image.open(p).convert('RGBA'); s = size / max(im.size)
    im = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    return pm(a[..., :3], a[..., 3])


def rrect_sprite(w, h, r, fill, border=0, border_col='white', shadow=0.35, grad=None, alpha=1.0):
    pad = int(max(w, h) * 0.12) + 20 if shadow else 4
    W2, H2 = w + 2 * pad, h + 2 * pad
    m = Image.new('L', (W2, H2), 0); ImageDraw.Draw(m).rounded_rectangle((pad, pad, pad + w, pad + h), r, fill=255)
    A = np.asarray(m, np.float32) / 255
    rgb = grad_rgb(H2, W2, *grad) if grad else np.ones((H2, W2, 3), np.float32) * (np.array(col(fill), np.float32) / 255)
    out_rgb = np.zeros((H2, W2, 3), np.float32); out_a = np.zeros((H2, W2), np.float32)
    if shadow:
        out_a = cv2.GaussianBlur(np.roll(A, int(h * 0.04) + 6, 0), (0, 0), max(6, h * 0.06)) * shadow
    if border:
        mb = Image.new('L', (W2, H2), 0); ImageDraw.Draw(mb).rounded_rectangle((pad - border, pad - border, pad + w + border, pad + h + border), r + border, fill=255)
        B = np.asarray(mb, np.float32) / 255; bc = np.array(col(border_col), np.float32) / 255
        out_rgb = out_rgb * (1 - B[..., None]) + bc * B[..., None]; out_a = np.maximum(out_a, B)
    out_rgb = out_rgb * (1 - A[..., None]) + rgb * A[..., None]; out_a = np.maximum(out_a, A * alpha)
    return pm(out_rgb, out_a)


# ---------------------------------------------------------------- compositing
def comp(F, spr, cx, cy, scale=1.0, rot=0.0, alpha=1.0, sx=1.0, sy=1.0):
    """Paste premultiplied sprite centred at (cx, cy). rot in degrees (positive = clockwise)."""
    if alpha <= 0.004 or scale <= 0.01: return
    s = spr; h, w = s.shape[:2]
    sx, sy = scale * sx, scale * sy
    if abs(sx - 1) > 1e-3 or abs(sy - 1) > 1e-3 or abs(rot) > 0.05:
        r = math.radians(-rot); c, si = math.cos(r), math.sin(r)
        M = np.array([[c * sx, -si * sy, 0], [si * sx, c * sy, 0]], np.float32)
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32) - [w / 2, h / 2]
        tc = corners @ M[:, :2].T
        nw = int(tc[:, 0].max() - tc[:, 0].min()) + 3; nh = int(tc[:, 1].max() - tc[:, 1].min()) + 3
        if nw < 2 or nh < 2: return
        M[0, 2] = nw / 2 - (M[0, 0] * w / 2 + M[0, 1] * h / 2); M[1, 2] = nh / 2 - (M[1, 0] * w / 2 + M[1, 1] * h / 2)
        s = cv2.warpAffine(s, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        h, w = nh, nw
    x0 = int(round(cx - w / 2)); y0 = int(round(cy - h / 2))
    H, W = F.shape[:2]
    ax0, ay0 = max(0, x0), max(0, y0); ax1, ay1 = min(W, x0 + w), min(H, y0 + h)
    if ax1 <= ax0 or ay1 <= ay0: return
    sub = s[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    a = sub[..., 3:4] * alpha
    F[ay0:ay1, ax0:ax1] = F[ay0:ay1, ax0:ax1] * (1 - a) + sub[..., :3] * alpha


def stroke_path(F, pts, p, colour, thick, alpha=1.0, glow=False):
    """Draw the first fraction p of a polyline, antialiased, with round caps."""
    if p <= 0 or len(pts) < 2: return
    pts = np.asarray(pts, np.float32)
    seg = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1)); L = seg.sum(); target = L * cl(p)
    acc = 0; keep = [pts[0]]
    for i, sl in enumerate(seg):
        if acc + sl >= target:
            f = (target - acc) / max(sl, 1e-6); keep.append(pts[i] + (pts[i + 1] - pts[i]) * f); break
        keep.append(pts[i + 1]); acc += sl
    k = np.array(keep)
    x0, y0 = k.min(0) - thick * 2 - 4; x1, y1 = k.max(0) + thick * 2 + 4
    x0, y0 = int(max(0, x0)), int(max(0, y0)); x1, y1 = int(min(F.shape[1], x1)), int(min(F.shape[0], y1))
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    q = ((k - [x0, y0]) * 4).astype(np.int32)
    cv2.polylines(m, [q], False, 255, int(thick), cv2.LINE_AA, shift=2)
    A = m.astype(np.float32) / 255 * alpha
    c = np.array(col(colour), np.float32) / 255
    if glow:
        g = cv2.GaussianBlur(A, (0, 0), thick * 0.9) * 0.6
        F[y0:y1, x0:x1] = F[y0:y1, x0:x1] * (1 - g[..., None]) + c * g[..., None]
    F[y0:y1, x0:x1] = F[y0:y1, x0:x1] * (1 - A[..., None]) + c * A[..., None]


# ---------------------------------------------------------------- shapes drawn in code
@lru_cache(maxsize=16)
def bill_sprite(w=230):
    h = int(w * 0.48); im = Image.new('RGBA', (w + 8, h + 8), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((4, 4, w + 4, h + 4), 10, fill=(64, 168, 92, 255), outline=(30, 110, 55, 255), width=4)
    d.rounded_rectangle((16, 14, w - 8, h - 6), 8, outline=(170, 230, 180, 255), width=3)
    d.ellipse((w / 2 - h * 0.28, h / 2 - h * 0.28 + 4, w / 2 + h * 0.28 + 8, h / 2 + h * 0.28 + 4), fill=(120, 205, 140, 255), outline=(30, 110, 55, 255), width=3)
    f = font('display', int(h * 0.36))
    d.text((w / 2 + 4, h / 2 + 4), '$', font=f, fill=(25, 95, 45, 255), anchor='mm')
    f2 = font('bold', int(h * 0.2))
    for (x, y) in ((30, 26), (w - 22, h - 14)):
        d.text((x, y), '100', font=f2, fill=(25, 95, 45, 255), anchor='mm')
    a = np.asarray(im, np.float32) / 255
    return pm(a[..., :3], a[..., 3])


@lru_cache(maxsize=8)
def coin_sprite(r=60):
    im = Image.new('RGBA', (2 * r + 6, 2 * r + 6), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((3, 3, 2 * r + 3, 2 * r + 3), fill=(244, 180, 32, 255), outline=(190, 120, 10, 255), width=5)
    d.ellipse((r * 0.35 + 3, r * 0.35 + 3, r * 1.65 + 3, r * 1.65 + 3), outline=(255, 222, 120, 255), width=4)
    d.text((r + 3, r + 4), '$', font=font('display', int(r * 0.9)), fill=(176, 104, 8, 255), anchor='mm')
    a = np.asarray(im, np.float32) / 255
    return pm(a[..., :3], a[..., 3])


@lru_cache(maxsize=16)
def heart_sprite(size=110, c1=(255, 77, 109), c2=(214, 22, 70)):
    s = size; t = np.linspace(0, 2 * np.pi, 200)
    x = 16 * np.sin(t) ** 3; y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    x = (x - x.min()) / (x.max() - x.min()) * (s - 8) + 4; y = (y - y.min()) / (y.max() - y.min()) * (s * 0.92 - 8) + 4
    m = Image.new('L', (s, s), 0); ImageDraw.Draw(m).polygon(list(zip(x, y)), fill=255)
    A = np.asarray(m, np.float32) / 255; rgb = grad_rgb(s, s, c1, c2)
    hl = np.zeros_like(A); cv2.ellipse(hl, (int(s * 0.32), int(s * 0.3)), (int(s * 0.1), int(s * 0.06)), -35, 0, 360, 1, -1)
    hl = cv2.GaussianBlur(hl, (0, 0), s * 0.02) * 0.6
    rgb = rgb * (1 - hl[..., None]) + hl[..., None]
    return pm(rgb, A)


@lru_cache(maxsize=16)
def star_sprite(size=90, colour=(255, 206, 60), points=4, glow=True):
    s = size; c = s / 2; pts = []
    for i in range(points * 2):
        r = c * 0.95 if i % 2 == 0 else c * 0.28
        a = math.pi * i / points - math.pi / 2; pts.append((c + r * math.cos(a), c + r * math.sin(a)))
    m = Image.new('L', (s, s), 0); ImageDraw.Draw(m).polygon(pts, fill=255)
    A = np.asarray(m, np.float32) / 255
    if glow: A = np.maximum(A, cv2.GaussianBlur(A, (0, 0), s * 0.1) * 0.8)
    return pm(np.ones((s, s, 3), np.float32) * (np.array(colour, np.float32) / 255), A)


@lru_cache(maxsize=32)
def confetti_sprite(i):
    rnd = random.Random(i); cols = [col('a'), col('b'), col('b2'), (255, 255, 255), (255, 214, 64), (255, 92, 150)]
    w, h = rnd.randint(16, 26), rnd.randint(30, 44)
    rgb = np.ones((h, w, 3), np.float32) * (np.array(cols[i % len(cols)], np.float32) / 255)
    return pm(rgb, np.ones((h, w), np.float32))


@lru_cache(maxsize=4)
def cursor_sprite(size=90):
    s = size; pts = [(0.12, 0.05), (0.12, 0.85), (0.33, 0.66), (0.5, 0.97), (0.62, 0.92), (0.45, 0.6), (0.73, 0.6)]
    P = [(x * s, y * s) for x, y in pts]
    im = Image.new('RGBA', (s, s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.polygon(P, fill=(20, 20, 20, 255)); d.line(P + [P[0]], fill=(255, 255, 255, 255), width=max(3, s // 18), joint='curve')
    a = np.asarray(im, np.float32) / 255
    return pm(a[..., :3], a[..., 3])


@lru_cache(maxsize=4)
def eye_icon(size=44):
    im = Image.new('RGBA', (size, size), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((2, size * 0.25, size - 2, size * 0.75), outline=(255, 255, 255, 255), width=4)
    d.ellipse((size * 0.36, size * 0.36, size * 0.64, size * 0.64), fill=(255, 255, 255, 255))
    a = np.asarray(im, np.float32) / 255
    return pm(a[..., :3], a[..., 3])


def fmt_count(n):
    if n >= 1_000_000: return f'{n / 1e6:.1f}M'.replace('.0M', 'M')
    if n >= 10_000: return f'{n / 1e3:.0f}K'
    if n >= 1000: return f'{n / 1e3:.1f}K'.replace('.0K', 'K')
    return str(int(n))


# ---------------------------------------------------------------- effects
def fx_word(F, t, e):
    t0, t1 = e['t0'], e['t1']; vis, pi, po = life(t, t0, t1, e.get('din', 0.28), 0.14)
    if not vis: return
    size = e.get('size', 150); fill = e.get('color', 'white')
    grad = tuple(map(lambda c: tuple(col(c)), e['grad'])) if e.get('grad') else None
    spr = text_sprite(e['text'], e.get('font', 'display'), size, tuple(col(fill)), int(e.get('stroke', size * 0.07)), tuple(col(e.get('stroke_color', 'ink'))),
                      0.6, tuple(col(e['glow'])) if e.get('glow') else None, grad)
    x, y, rot = e.get('x', 540), e.get('y', 520), e.get('rot', 0)
    anim = e.get('anim', 'pop'); sc, sx, sy, a, dx, dy, dr = 1, 1, 1, 1, 0, 0, 0
    if anim == 'pop':
        sc = 0.15 + 0.85 * out_back(pi, 2.4); dr = -10 * (1 - out_cubic(pi)); a = cl(pi * 4)
    elif anim == 'slam':
        q = cl((t - t0) / 0.16); sc = 2.6 - 1.6 * out_cubic(q); a = cl(q * 3)
        if q >= 1: sc = 1 + 0.06 * math.exp(-(t - t0 - 0.16) * 18) * math.cos((t - t0 - 0.16) * 60)
    elif anim == 'slide':
        side = e.get('from', 'right'); d = 520 * (1 - out_back(pi, 1.4)); dx = d if side == 'right' else -d if side == 'left' else 0
        dy = d if side == 'bottom' else -d if side == 'top' else 0; a = cl(pi * 3)
    elif anim == 'drop':
        dy = -420 * (1 - out_bounce(cl((t - t0) / 0.45))); a = cl(pi * 4)
    elif anim == 'stretch':
        q = cl((t - t0) / 0.35); sx = 0.35 + 0.65 * out_elastic(q); sy = 1.7 - 0.7 * out_cubic(q); a = cl(q * 4)
    if pi >= 1 and anim != 'slam':
        sc *= 1 + 0.025 * math.sin((t - t0) * 5.5)
    if po > 0:
        sc *= 1 - 0.35 * po; a *= 1 - po
    if e.get('box'):
        bw, bh = spr.shape[1] - int(size * 0.55), spr.shape[0] - int(size * 0.6)
        box = rrect_sprite(max(40, bw), max(40, bh), int(min(bw, bh) * 0.22), col(e['box']), shadow=0.4)
        comp(F, box, x + dx, y + dy, sc, rot + dr + e.get('box_rot', -2), a, sx, sy)
    comp(F, spr, x + dx, y + dy, sc, rot + dr, a, sx, sy)


def fx_counter(F, t, e):
    t0, t1 = e['t0'], e['t1']; vis, pi, po = life(t, t0, t1, 0.25, 0.15)
    if not vis: return
    dur = e.get('dur', 0.9); q = out_cubic((t - t0) / dur)
    v = e.get('from', 0) + (e['to'] - e.get('from', 0)) * q
    dec = e.get('decimals', 0); num = f'{v:,.{dec}f}' if e.get('commas', True) else f'{v:.{dec}f}'
    if e.get('digits') == 'ar': num = AR(num).replace(',', '٬')
    txt = e.get('prefix', '') + num + e.get('suffix', '')
    size = e.get('size', 190)
    spr = text_sprite(txt, 'display', size, tuple(col(e.get('color', 'b'))), int(size * 0.07), tuple(col('ink')), 0.6, tuple(col(e.get('glow', 'b'))))
    sc = 0.2 + 0.8 * out_back(pi, 2.2)
    done = (t - t0) - dur
    if done > 0: sc *= 1 + 0.14 * math.exp(-done * 9) * abs(math.cos(done * 14))
    a = cl(pi * 4) * (1 - po); sc *= 1 - 0.3 * po
    comp(F, spr, e.get('x', 540), e.get('y', 560), sc, e.get('rot', 0), a)
    if e.get('label'):
        ls = text_sprite(e['label'], 'bold', int(size * 0.32), tuple(col('white')), int(size * 0.03), tuple(col('ink')), 0.5)
        comp(F, ls, e.get('x', 540), e.get('y', 560) + size * 0.72, out_back(cl((t - t0 - 0.1) / 0.3)), 0, a)


def _particles(e):
    if '_p' in e: return e['_p']
    rnd = random.Random(e.get('seed', 7)); n = e.get('n', 26); mode = e.get('mode', 'rain'); kind = e.get('kind', 'money')
    P = []
    for i in range(n):
        p = dict(d=rnd.uniform(0, e.get('spread', 0.6)), rs=rnd.uniform(-260, 260), r0=rnd.uniform(-40, 40), s=rnd.uniform(0.6, 1.15),
                 ph=rnd.uniform(0, 6.28), fl=rnd.uniform(5, 11), i=i, k=rnd.randrange(1000))
        if mode == 'rain':
            p.update(x=rnd.uniform(40, 1040), y=rnd.uniform(-420, -80), vx=rnd.uniform(-60, 60), vy=rnd.uniform(700, 1150), sw=rnd.uniform(20, 70))
        elif mode == 'burst':
            ang = rnd.uniform(0, 2 * math.pi) if e.get('angle') is None else math.radians(e['angle'] + rnd.uniform(-35, 35))
            sp = rnd.uniform(700, 1500) * e.get('power', 1.0)
            p.update(x=e.get('x', 540), y=e.get('y', 800), vx=math.cos(ang) * sp, vy=math.sin(ang) * sp - 500, sw=0)
        else:  # float up
            p.update(x=e.get('x', 900) + rnd.uniform(-60, 60), y=e.get('y', 1500), vx=rnd.uniform(-40, 40), vy=-rnd.uniform(320, 520), sw=rnd.uniform(25, 55))
        P.append(p)
    e['_p'] = P
    return P


def _psprite(e, p):
    kind = e.get('kind', 'money'); sz = e.get('size', 1.0)
    if kind == 'money': return bill_sprite(int(210 * sz))
    if kind == 'coins': return coin_sprite(int(54 * sz))
    if kind == 'hearts': return heart_sprite(int(100 * sz))
    if kind == 'stars': return star_sprite(int(80 * sz), (255, 206, 60) if p['k'] % 3 else tuple(col('b2')))
    if kind == 'confetti': return confetti_sprite(p['k'] % 18)
    if kind == 'emoji':
        names = e.get('emoji', ['fire']); return emoji_sprite(names[p['k'] % len(names)], int(120 * sz))
    return star_sprite(60)


def fx_particles(F, t, e):
    t0 = e['t0']; dur = e.get('dur', 2.2); tend = e.get('t1', 1e9)
    if t < t0 or t > t0 + dur + e.get('spread', 0.6) + 0.1 or t > tend: return
    kill = cl((tend - t) / 0.2)
    mode = e.get('mode', 'rain'); kind = e.get('kind', 'money')
    for p in _particles(e):
        tt = t - t0 - p['d']
        if tt < 0 or tt > dur: continue
        if mode == 'rain':
            x = p['x'] + p['vx'] * tt + p['sw'] * math.sin(p['ph'] + tt * 3); y = p['y'] + p['vy'] * tt
        elif mode == 'burst':
            drag = math.exp(-tt * 1.6); x = p['x'] + p['vx'] * (1 - drag) / 1.6; y = p['y'] + p['vy'] * (1 - drag) / 1.6 + 900 * tt * tt
        else:
            x = p['x'] + p['vx'] * tt + p['sw'] * math.sin(p['ph'] + tt * 4); y = p['y'] + p['vy'] * tt
        a = cl(tt / 0.12) * cl((dur - tt) / 0.35) * kill
        sc = p['s'] * (0.5 + 0.5 * cl(tt / 0.4) if mode == 'float' else 1)
        sy = 1
        if kind in ('money', 'confetti', 'coins'): sy = max(0.18, abs(math.cos(p['ph'] + tt * p['fl'])))
        comp(F, _psprite(e, p), x, y, sc, p['r0'] + p['rs'] * tt * (0.3 if kind == 'hearts' else 1), a, 1, sy)


def _wobble_path(pts, amp, seed):
    rnd = random.Random(seed); out = []
    for i, (x, y) in enumerate(pts):
        out.append((x + rnd.uniform(-amp, amp), y + rnd.uniform(-amp, amp)))
    return out


def fx_underline(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], e.get('dur', 0.25), 0.15)
    if not vis: return
    x0, x1, y = e['x0'], e['x1'], e['y']; n = 24
    pts = [(x0 + (x1 - x0) * i / n, y + 7 * math.sin(i * 0.9) * (i % 2)) for i in range(n + 1)]
    stroke_path(F, pts, out_cubic(pi), e.get('color', 'b'), e.get('thick', 20), 1 - po, glow=True)


def fx_circle(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], e.get('dur', 0.42), 0.15)
    if not vis: return
    cx, cy, rx, ry = e['x'], e['y'], e.get('rx', 220), e.get('ry', 120); n = 90; a0 = math.radians(-110)
    pts = []
    for i in range(n + 1):
        a = a0 + math.radians(395) * i / n; k = 1 + 0.06 * i / n
        pts.append((cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)))
    stroke_path(F, pts, out_cubic(pi), e.get('color', 'b'), e.get('thick', 14), 1 - po, glow=True)


def fx_arrow(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], e.get('dur', 0.38), 0.15)
    if not vis: return
    x0, y0, x1, y1 = e['x0'], e['y0'], e['x1'], e['y1']; b = e.get('bend', 0.3)
    mx, my = (x0 + x1) / 2 - (y1 - y0) * b, (y0 + y1) / 2 + (x1 - x0) * b
    pts = [((1 - s) ** 2 * x0 + 2 * (1 - s) * s * mx + s * s * x1, (1 - s) ** 2 * y0 + 2 * (1 - s) * s * my + s * s * y1) for s in np.linspace(0, 1, 50)]
    th = e.get('thick', 14); c = e.get('color', 'b'); p = out_cubic(pi)
    stroke_path(F, pts, p, c, th, 1 - po, glow=True)
    if p > 0.82:
        q = cl((p - 0.82) / 0.18); ex, ey = pts[-1]; px, py = pts[-6]; ang = math.atan2(ey - py, ex - px); L = 52 * q
        for da in (2.55, -2.55):
            stroke_path(F, [(ex, ey), (ex + L * math.cos(ang + da), ey + L * math.sin(ang + da))], 1, c, th, 1 - po)


def fx_live(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], 0.35, 0.2)
    if not vis: return
    k = e.get('scale', 1.35)
    x, y = e.get('x', 60), e.get('y', 150); dx = -520 * (1 - out_back(pi, 1.3)) - 520 * po; a = 1 - po
    pw, ph = int(150 * k), int(64 * k)
    comp(F, rrect_sprite(pw, ph, int(14 * k), 'red', shadow=0.3), x + pw / 2 + dx, y, 1, 0, a)
    comp(F, text_sprite('LIVE', 'display', int(36 * k), (255, 255, 255), 0, 'ink', 0), x + pw * 0.63 + dx, y, 1, 0, a)
    pulse = 0.6 + 0.4 * math.sin((t - e['t0']) * 7)
    comp(F, star_sprite(int(28 * k), (255, 255, 255), 16, False), x + pw * 0.22 + dx, y, 0.75, 0, a * pulse)
    q = cl((t - e['t0']) / e.get('dur', 2.0)); n = e.get('from', 120) + (e.get('to', 5400) - e.get('from', 120)) * out_cubic(q)
    vt = text_sprite(fmt_count(n), 'bold', int(34 * k), (255, 255, 255), 0, 'ink', 0)
    tw = vt.shape[1] - 2 * int(34 * k * 0.45); bw = int(tw + 78 * k)
    bx = x + pw + 14 * k + dx
    comp(F, rrect_sprite(bw, ph, int(14 * k), (0, 0, 0), shadow=0, alpha=0.55), bx + bw / 2, y, 1, 0, a)
    comp(F, eye_icon(int(40 * k)), bx + 34 * k, y, 1, 0, a)
    comp(F, vt, bx + 60 * k + tw / 2, y, 1, 0, a)


def fx_notif(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], 0.42, 0.25)
    if not vis: return
    y = e.get('y', 190); dy = -360 * (1 - out_back(pi, 1.2)) - 360 * in_out(po)
    card = rrect_sprite(940, 180, 46, (255, 255, 255), shadow=0.45)
    comp(F, card, 540, y + dy, 1, 0, 1)
    ic = rrect_sprite(112, 112, 30, 'a', shadow=0, grad=('b', 'a'))
    comp(F, ic, 160, y + dy, 1, 0, 1)
    comp(F, emoji_sprite(e.get('icon', 'heart'), 70), 160, y + dy, 1, 0, 1)
    tt = text_sprite(e.get('title', ''), 'bold', 40, tuple(col('ink')), 0, 'ink', 0)
    bt = text_sprite(e.get('text', ''), 'regular', 36, (70, 60, 90), 0, 'ink', 0)
    rtl = isar(e.get('title', '') + e.get('text', ''))
    if rtl:
        comp(F, tt, 920 - tt.shape[1] / 2 + 40, y - 30 + dy); comp(F, bt, 920 - bt.shape[1] / 2 + 36, y + 30 + dy)
    else:
        comp(F, tt, 245 + tt.shape[1] / 2 - 40, y - 30 + dy); comp(F, bt, 245 + bt.shape[1] / 2 - 36, y + 30 + dy)
    nw = text_sprite('now' if not rtl else 'الآن', 'semi', 28, (140, 130, 160), 0, 'ink', 0)
    comp(F, nw, 960 - nw.shape[1] / 2 + 20 if not rtl else 250, y - 52 + dy)


def fx_emoji(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], 0.3, 0.15)
    if not vis: return
    spr = emoji_sprite(e['name'], e.get('size', 180))
    sc = (0.1 + 0.9 * out_back(pi, 2.6)) * (1 - 0.4 * po); a = cl(pi * 4) * (1 - po)
    bob = 12 * math.sin((t - e['t0']) * 4.2) if pi >= 1 else 0
    comp(F, spr, e.get('x', 820), e.get('y', 420) + bob, sc, e.get('rot', 0) + 6 * math.sin((t - e['t0']) * 3.1), a)


def fx_stamp(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], 0.16, 0.15)
    if not vis: return
    size = e.get('size', 130); c = col(e.get('color', 'b'))
    ts = text_sprite(e['text'], 'display', size, c, 0, 'ink', 0)
    w, h = ts.shape[1] - int(size * 0.7), ts.shape[0] - int(size * 0.8)
    m = Image.new('L', (w + 80, h + 80), 0); d = ImageDraw.Draw(m)
    d.rounded_rectangle((10, 10, w + 70, h + 70), 26, outline=255, width=12); d.rounded_rectangle((26, 26, w + 54, h + 54), 18, outline=255, width=4)
    A = np.asarray(m, np.float32) / 255; frame = pm(np.ones(A.shape + (3,), np.float32) * (np.array(c, np.float32) / 255), A)
    q = cl((t - e['t0']) / 0.16); sc = 2.2 - 1.2 * out_cubic(q); a = cl(q * 2.5) * (1 - po)
    if q >= 1: sc = 1 + 0.05 * math.exp(-(t - e['t0'] - 0.16) * 16) * math.cos((t - e['t0']) * 50)
    x, y, rot = e.get('x', 540), e.get('y', 600), e.get('rot', -12)
    comp(F, frame, x, y, sc, rot, a * 0.95); comp(F, ts, x, y, sc, rot, a)


def fx_button(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], 0.3, 0.2)
    if not vis: return
    x, y = e.get('x', 540), e.get('y', 760); ck = e.get('click', e['t0'] + 0.9)
    ts = text_sprite(e['text'], 'bold', e.get('size', 84), (255, 255, 255), 0, 'ink', 0)
    bw = ts.shape[1] - int(e.get('size', 84) * 0.9) + 140; bh = int(e.get('size', 84) * 1.9)
    btn = rrect_sprite(bw, bh, bh // 2, 'a', shadow=0.45, grad=('a', 'b'), border=6, border_col=(255, 255, 255))
    press = 1 - 0.1 * math.exp(-((t - ck) / 0.07) ** 2) if t >= ck - 0.2 else 1
    sc = (0.2 + 0.8 * out_back(pi, 2)) * press * (1 - 0.3 * po); a = cl(pi * 3) * (1 - po)
    comp(F, btn, x, y, sc, 0, a); comp(F, ts, x, y, sc, 0, a)
    if t >= ck:
        r = (t - ck) / 0.45
        if r < 1:
            ring = np.zeros((420, 420), np.float32); cv2.circle(ring, (210, 210), int(40 + 160 * out_cubic(r)), 1, 10, cv2.LINE_AA)
            comp(F, pm(np.ones((420, 420, 3), np.float32), ring), x + bw * 0.25, y + bh * 0.1, 1, 0, (1 - r) * 0.9)
    # cursor glides in and clicks
    c0 = (x + bw * 0.25 + 260, y + 420); c1 = (x + bw * 0.25, y + bh * 0.1)
    q = in_out((t - (ck - 0.55)) / 0.5)
    cxy = (c0[0] + (c1[0] - c0[0]) * q, c0[1] + (c1[1] - c0[1]) * q)
    csc = 1 - 0.15 * math.exp(-((t - ck) / 0.06) ** 2)
    if t > ck - 0.6: comp(F, cursor_sprite(96), cxy[0] + 30, cxy[1] + 40, csc, 0, a)


def fx_typebar(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], 0.3, 0.2)
    if not vis: return
    x, y, w = e.get('x', 540), e.get('y', 760), e.get('w', 900); h = 130
    sc = (0.3 + 0.7 * out_back(pi, 1.6)) * (1 - 0.2 * po); a = cl(pi * 3) * (1 - po)
    bar = rrect_sprite(w, h, 40, (255, 255, 255), shadow=0.45, border=5, border_col='a')
    comp(F, bar, x, y, sc, 0, a)
    txt = e['text']; cps = e.get('cps', len(txt) / max(0.3, e.get('dur', 1.2)))
    n = int(max(0, t - e['t0'] - 0.25) * cps); shown = txt[:min(len(txt), n)]
    if e.get('label'):
        lb = text_sprite(e['label'], 'bold', 34, (255, 255, 255), 0, 'ink', 0)
        lw = lb.shape[1] - 20; chip = rrect_sprite(lw + 30, 58, 18, 'b', shadow=0.2)
        lx = x - w / 2 + lw / 2 + 40 if not isar(txt) else x + w / 2 - lw / 2 - 40
        comp(F, chip, lx, y - h / 2 - 10, sc, 0, a); comp(F, lb, lx, y - h / 2 - 10, sc, 0, a)
    if shown:
        ts = text_sprite(shown, 'semi', 50, tuple(col('ink')), 0, 'ink', 0)
        tw = ts.shape[1] - 40
        if tw > w - 80:  # keep the end visible
            pass
        tx = x - w / 2 + 40 + tw / 2 if not isar(txt) else x + w / 2 - 40 - tw / 2
        comp(F, ts, tx, y + 4, sc, 0, a)
        cx = x - w / 2 + 40 + tw + 10 if not isar(txt) else x + w / 2 - 40 - tw - 10
    else:
        cx = x - w / 2 + 50 if not isar(txt) else x + w / 2 - 50
    if int((t - e['t0']) * 2.4) % 2 == 0 or n < len(txt):
        caret = rrect_sprite(6, 60, 3, 'a', shadow=0); comp(F, caret, cx, y + 4, sc, 0, a)


def fx_timer(F, t, e):
    vis, pi, po = life(t, e['t0'], e['t1'], 0.3, 0.2)
    if not vis: return
    x, y, R = e.get('x', 540), e.get('y', 600), e.get('r', 150)
    sc = (0.2 + 0.8 * out_back(pi, 2)) * (1 - 0.3 * po); a = cl(pi * 3) * (1 - po)
    q = out_cubic((t - e['t0'] - 0.15) / e.get('dur', 1.2))
    S = 2 * R + 60; base = np.zeros((S, S), np.float32)
    cv2.circle(base, (S // 2, S // 2), R, 1, -1, cv2.LINE_AA)
    disc = pm(np.ones((S, S, 3), np.float32) * (np.array(col('ink'), np.float32) / 255), base * 0.82)
    comp(F, disc, x, y, sc, 0, a)
    ring = np.zeros((S, S), np.float32); cv2.circle(ring, (S // 2, S // 2), R - 14, 0.25, 16, cv2.LINE_AA)
    comp(F, pm(np.ones((S, S, 3), np.float32), ring), x, y, sc, 0, a)
    arc = np.zeros((S * 2, S * 2), np.uint8)
    cv2.ellipse(arc, (S, S), (2 * (R - 14), 2 * (R - 14)), -90, 0, 360 * q, 255, 32, cv2.LINE_AA)
    arc = cv2.resize(arc, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rgb = grad_rgb(S, S, 'b2', 'b', horizontal=True)
    comp(F, pm(rgb, arc), x, y, sc, 0, a)
    v = e.get('from', 0) + (e.get('to', 60) - e.get('from', 0)) * q
    txt = f'{int(v) // 60}:{int(v) % 60:02d}'
    ts = text_sprite(txt, 'display', int(R * 0.55), (255, 255, 255), 0, 'ink', 0)
    comp(F, ts, x, y, sc, 0, a)
    if e.get('label'):
        ls = text_sprite(e['label'], 'bold', int(R * 0.36), tuple(col('white')), int(R * 0.03), tuple(col('ink')), 0.5)
        comp(F, ls, x, y + R + R * 0.38, sc, 0, a)


def fx_checklist(F, t, e):
    t1 = e['t1']; items = e['items']; x, y, size = e.get('x', 540), e.get('y', 600), e.get('size', 70)
    if t < items[0]['t'] or t > t1: return
    po = cl((t - (t1 - 0.2)) / 0.2); gap = size * 1.65
    rtl = any(isar(it['text']) for it in items)
    for i, it in enumerate(items):
        tt = t - it['t']
        if tt < 0: continue
        q = out_back(cl(tt / 0.3), 1.8); a = cl(tt / 0.1) * (1 - po)
        yy = y + i * gap
        ts = text_sprite(it['text'], 'bold', size, (255, 255, 255), int(size * 0.07), tuple(col('ink')), 0.5)
        box_x = x + 330 if rtl else x - 330
        circ = np.zeros((130, 130), np.float32); cv2.circle(circ, (65, 65), 46, 1, -1, cv2.LINE_AA)
        comp(F, pm(np.ones((130, 130, 3), np.float32) * (np.array(col('b'), np.float32) / 255), circ), box_x, yy, q, 0, a)
        ck = cl((tt - 0.12) / 0.2)
        stroke_path(F, [(box_x - 20, yy + 2), (box_x - 5, yy + 18), (box_x + 22, yy - 16)], ck, 'white', 10, a)
        tx = box_x - 80 - (ts.shape[1] - size) / 2 if rtl else box_x + 80 + (ts.shape[1] - size) / 2
        comp(F, ts, tx + (40 if rtl else -40) * (1 - q), yy, 1, 0, a)


def fx_flash(F, t, e):
    dt = t - e['t']; d = e.get('dur', 0.12)
    if 0 <= dt <= d:
        k = (1 - dt / d) * e.get('strength', 0.45); c = np.array(col(e.get('color', 'white')), np.float32) / 255
        F *= (1 - k); F += c * k


EFFECTS = {'word': fx_word, 'counter': fx_counter, 'particles': fx_particles, 'underline': fx_underline, 'circle': fx_circle,
           'arrow': fx_arrow, 'live': fx_live, 'notif': fx_notif, 'emoji': fx_emoji, 'stamp': fx_stamp, 'button': fx_button,
           'typebar': fx_typebar, 'timer': fx_timer, 'checklist': fx_checklist, 'flash': fx_flash}

# sound for each effect: (name, offset seconds, gain dB)
SFX_FOR = {'word': {'pop': ('pop', 0, -10), 'slam': ('impact', 0.1, -9), 'slide': ('whoosh', -0.05, -14), 'drop': ('bubble', 0.15, -12), 'stretch': ('boing', 0, -13)},
           'counter': ('tick_roll', 0, -16), 'particles': {'money': ('kaching', 0, -11), 'coins': ('kaching', 0, -11), 'hearts': ('bubbles', 0, -15),
                                                         'confetti': ('party', 0, -13), 'stars': ('sparkle', 0, -14), 'emoji': ('bubbles', 0, -15)},
           'underline': ('swipe', 0, -16), 'circle': ('scribble', 0, -16), 'arrow': ('swipe', 0, -16), 'live': ('pop', 0, -13), 'notif': ('ding', 0.1, -11),
           'emoji': ('pop', 0, -12), 'stamp': ('impact', 0.12, -9), 'button': ('click', None, -9), 'typebar': ('typing', 0.25, -16),
           'timer': ('tick_roll', 0.15, -17), 'checklist': ('pop', None, -12), 'flash': None}


def sfx_cues(ev):
    """List of (time, name, gain_db) for one effect, unless the event says "sfx": false or names its own sound."""
    ty = ev['type']
    if ev.get('sfx') is False: return []
    t0 = ev.get('t0', ev.get('t', 0))
    if isinstance(ev.get('sfx'), str): return [(t0, ev['sfx'], ev.get('sfx_db', -12))]
    spec = SFX_FOR.get(ty)
    if spec is None: return []
    if isinstance(spec, dict):
        key = ev.get('anim', 'pop') if ty == 'word' else ev.get('kind', 'money')
        spec = spec.get(key)
        if spec is None: return []
    name, off, db = spec
    if ty == 'button': return [(ev.get('click', t0 + 0.9), name, db)]
    if ty == 'checklist': return [(it['t'], name, db) for it in ev['items']]
    if ty == 'counter': return [(t0, name, db), (t0 + ev.get('dur', 0.9), 'ding', -13)]
    if ty == 'timer': return [(t0 + 0.15, name, db), (t0 + 0.15 + ev.get('dur', 1.2), 'ding', -13)]
    if ty == 'typebar':
        return [(t0 + 0.25, name, db)]
    return [(t0 + off, name, db)]


# ---------------------------------------------------------------- karaoke captions
def caption_chunks(words, max_words=3, gap=0.35):
    """words: [[w, t0, t1], ...] -> list of chunks [[(w,t0,t1),...], ...]"""
    out, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w[1] - cur[-1][2] > gap):
            out.append(cur); cur = []
        cur.append(tuple(w[:3]))
        if w[0].rstrip()[-1:] in '.،,!?؟' or (len(w) > 3 and w[3]):
            out.append(cur); cur = []
    if cur: out.append(cur)
    return out


def draw_captions(F, t, chunks, y=1500, size=72, hide=(), dark=False):
    for h0, h1 in hide:
        if h0 <= t <= h1: return
    for i, ch in enumerate(chunks):
        s = ch[0][1] - 0.08; nxt = chunks[i + 1][0][1] - 0.08 if i + 1 < len(chunks) else 1e9
        e = min(ch[-1][2] + 0.35, nxt)
        if not (s <= t < e): continue
        rtl = any(isar(w[0]) for w in ch)
        sprs = []
        for w, a, b in ch:
            txt = w.replace('_', ' ')
            active = a <= t < b + 0.05
            if dark:
                c = T.get('b3', col('b')) if active else col('ink')
                sp = text_sprite(txt, 'caption', size, tuple(c), 0, 'ink', 0.0)
            else:
                c = col('b') if active else (255, 255, 255)
                sp = text_sprite(txt, 'caption', size, tuple(c), int(size * 0.11), tuple(col('ink')), 0.55)
            sprs.append((sp, active, t >= a))
        pad = int(size * 0.45) + (0 if dark else int(size * 0.11)); space = size * 0.28
        widths = [sp.shape[1] - 2 * pad for sp, _, _ in sprs]; total = sum(widths) + space * (len(sprs) - 1)
        x = 540 + total / 2 if rtl else 540 - total / 2
        pin = out_back(cl((t - s) / 0.18), 1.6)
        for (sp, active, said), wdt in zip(sprs, widths):
            cx = x - wdt / 2 if rtl else x + wdt / 2
            sc = pin * (1.12 if active else 1.0)
            comp(F, sp, cx, y - (8 if active else 0), sc, 0, 1.0 if said or active else (0.55 if dark else 0.85))
            x = x - wdt - space if rtl else x + wdt + space
        return


# ---------------------------------------------------------------- camera / layout / look
def cam_params(t, cams, W, H):
    z, cx, cy, sx, sy, rot, blur = 1.0, W / 2, H / 2, 0.0, 0.0, 0.0, 0
    for c in cams:
        ty = c['type']
        if ty == 'punch':
            t0, d = c['t'], c.get('dur', 0.9)
            if t0 - 0.01 <= t <= t0 + d + 0.3:
                ramp_in = out_cubic((t - t0) / 0.12); ramp_out = in_out((t - t0 - d) / 0.3)
                k = ramp_in * (1 - ramp_out); zz = 1 + (c.get('zoom', 1.22) - 1) * k
                if zz > z: z = zz; cx = W / 2 + (c.get('x', W / 2) - W / 2) * k; cy = H / 2 + (c.get('y', H * 0.4) - H / 2) * k
        elif ty == 'shake':
            t0, d = c['t'], c.get('dur', 0.3)
            if t0 <= t <= t0 + d:
                k = (1 - (t - t0) / d) * c.get('amp', 16)
                sx += k * math.sin(t * 97); sy += k * math.cos(t * 83); rot += k * 0.05 * math.sin(t * 71)
        elif ty == 'whip':
            t0 = c['t']
            if t0 - 0.12 <= t <= t0 + 0.12:
                k = 1 - abs(t - t0) / 0.12; z = max(z, 1 + 0.25 * k); blur = max(blur, int(60 * k)); sx += c.get('dir', 1) * 120 * (t - t0) / 0.12
        elif ty == 'drift':
            t0, t1 = c['t0'], c['t1']
            if t0 <= t <= t1:
                zz = 1 + c.get('amount', 0.05) * (t - t0) / max(0.1, t1 - t0)
                if zz > z: z = zz
    return z, cx, cy, sx, sy, rot, blur


def apply_camera(frame, t, cams):
    H, W = frame.shape[:2]
    z, cx, cy, sx, sy, rot, blur = cam_params(t, cams, W, H)
    if abs(z - 1) < 1e-3 and abs(sx) < 0.3 and abs(sy) < 0.3 and abs(rot) < 0.01 and blur == 0: return frame
    M = cv2.getRotationMatrix2D((cx, cy), rot, z); M[0, 2] += (W / 2 - cx) * 0 + sx; M[1, 2] += sy
    # keep the focus point where it is but never show borders
    out = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if blur > 1:
        k = np.zeros((1, blur), np.float32); k[0, :] = 1 / blur
        out = cv2.filter2D(out, -1, k)
    return out


@lru_cache(maxsize=2)
def background(W, H):
    g = grad_rgb(H, W, 'bg1', 'bg2')
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for (bx, by, r, c, s) in ((0.15, 0.2, 520, 'b', 0.45), (0.9, 0.75, 620, 'a', 0.5), (0.5, 1.0, 700, 'b', 0.25)):
        d = np.exp(-(((xx - bx * W) ** 2 + (yy - by * H) ** 2) / (2 * r * r)))[..., None] * s
        g = g * (1 - d) + (np.array(col(c), np.float32) / 255) * d
    grid = ((xx % 60 < 2) | (yy % 60 < 2)).astype(np.float32)[..., None] * 0.05
    return np.clip(g + grid, 0, 1).astype(np.float32)


def card_layout(F_video, t, cards):
    """If a 'card' layout is active, shrink the video into a rounded card over the brand background."""
    for c in cards:
        vis, pi, po = life(t, c['t0'], c['t1'], 0.35, 0.35)
        if not vis: continue
        k = out_cubic(pi) * (1 - in_out(po))
        if k <= 0.001: return F_video
        H, W = F_video.shape[:2]
        sc = 1 - (1 - c.get('scale', 0.76)) * k; rot = c.get('rot', -3) * k; dy = c.get('y', -60) * k
        bg = background(W, H).copy()
        r = int(60 * k)
        mask = np.zeros((H, W), np.uint8); cv2.rectangle(mask, (0, 0), (W, H), 255, -1)
        if r > 0:
            mask[:] = 0; cv2.rectangle(mask, (r, 0), (W - r, H), 255, -1); cv2.rectangle(mask, (0, r), (W, H - r), 255, -1)
            for (px, py) in ((r, r), (W - r, r), (r, H - r), (W - r, H - r)): cv2.circle(mask, (px, py), r, 255, -1, cv2.LINE_AA)
        A = mask.astype(np.float32) / 255
        border = int(14 * k)
        spr = np.dstack([F_video * A[..., None], A])
        if border:
            big = cv2.dilate(A, np.ones((border * 2 + 1, border * 2 + 1), np.uint8))
            spr = np.dstack([F_video * A[..., None] + (big - A)[..., None] * 1.0, np.maximum(A, big)])
        sh = cv2.GaussianBlur(cv2.resize(spr[..., 3], (W // 4, H // 4)), (0, 0), 10)
        sh = cv2.resize(sh, (W, H)) * 0.55 * k
        shp = pm(np.zeros((H, W, 3), np.float32), sh)
        comp(bg, shp, W / 2 + 10, H / 2 + dy + 30, sc, rot, 1)
        comp(bg, spr.astype(np.float32), W / 2, H / 2 + dy, sc, rot, 1)
        return bg
    return F_video


def grade(F, strength=1.0):
    if strength <= 0: return F
    m = F.mean(axis=2, keepdims=True)
    F = m + (F - m) * (1 + 0.14 * strength)
    F = 0.5 + (F - 0.5) * (1 + 0.08 * strength)
    H, W = F.shape[:2]
    v = _vignette(W, H)
    return np.clip(F * (1 - 0.22 * strength * v[..., None]), 0, 1)


@lru_cache(maxsize=2)
def _vignette(W, H):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H * 0.45) / (H * 0.62)) ** 2)
    return np.clip(d - 0.55, 0, 1) ** 1.6


def progress_bar(F, t, total):
    W = F.shape[1]; w = int(W * cl(t / max(0.1, total)))
    if w < 2: return
    F[18:30, :w] = grad_rgb(12, w, 'a', 'b', horizontal=True)
