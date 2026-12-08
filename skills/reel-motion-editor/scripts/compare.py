"""Before / after video: the raw clip in a small card, the edited clip in a big card, on the brand background.

  python3 compare.py --raw cut.mp4 --edit edited.mp4 --out before_after.mp4
         [--title "سطر أول|سطر تاني"] [--labels "قبل,بعد"] [--full-from 12.5] [--theme brand]

--full-from T : from second T the edited card grows to full screen (good for the call to action at the end).
Sound comes from the edited video.
"""
import sys, os, argparse, subprocess, tempfile, shutil, math
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mg
from render import ffmpeg_bin


def rounded_card(img, r, border):
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1); cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    for (px, py) in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)): cv2.circle(m, (px, py), r, 255, -1, cv2.LINE_AA)
    A = m.astype(np.float32) / 255
    if border:
        B = np.pad(A, border, constant_values=0); B = cv2.dilate(B, np.ones((2 * border + 1, 2 * border + 1), np.uint8))
        rgb = np.ones(B.shape + (3,), np.float32); rgb[border:-border, border:-border] = rgb[border:-border, border:-border] * (1 - A[..., None]) + img * A[..., None]
        a = B.copy(); a[border:-border, border:-border] = np.maximum(a[border:-border, border:-border], A)
        return mg.pm(rgb, a)
    return mg.pm(img, A)


def shadow_of(spr, blur=26, strength=0.55):
    a = cv2.GaussianBlur(spr[..., 3], (0, 0), blur) * strength
    return mg.pm(np.zeros(a.shape + (3,), np.float32), a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True); ap.add_argument('--edit', required=True); ap.add_argument('--out', default='before_after.mp4')
    ap.add_argument('--title', default=''); ap.add_argument('--labels', default='قبل,بعد'); ap.add_argument('--full-from', type=float, default=-1)
    ap.add_argument('--theme', default='brand')
    a = ap.parse_args(); mg.set_theme(a.theme); FF = ffmpeg_bin()
    cr, ce = cv2.VideoCapture(a.raw), cv2.VideoCapture(a.edit)
    fps = ce.get(cv2.CAP_PROP_FPS) or 30; W, H = 1080, 1920
    lab_raw, lab_edit = (a.labels.split(',') + ['', ''])[:2]
    title = [l for l in a.title.split('|') if l]
    bg = mg.background(W, H)
    # layout: edited card big (right/top), raw card small (left/bottom)
    E = dict(w=640, h=1138, x=650, y=1010, rot=2.5); R = dict(w=360, h=640, x=245, y=1430, rot=-5)
    tmp = tempfile.mkdtemp(); vtmp = os.path.join(tmp, 'v.mp4')
    p = subprocess.Popen([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', f'{fps}', '-i', '-',
                          '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p', vtmp], stdin=subprocess.PIPE)
    i = 0; last_raw = None
    while True:
        ok, fe = ce.read()
        if not ok: break
        okr, fr = cr.read()
        if okr: last_raw = fr
        fr = last_raw if last_raw is not None else fe
        t = i / fps
        F = bg.copy()
        intro = mg.out_back(t / 0.45, 1.4); full = mg.in_out((t - a.full_from) / 0.45) if a.full_from >= 0 else 0
        # raw card
        if full < 1:
            rw = cv2.resize(fr, (R['w'], R['h']), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
            rs = rounded_card(rw, 34, 8)
            rx = R['x'] - 700 * (1 - intro) - 800 * full; ry = R['y']
            mg.comp(F, shadow_of(rs), rx + 12, ry + 26, 1, R['rot'], 1)
            mg.comp(F, rs, rx, ry, 1, R['rot'], 1)
            lr = mg.text_sprite(lab_raw, 'display', 54, (255, 255, 255), 0, 'ink', 0.4)
            pill = mg.rrect_sprite(lr.shape[1] - 30, 86, 43, (60, 40, 90), shadow=0.3, border=4, border_col=(255, 255, 255))
            mg.comp(F, pill, rx - 40, ry - R['h'] / 2 - 30, 1, -5, 1 - full); mg.comp(F, lr, rx - 40, ry - R['h'] / 2 - 30, 1, -5, 1 - full)
        # edited card (grows to full screen after --full-from)
        ew, eh = int(E['w'] + (W - E['w']) * full), int(E['h'] + (H - E['h']) * full)
        ed = cv2.resize(fe, (ew, eh), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
        es = rounded_card(ed, int(40 * (1 - full)) + 1, int(10 * (1 - full)))
        ex = E['x'] + (W / 2 - E['x']) * full + 700 * (1 - intro); ey = E['y'] + (H / 2 - E['y']) * full; er = E['rot'] * (1 - full)
        if full < 1: mg.comp(F, shadow_of(es), ex + 14, ey + 30, 1, er, 1)
        mg.comp(F, es, ex, ey, 1, er, 1)
        if full < 1:
            le = mg.text_sprite(lab_edit, 'display', 60, (255, 255, 255), 0, 'ink', 0.4)
            pill = mg.rrect_sprite(le.shape[1] - 30, 94, 47, 'b', shadow=0.35, border=4, border_col=(255, 255, 255), grad=('b2', 'b'))
            lx, ly = ex + E['w'] / 2 - 110, ey - E['h'] / 2 - 20
            mg.comp(F, pill, lx, ly, 1, 4, 1 - full); mg.comp(F, le, lx, ly, 1, 4, 1 - full)
            for k, (dx, dy, s) in enumerate(((-140, -40, 0.9), (120, -70, 0.6), (150, 30, 0.5))):
                tw = 0.55 + 0.45 * math.sin(t * 5 + k * 2)
                mg.comp(F, mg.star_sprite(70, (255, 214, 90)), lx + dx, ly + dy, s * tw, 0, (1 - full) * 0.95)
            # hand-drawn arrow from the raw card to the edited card
            x0, y0 = R['x'] + 40, R['y'] - R['h'] / 2 - 120; x1, y1 = ex - E['w'] / 2 - 30, ey - 80
            mx, my = (x0 + x1) / 2 - 120, (y0 + y1) / 2 - 140
            pts = [((1 - s) ** 2 * x0 + 2 * (1 - s) * s * mx + s * s * x1, (1 - s) ** 2 * y0 + 2 * (1 - s) * s * my + s * s * y1) for s in np.linspace(0, 1, 40)]
            pa = mg.out_cubic((t - 0.35) / 0.5)
            mg.stroke_path(F, pts, pa, 'b', 13, 1 - full, glow=True)
            if pa > 0.9:
                ang = math.atan2(pts[-1][1] - pts[-5][1], pts[-1][0] - pts[-5][0])
                for da in (2.5, -2.5):
                    mg.stroke_path(F, [pts[-1], (pts[-1][0] + 46 * math.cos(ang + da), pts[-1][1] + 46 * math.sin(ang + da))], 1, 'b', 13, 1 - full)
        # title
        for k, line in enumerate(title):
            ts = mg.text_sprite(line, 'display', 78 if k == 0 else 70, tuple(mg.col('white') if k == 0 else mg.col('b')), 7, tuple(mg.col('ink')), 0.6)
            q = mg.out_back((t - 0.1 * k) / 0.4, 1.6)
            mg.comp(F, ts, W / 2, 150 + k * 100, q, 0, (1 - full) * mg.cl(q * 3))
        p.stdin.write((np.clip(F, 0, 1) * 255).astype(np.uint8).tobytes()); i += 1
    p.stdin.close(); p.wait()
    subprocess.run([FF, '-v', 'error', '-y', '-i', vtmp, '-i', a.edit, '-map', '0:v', '-map', '1:a?', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                    '-shortest', '-movflags', '+faststart', a.out], check=True)
    shutil.rmtree(tmp, ignore_errors=True); print('done', a.out, i, 'frames')


if __name__ == '__main__':
    main()
