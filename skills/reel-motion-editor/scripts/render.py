"""Render a motion-graphics plan onto a talking video, with sound effects mixed under the voice.

  python3 render.py --video cut.mp4 --plan plan.json --out edited.mp4
  python3 render.py --video cut.mp4 --plan plan.json --preview 0.5,1.8,3.2   # writes preview_<t>.jpg only
  python3 render.py ... --sheet sheet.jpg                                    # also writes a contact sheet of the result
"""
import sys, os, json, argparse, subprocess, tempfile, shutil
import numpy as np, cv2, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mg, sfx, editorial
from matte import Matte

CAM_TYPES = ('punch', 'shake', 'whip', 'drift')


def ffmpeg_bin():
    b = shutil.which('ffmpeg')
    if b: return b
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise SystemExit('ffmpeg not found: pip install imageio-ffmpeg')


def load_words(c, base):
    w = c.get('words')
    if isinstance(w, str): w = json.load(open(os.path.join(base, w) if not os.path.isabs(w) else w))
    return w or []


def build_audio(video, plan, dur, FF, tmp):
    wav = os.path.join(tmp, 'voice.wav')
    r = subprocess.run([FF, '-v', 'error', '-y', '-i', video, '-vn', '-ac', '1', '-ar', str(sfx.SR), wav])
    n = int(dur * sfx.SR)
    if r.returncode == 0 and os.path.exists(wav):
        v, _ = sf.read(wav, dtype='float32')
        if v.ndim > 1: v = v.mean(1)
    else:
        v = np.zeros(n, np.float32)
    v = np.pad(v, (0, max(0, n - len(v))))[:n]
    hop = int(0.02 * sfx.SR)
    if len(v) > hop * 4:
        e = np.sqrt(np.convolve(v ** 2, np.ones(hop) / hop, 'same'))
        voiced = e[e > 0.3 * np.percentile(e, 95)] if np.any(e > 0) else e
        if len(voiced):
            rms = np.sqrt(np.mean(voiced ** 2)) + 1e-9
            g = min(4.0, 10 ** (-19 / 20) / rms); v = v * g
    mix = v.copy()
    if plan.get('music'):
        mw = os.path.join(tmp, 'music.wav')
        subprocess.run([FF, '-v', 'error', '-y', '-i', plan['music'], '-ac', '1', '-ar', str(sfx.SR), mw], check=True)
        m, _ = sf.read(mw, dtype='float32'); m = np.resize(m, n) if len(m) < n else m[:n]
        m = m / (np.sqrt(np.mean(m ** 2)) + 1e-9) * 10 ** (plan.get('music_db', -26) / 20)
        env = np.sqrt(np.convolve(v ** 2, np.ones(hop * 5) / (hop * 5), 'same')); duck = 1 - 0.55 * np.clip(env / (np.max(env) + 1e-9) * 3, 0, 1)
        fi = int(0.3 * sfx.SR); m[:fi] *= np.linspace(0, 1, fi); fo = int(1.2 * sfx.SR); m[-fo:] *= np.linspace(1, 0, fo)
        mix += m * duck
    cues = []
    for ev in plan.get('events', []):
        if ev['type'] in CAM_TYPES:
            if ev['type'] == 'whip' and ev.get('sfx') is not False: cues.append((ev['t'] - 0.18, 'whoosh', -13))
            if ev['type'] == 'punch' and ev.get('sfx'): cues.append((ev['t'] - 0.05, ev['sfx'], ev.get('sfx_db', -14)))
            continue
        if ev['type'] == 'title': cues += editorial.title_sfx(ev)
        elif ev['type'] == 'photos': cues += editorial.photos_sfx(ev)
        else: cues += mg.sfx_cues(ev)
    st = plan.get('studio')
    if st and st.get('sfx', True):
        cues += [(st['t0'] - 0.1, 'whoosh', -14), (st['t0'] + 0.35, 'pop', -17)]
        if st['t1'] < dur - 0.2: cues.append((st['t1'] - 0.3, 'whoosh', -15))
    for ev in plan.get('camera', []):
        if ev['type'] == 'whip' and ev.get('sfx') is not False: cues.append((ev['t'] - 0.18, 'whoosh', -13))
        if ev['type'] == 'punch' and ev.get('sfx'): cues.append((ev['t'] - 0.05, ev['sfx'], ev.get('sfx_db', -14)))
    lib = {}
    sfx_gain = plan.get('sfx_db', 0)
    for t, name, db in cues:
        if name not in lib: lib[name] = sfx.make(name)
        s = lib[name] * 10 ** ((db + sfx_gain) / 20); i = int(max(0, t) * sfx.SR)
        if i >= n: continue
        mix[i:i + len(s)] += s[:n - i]
    out = os.path.join(tmp, 'mix.wav'); sf.write(out, np.clip(mix, -1, 1).astype(np.float32), sfx.SR)
    return out


def grab(video, times):
    """BGR frames at the given times (seconds)."""
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30; out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t * fps)))); ok, fr = cap.read()
        out.append(fr if ok else None)
    cap.release(); return out


def prepare(video, plan, events, base, mat):
    """Auto-place titles behind the person; load stills for posters and photos."""
    for e in events:
        if e['type'] == 'title' and (e.get('x', 'auto') == 'auto' or e.get('y') == 'auto') and '_x' not in e:
            ts = np.linspace(e['t0'] + 0.1, e['t1'] - 0.05, 6)
            masks = [mat.low(f) for f in grab(video, ts) if f is not None]
            if masks:
                size, x, y, cov = editorial.place_title(e, masks)
                print(f"title '{e.get('text', '')}' t0={e['t0']}: size {size}, x {x:.0f}, y {y:.0f}, behind person {cov * 100:.0f}%")
        srcs = [e] if e['type'] in ('poster', 'broll') else e.get('items', []) if e['type'] == 'photos' else []
        for it in srcs:
            src = it.get('src') or {}
            if 'image' in src:
                pth = src['image'] if os.path.isabs(src['image']) else os.path.join(base, src['image'])
                im = cv2.imread(pth)
                if im is None: raise SystemExit(f'image not found: {pth}')
            else:
                im = grab(video, [src.get('t', 0.5)])[0]
            if im is None: continue
            if src.get('crop'):
                cx, cy, cw, ch = src['crop']; im = im[max(0, cy):cy + ch, max(0, cx):cx + cw]
            it['_img'] = im[..., ::-1].astype(np.float32) / 255
            if e['type'] == 'poster' and e.get('cutout', True) and 'image' not in src:
                full = grab(video, [src.get('t', 0.5)])[0]; am = mat(full, reset=True)
                if src.get('crop'): am = am[max(0, cy):cy + ch, max(0, cx):cx + cw]
                it['_matte'] = am
            mat.prev = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True); ap.add_argument('--plan', required=True)
    ap.add_argument('--out', default='edited.mp4'); ap.add_argument('--preview', default=''); ap.add_argument('--sheet', default='')
    ap.add_argument('--raw', default='', help='video to show as the grey "raw" card in the studio layout (default: the input video)')
    a = ap.parse_args()
    plan = json.load(open(a.plan)); base = os.path.dirname(os.path.abspath(a.plan))
    mg.set_theme(plan.get('theme', 'brand'), **plan.get('theme_colors', {}))
    for k, v in mg.THEMES['brand'].items(): mg.T.setdefault(k, v)
    FF = ffmpeg_bin()
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = N / fps
    events = [e for e in plan.get('events', []) if e['type'] not in CAM_TYPES]
    cams = plan.get('camera', []) + [e for e in plan.get('events', []) if e['type'] in CAM_TYPES]
    cards = plan.get('layout', [])
    st = plan.get('studio')
    capc = plan.get('captions')
    chunks = mg.caption_chunks(load_words(capc, base), capc.get('max_words', 3)) if capc else []
    hide = [(e['t0'], e['t1']) for e in events if e.get('hide_captions')] + [tuple(h) for h in (capc or {}).get('hide', [])]

    def layer(e):
        if e.get('front'): return 'top'
        return e.get('layer') or editorial.DEFAULT_LAYER.get(e['type']) or ('video' if st else 'screen')
    for e in events: e['_layer'] = layer(e)
    order = {'particles': 1, 'poster': 0, 'halftone': 0, 'broll': 2, 'scan': 9, 'flash': 9}
    events.sort(key=lambda e: order.get(e['type'], 5))
    need_matte = any(e['_layer'] == 'behind' or e['type'] == 'scan' for e in events)
    mat = Matte() if (need_matte or any(e['type'] in ('poster', 'broll', 'photos') for e in events)) else None
    if mat: prepare(a.video, plan, events, base, mat)
    rawcap = cv2.VideoCapture(a.raw) if (st and a.raw) else None
    want = [float(x) for x in a.preview.split(',') if x]
    tmp = tempfile.mkdtemp()
    p = None
    if not want:
        vtmp = os.path.join(tmp, 'v.mp4')
        p = subprocess.Popen([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', f'{fps}', '-i', '-',
                              '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p', vtmp], stdin=subprocess.PIPE)
    i = 0; last_alpha_i = -9
    while True:
        ok, raw = cap.read()
        if not ok: break
        rawv = None
        if rawcap is not None:
            okr, rawv = rawcap.read()
            if not okr: rawv = None
        t = i / fps
        active = [e for e in events if e.get('t0', e.get('t', 0)) - 0.05 <= t <= (e['t1'] if 't1' in e else e.get('t', e.get('t0', 0)) + e.get('dur', 0.5) + 3) + 0.05]
        need_a = mat is not None and any(e['_layer'] == 'behind' or e['type'] == 'scan' for e in active)
        if want and not any(abs(t - w) < 0.5 / fps for w in want):
            if need_a and any(abs(t - w) < 0.4 for w in want): mat(raw); last_alpha_i = i     # warm up smoothing
            i += 1; continue
        fr = mg.apply_camera(raw, t, cams)
        F = fr[..., ::-1].astype(np.float32) / 255
        F = mg.grade(F, plan.get('grade', 1.0))
        editorial.CTX.clear(); editorial.FRONT.clear()
        if need_a:
            A = mat(fr, reset=(i - last_alpha_i) > 1); last_alpha_i = i
            editorial.CTX.update(alpha=A, frame=fr)
            if any(e['_layer'] == 'behind' for e in active):
                P = F.copy()
                for ev in active:
                    if ev['_layer'] == 'behind': mg.EFFECTS[ev['type']](F, t, ev)
                F = F * (1 - A[..., None]) + P * A[..., None]
                for f in editorial.FRONT: f(F)
        for ev in active:
            if ev['_layer'] == 'video': mg.EFFECTS[ev['type']](F, t, ev)
        F = mg.card_layout(F, t, cards)
        k = 0.0
        if st:
            F, k = editorial.studio(F, t, st, rawv if rawv is not None else raw)
        if chunks: mg.draw_captions(F, t, chunks, capc.get('y', 1500), capc.get('size', 72), hide, dark=k > 0.25)
        for ev in active:
            if ev['_layer'] == 'screen': mg.EFFECTS[ev['type']](F, t, ev)
        for ev in active:
            if ev['_layer'] == 'top': mg.EFFECTS[ev['type']](F, t, ev)
        if plan.get('progress', not st): mg.progress_bar(F, t, dur)
        out = (np.clip(F, 0, 1) * 255).astype(np.uint8)
        if p: p.stdin.write(out.tobytes())
        else: cv2.imwrite(f'preview_{t:.2f}.jpg', out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]); print('preview', f'{t:.2f}')
        i += 1
    if not p: return
    p.stdin.close(); p.wait()
    aud = build_audio(a.video, plan, i / fps, FF, tmp)
    subprocess.run([FF, '-v', 'error', '-y', '-i', vtmp, '-i', aud, '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
                    '-af', 'loudnorm=I=-14:TP=-1.5:LRA=9,alimiter=limit=0.89:level=disabled', '-c:a', 'aac', '-b:a', '192k', '-ac', '2', '-shortest', '-movflags', '+faststart', a.out], check=True)
    print('done', a.out, i, 'frames')
    if a.sheet:
        subprocess.run([FF, '-v', 'error', '-y', '-i', a.out, '-vf', 'fps=2,scale=216:-1,tile=8x5', '-frames:v', '1', a.sheet])
        print('sheet', a.sheet)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
