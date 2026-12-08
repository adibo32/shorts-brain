"""Cut the dead air out of a talking video, make it 1080x1920 at 30 fps, and optionally speed it up a little.

  python3 cut.py input.mp4 cut.mp4 [--speed 1.1] [--gap 0.30] [--pad 0.08]

--gap   pauses longer than this (seconds) are cut out
--pad   silence kept before and after each spoken part
--speed 1.0 = natural; 1.05-1.15 makes a reel feel tighter (pitch stays the same)
--no-jumpcuts  only trim the silence at the start and the end (no cuts inside the talk)
Prints the parts it kept. Never cuts inside a word.
"""
import sys, os, argparse, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from timing import audio, voiced
from render import ffmpeg_bin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--speed', type=float, default=1.0); ap.add_argument('--gap', type=float, default=0.30); ap.add_argument('--pad', type=float, default=0.08)
    ap.add_argument('--no-jumpcuts', action='store_true')
    a = ap.parse_args()
    FF = ffmpeg_bin()
    au = audio(a.src); dur = len(au) / 48000
    segs = voiced(au, merge=a.gap)
    if not segs: raise SystemExit('no speech found')
    keep = []
    for s0, s1 in segs:
        s0, s1 = max(0, s0 - a.pad), min(dur, s1 + a.pad * 1.6)
        if keep and s0 <= keep[-1][1] + 0.02: keep[-1][1] = s1
        else: keep.append([s0, s1])
    if a.no_jumpcuts: keep = [[keep[0][0], keep[-1][1]]]
    vf, af, cat = [], [], ''
    for i, (s0, s1) in enumerate(keep):
        vf.append(f'[0:v]trim=start={s0:.3f}:end={s1:.3f},setpts=PTS-STARTPTS[v{i}]')
        af.append(f'[0:a]atrim=start={s0:.3f}:end={s1:.3f},asetpts=PTS-STARTPTS,afade=t=in:d=0.01,afade=t=out:st={max(0, s1 - s0 - 0.015):.3f}:d=0.015[a{i}]')
        cat += f'[v{i}][a{i}]'
    sp = a.speed
    tempo = []
    x = sp
    while x > 2.0: tempo.append('atempo=2.0'); x /= 2
    tempo.append(f'atempo={x:.4f}')
    fc = ';'.join(vf + af) + f';{cat}concat=n={len(keep)}:v=1:a=1[cv][ca];' \
         f'[cv]setpts=PTS/{sp},scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1[v];[ca]{",".join(tempo)}[a]'
    subprocess.run([FF, '-v', 'error', '-y', '-i', a.src, '-filter_complex', fc, '-map', '[v]', '-map', '[a]', '-c:v', 'libx264', '-crf', '17',
                    '-preset', 'medium', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', a.dst], check=True)
    new = sum(s1 - s0 for s0, s1 in keep) / sp
    for s0, s1 in keep: print(f'kept {s0:6.2f} - {s1:6.2f}')
    print(f'{dur:.2f}s -> {new:.2f}s  ({a.dst})')


if __name__ == '__main__':
    main()
