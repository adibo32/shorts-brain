#!/usr/bin/env python3
"""Smoke-Test: prueft die komplette Render-Kette OHNE Claude und OHNE Transkription.
Erzeugt ein synthetisches 15s-Testvideo, rendert daraus einen 9:16-Short mit
deutschen Test-Captions und prueft das Ergebnis mit check.py --platform shorts.

Nutzung:  python3 scripts/smoke_test.py
Erfolg:   "SMOKE TEST PASS" am Ende. Bei Fehlern sagt die Ausgabe, was fehlt.
"""
import os, shutil, subprocess, sys, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(ROOT, "vendor", "ffmpeg-skill", "scripts")
WORK = os.path.join(ROOT, "smoke_out")

def fail(msg):
    print(f"FEHLER: {msg}")
    sys.exit(1)

def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(r.stdout[-2000:]); print(r.stderr[-2000:])
        fail(f"Kommando fehlgeschlagen: {cmd[1] if len(cmd)>1 else cmd}")
    return r

def main():
    if sys.version_info < (3, 10):
        fail(f"Python 3.10+ noetig, gefunden: {sys.version.split()[0]}")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            fail(f"{tool} nicht im PATH (Windows: winget install ffmpeg, dann neues Terminal)")
    v = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout
    m = re.search(r"ffmpeg version (?:n?)(\d+)", v)
    if not m or int(m.group(1)) < 6:
        fail(f"FFmpeg 6.1+ noetig, gefunden: {v.splitlines()[0] if v else 'unbekannt'}")

    os.makedirs(WORK, exist_ok=True)
    src = os.path.join(WORK, "synth.mp4")
    # Synthetisches 15s-Testvideo: bewegtes Muster + Ton
    run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
         "-t", "15", "-pix_fmt", "yuv420p", "-c:a", "aac", src])

    cues = os.path.join(WORK, "cues.txt")
    with open(cues, "w", encoding="utf-8") as f:
        f.write("0:00-0:03 Das ist ein automatischer Test.\n0:03-0:07 Wenn du das lesen kannst,\n0:07-0:10 funktioniert die komplette Kette.\n")

    raw = os.path.join(WORK, "raw.mp4"); nine = os.path.join(WORK, "916.mp4")
    cap = os.path.join(WORK, "cap.mp4"); final = os.path.join(WORK, "short_final.mp4")
    def vs(name): return os.path.join(VENDOR, name)
    run([sys.executable, vs("cut.py"), src, "--start", "1", "--end", "12", "--accurate", "-o", raw, "--overwrite"])
    run([sys.executable, vs("fit.py"), raw, "--aspect", "9:16", "--fit", "blur", "--height", "1920", "-o", nine, "--overwrite"])
    run([sys.executable, vs("caption.py"), nine, "--text", cues, "--animate", "pop", "--karaoke", "--platform", "shorts", "-o", cap, "--overwrite"])
    run([sys.executable, vs("loudness.py"), cap, "-I", "-14", "-o", final, "--overwrite"])
    r = run([sys.executable, vs("check.py"), final, "--platform", "shorts"])
    out = r.stdout
    fails = len(re.findall(r'"status":\s*"FAIL"', out))
    print(out[-1500:])
    if fails:
        fail(f"check.py meldet {fails} FAIL(s)")
    print(f"\nSMOKE TEST PASS - Beispiel-Short: {final}")
    print("Als Naechstes: TESTEN.md, Abschnitt 'Erster Lauf'.")

if __name__ == "__main__":
    main()
