#!/usr/bin/env python3
"""Manueller Short-Render OHNE KI: Video + Zeitbereich + Cues-Datei -> fertiger 9:16-Short.
Das ist die Kette, die der Agent (SKILL.md) sonst orchestriert - hier als ein Kommando.

Beispiel:
  python3 scripts/render_short.py vortrag.mp4 --start 10:30 --end 11:10 \
      --cues cues.txt --out short.mp4 [--fit crop|blur]

Cues-Format (eine Zeile pro Caption):  m:ss-m:ss Text
"""
import argparse, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(ROOT, "vendor", "ffmpeg-skill", "scripts")

def run(cmd):
    print("+", " ".join(str(c) for c in cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"Schritt fehlgeschlagen: {os.path.basename(cmd[1])}")

def main():
    p = argparse.ArgumentParser(description="Manueller 9:16-Short-Render ohne KI")
    p.add_argument("video"); p.add_argument("--start", required=True); p.add_argument("--end", required=True)
    p.add_argument("--cues", required=True, help="Cues-Datei (m:ss-m:ss Text pro Zeile)")
    p.add_argument("--out", default="short_final.mp4")
    p.add_argument("--fit", choices=["crop", "blur"], default="crop")
    a = p.parse_args()

    tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)) or ".", ".render_tmp")
    os.makedirs(tmp, exist_ok=True)
    raw = os.path.join(tmp, "raw.mp4"); nine = os.path.join(tmp, "916.mp4"); cap = os.path.join(tmp, "cap.mp4")
    def vs(name): return os.path.join(VENDOR, name)
    run([sys.executable, vs("cut.py"), a.video, "--start", a.start, "--end", a.end, "--accurate", "-o", raw, "--overwrite"])
    run([sys.executable, vs("fit.py"), raw, "--aspect", "9:16", "--fit", a.fit, "--height", "1920", "-o", nine, "--overwrite"])
    run([sys.executable, vs("caption.py"), nine, "--text", a.cues, "--animate", "pop", "--karaoke", "--platform", "shorts", "-o", cap, "--overwrite"])
    run([sys.executable, vs("loudness.py"), cap, "-I", "-14", "-o", a.out, "--overwrite"])
    run([sys.executable, vs("check.py"), a.out, "--platform", "shorts"])
    print(f"\nFertig: {a.out}")

if __name__ == "__main__":
    main()
