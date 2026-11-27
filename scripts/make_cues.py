#!/usr/bin/env python3
"""Baut cues.txt (Caption-Datei fuer ffmpeg-skill caption.py --text) aus transcript.json
fuer ein gewaehltes Zeitfenster. Zeiten werden relativ zum Fensterstart gesetzt.
Nutzung: python3 scripts/make_cues.py transcript.json START ENDE [--out cues.txt]
Danach: Texte kurz Korrektur lesen (ASR-Fehler), dann rendern.
"""
import argparse, json

def fmt(t):
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m)}:{s:04.1f}"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("transcript")
    p.add_argument("start", type=float)
    p.add_argument("end", type=float)
    p.add_argument("--out", default="cues.txt")
    a = p.parse_args()
    segs = json.load(open(a.transcript))
    lines = []
    for s in segs:
        if s["end"] < a.start or s["start"] > a.end:
            continue
        st = max(s["start"], a.start) - a.start
        en = min(s["end"], a.end) - a.start
        lines.append(f"{fmt(st)}-{fmt(en)} {s['text']}")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"{len(lines)} Cues -> {a.out}  (bitte Korrektur lesen vor dem Rendern)")

if __name__ == "__main__":
    main()
