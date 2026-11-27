#!/usr/bin/env python3
"""Transkribiert ein Video lokal mit faster-whisper (Deutsch-Standard).
Ausgabe: transcript.json (Segmente + Wort-Zeiten) und transcript.txt (lesbar).
Nutzung: python3 scripts/transcribe.py VIDEO [--model small] [--language de]
"""
import argparse, json, sys

def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--model", default="small", help="tiny|base|small|medium (small = guter Kompromiss auf CPU)")
    p.add_argument("--language", default="de")
    p.add_argument("--out", default="transcript.json")
    a = p.parse_args()
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper fehlt: pip install faster-whisper")
    model = WhisperModel(a.model, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(a.video, language=a.language, word_timestamps=True, vad_filter=True)
    out = []
    for s in segments:
        words = [{"w": w.word, "s": round(w.start, 2), "e": round(w.end, 2)} for w in (s.words or [])]
        out.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(), "words": words})
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    with open("transcript.txt", "w") as f:
        for s in out:
            f.write(f"{s['start']:8.1f}-{s['end']:8.1f}  {s['text']}\n")
    print(f"{len(out)} Segmente -> {a.out} + transcript.txt")

if __name__ == "__main__":
    main()
