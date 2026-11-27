# shorts-brain

Deutsches Langvideo rein, fertige 9:16-Shorts mit deutschen Karaoke-Captions raus. Lokal, ohne Upload, ohne Abo.

**Was es macht:** transkribiert das Video lokal (Whisper), schlaegt dir in Claude Code 3 Highlight-Ausschnitte mit deutschen Titeln vor, du waehlst, und es rendert den fertigen Short (9:16, Karaoke-Captions, -14 LUFS).

**Was es nicht ist:** kein Klon von ffmpeg-skill und kein vollautomatischer Clipper. Das Schneiden und Rendern macht [ffmpeg-skill](https://github.com/kajisho5/ffmpeg-skill) (MIT, liegt in `vendor/`, danke an den Autor). Dieses Repo ist die deutsche Ebene davor: Transkript, Highlight-Vorschlaege auf Deutsch, Caption-Korrektur.

## Voraussetzungen

- Python 3.10+
- FFmpeg 6.1+ und ffprobe im PATH (Windows: Builds von gyan.dev oder `winget install ffmpeg`)
- Claude Code (die Highlight-Vorschlaege macht der Agent, laeuft ueber dein bestehendes Claude-Konto)
- `pip install faster-whisper` (Transkription laeuft auf CPU; GPU beschleunigt, ist aber nicht noetig)

## Status (ehrlich)

- **Getestet:** die lokale Render-Pipeline (Transkription -> Cues -> Cut -> 9:16 -> Karaoke-Captions -> Lautstaerke) ist einmal komplett durchgelaufen und das Ergebnis wurde visuell geprueft (Demo: `short_demo.mp4`, siehe ATTRIBUTION.md).
- **Noch nicht erprobt:** die Highlight-Auswahl durch Claude Code im echten Zusammenspiel - die passiert erst bei deinem ersten Lauf auf deinem Rechner.
- **Windows:** Anleitung liegt bei (TESTEN.md), ist aber noch nicht auf einem Windows-Geraet durchgelaufen.

## Schnellstart

Details und Voraussetzungen: **TESTEN.md**. Kurzfassung: Claude Code installiert, FFmpeg 6.1+ im PATH, `pip install faster-whisper`, dann in Claude Code im Repo-Ordner:

> Mach Shorts aus meinem-video.mp4

Der Rest laeuft im Gespraech: Transkript -> 3 Vorschlaege -> du waehlst -> Caption-Texte kurz pruefen -> fertiger Short als Datei.

## Manuell (ohne Agent)

```bash
python3 scripts/transcribe.py mein-video.mp4 --model small --language de
python3 scripts/make_cues.py transcript.json 62.5 118.0 --out cues.txt
# cues.txt Korrektur lesen, dann:
python3 vendor/ffmpeg-skill/scripts/cut.py mein-video.mp4 --start 62.5 --end 118.0 --accurate -o clip.mp4
python3 vendor/ffmpeg-skill/scripts/fit.py clip.mp4 --aspect 9:16 --fit blur --height 1920 -o clip_916.mp4
python3 vendor/ffmpeg-skill/scripts/caption.py clip_916.mp4 --text cues.txt --animate pop --karaoke --platform shorts -o clip_cap.mp4
python3 vendor/ffmpeg-skill/scripts/loudness.py clip_cap.mp4 -I -14 -o short_final.mp4
```

## Kosten

Null laufende Kosten: Transkription und Rendering lokal, Agent laeuft ueber das bestehende Claude-Konto.

## Credits

- [ffmpeg-skill](https://github.com/kajisho5/ffmpeg-skill) (MIT License) als Editing-Engine in `vendor/`
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT) fuer lokale Transkription

## Lizenz

MIT, siehe LICENSE.
