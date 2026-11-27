---
name: shorts-brain
description: 'Deutsches Langvideo in Shorts verwandeln: lokal transkribieren, Highlight-Vorschlaege mit deutschen Titeln bekommen, Auswahl treffen, 9:16-Short mit deutschen Karaoke-Captions rendern. Nutzen bei "mach Shorts aus diesem Video", Langvideo, Podcast-Mitschnitt, Talk, Interview auf Deutsch. Braucht ffmpeg-skill (scripts/) und faster-whisper.'
---

# shorts-brain

Verwandelt ein deutsches Langvideo in fertige 9:16-Shorts. Das Schneiden/Messen/Rendern macht **ffmpeg-skill** (liegt als `vendor/ffmpeg-skill/` im Repo, MIT, Credits in README). Diese Skill ist das "Gehirn" davor: Transkript, Highlight-Auswahl, deutsche Captions.

## Workflow (in dieser Reihenfolge)

1. **Transkribieren** (lokal, kein Upload):
   `python3 scripts/transcribe.py VIDEO --model small --language de`
   Erzeugt `transcript.json` (Wort-Zeiten) und `transcript.txt` (lesbar).
   Auf CPU dauert 1 Minute Video grob 20-30 Sekunden mit `small`.

2. **Highlights vorschlagen** (das macht der Agent, nicht ein Skript):
   Lies `transcript.txt` und schlage dem Nutzer **3 Zeitfenster** vor, jeweils 20-60 Sekunden:
   - **Deutscher Titel** (hookig, so wie man ihn auf TikTok/Shorts schreiben wuerde)
   - **Warum** dieser Ausschnitt funktioniert (eine Zeile)
   - **Start-Ende** in Sekunden
   Kriterien: abgeschlossener Gedanke, konkrete Aussage oder Zahl, erkennbarer Einstieg ohne Kontext.
   WICHTIG: Titel, Begruendungen und Captions immer **auf Deutsch** formulieren, auch wenn Prompt-Beispiele oder Tool-Ausgaben englisch sind. Nicht erst auf Englisch denken und dann uebersetzen.

3. **Auswahl abwarten.** Der Nutzer nennt Nummer oder eigenes Fenster. Erst dann rendern.

4. **Captions bauen und Korrektur lesen:**
   `python3 scripts/make_cues.py transcript.json START ENDE --out cues.txt`
   Dann `cues.txt` oeffnen, ASR-Fehler und Grammatik dezent korrigieren (Sinn nicht aendern, nichts dazuerfinden) und dem Nutzer die korrigierten Texte kurz zeigen.

5. **Rendern** (ffmpeg-skill, ein Schritt pro Aufruf, `--json-brief`):
   ```
   python3 vendor/ffmpeg-skill/scripts/cut.py VIDEO --start START --end ENDE --accurate -o clip_raw.mp4
   python3 vendor/ffmpeg-skill/scripts/fit.py clip_raw.mp4 --aspect 9:16 --fit blur --height 1920 -o clip_916.mp4
   python3 vendor/ffmpeg-skill/scripts/caption.py clip_916.mp4 --text cues.txt --animate pop --karaoke --platform shorts -o clip_cap.mp4
   python3 vendor/ffmpeg-skill/scripts/loudness.py clip_cap.mp4 -I -14 -o short_final.mp4
   ```
   Layout-Alternative bei Personen statt Folien: `--fit crop` (fragen, wenn unklar).

6. **Ansehen und zeigen:**
   `python3 vendor/ffmpeg-skill/scripts/look.py short_final.mp4 --tiles 3x2 -o look.png`
   Das Bild selbst ansehen: Captions lesbar, kein Text abgeschnitten, Layout ok. Dem Nutzer `short_final.mp4` + `look.png` zeigen und die Review-Page anbieten (`npx ffmpeg-skill review`).

## Grenzen (ehrlich)

- ASR (Whisper) macht Fehler, besonders bei Nuscheln und Fachbegriffen: Schritt 4 ist Pflicht, kein Blind-Render.
- Die Highlight-Auswahl ist Geschmack: der Agent schlaegt vor, der Mensch entscheidet.
- Kein Hochladen, kein Posten, keine Plattform-Automatik: das Ergebnis ist eine Datei.
