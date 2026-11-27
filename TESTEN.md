# Testen auf deinem Rechner

Gemessene Werte stammen von einer schwachen 2-Kern-CPU; dein Rechner ist vermutlich schneller. Rechne beim ersten Mal mit 15-30 Minuten inkl. Installationen, nicht mit 5.

## 1. Voraussetzungen installieren

- **Claude Code** (falls noch nicht installiert): PowerShell oeffnen, dann
  `irm https://claude.ai/install.ps1 | iex`
  Danach neues Terminal, `claude --version` pruefen und einmal `claude` starten zum Einloggen mit deinem Claude-Konto (Pro reicht). Quelle: https://code.claude.com/docs/en/setup (Windows 10 1809+, 4 GB+ RAM; Git for Windows wird empfohlen).
- **FFmpeg 6.1+**: `winget install ffmpeg`, danach neues Terminal und `ffmpeg -version` pruefen.
- **Git for Windows**: von https://git-scm.com/download/win (wird von Claude Code empfohlen und liefert Git Bash).
- **Python 3.10+**: von https://www.python.org/downloads/ - im Installer unbedingt den Haken **"Add python.exe to PATH"** setzen. Danach im Repo-Ordner: `pip install faster-whisper`
  Beim ersten Lauf laedt faster-whisper das Sprachmodell herunter (einmalig, je nach Modell 0,5-1,5 GB).

## 2. Schnelltest ohne Claude (2 Minuten)

Prueft die komplette Render-Kette ohne Claude und ohne Sprachmodell:

```
python scripts/smoke_test.py
```

Erfolg ist die Zeile `SMOKE TEST PASS`. Danach liegt unter `smoke_out/short_final.mp4` ein Beispiel-Short mit deutschen Test-Captions.

## 3. Erster Lauf

1. Ein deutsches Video in den Ordner legen (oder Pfad merken).
2. `claude` im Repo-Ordner starten und schreiben: `Mach Shorts aus <video>.mp4`
3. Der Agent transkribiert lokal. Gemessen auf 2-Kern-CPU: ca. 20-35 Sekunden Rechenzeit pro Videominute (Modell `small`). CPU only; mit GPU deutlich schneller.
4. Du bekommst 3 Ausschnitt-Vorschlaege mit deutschen Titeln, waehlst eine Nummer.
5. Caption-Texte kommen zur Korrektur (Whisper macht Fehler, besonders bei Fachwoertern - bitte lesen, nicht blind rendern).
6. Rendern: gemessen ca. 1-2 Minuten fuer einen 40-Sekunden-Short auf 2 Kernen.
7. Ergebnis: `short_final.mp4` + Frame-Uebersicht zum Ansehen.

## 4. Wenn etwas nicht klappt

- `python3 vendor/ffmpeg-skill/scripts/_contract.py doctor` ausfuehren, Ausgabe + Fehlermeldung schicken.
- Haeufig: ffmpeg aelter als 6.1, oder `claude`/`ffmpeg` nicht im PATH (neues Terminal oeffnen).

## Bekannte Grenzen (ehrlich)

- Getestet ist die Render-Pipeline (Transkript -> Cues -> Short) auf Linux. Windows-Pfade sind nach Doku vorgesehen, aber noch nicht auf deinem Geraet gelaufen.
- Die Highlight-Auswahl durch Claude Code ist im Workflow vorgesehen, aber erst mit deinem ersten echten Lauf erprobt.
- ASR-Qualitaet: bei nuscheliger Sprache/Dialekt steigt der Korrekturaufwand.
