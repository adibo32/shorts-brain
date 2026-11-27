# In 5 Minuten testen

1. **FFmpeg installieren** (falls nicht vorhanden): Windows: `winget install ffmpeg`. Pruefen: `ffmpeg -version` muss 6.1 oder neuer sagen.
2. **Repo klonen**, dann im Ordner: `pip install faster-whisper`
3. **Claude Code im Repo-Ordner oeffnen** und schreiben: `Mach Shorts aus DEINVIDEO.mp4`
4. Der Agent transkribiert lokal (ca. 20-30 s pro Videominute auf CPU) und schlaegt 3 Ausschnitte mit deutschen Titeln vor.
5. Nummer waehlen, Caption-Texte pruefen, fertig: `short_final.mp4`.

Beispiel-Output aus meinem Test (CC-BY-Testvideo "Farben im Terminal", media.ccc.de): siehe `short_demo.mp4` und `look.png` im Nachrichten-Anhang (nicht im Repo).

Wenn etwas nicht klappt: Fehlermeldung + `python3 vendor/ffmpeg-skill/scripts/_contract.py doctor` Ausgabe an mich.
