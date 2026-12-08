---
name: "reel-motion-editor"
description: "Edit a vertical talking-head video (Reel/TikTok/Short) in editorial motion-graphics style: big words behind the person, studio card, scan, B-roll, SFX, Arabic karaoke captions."
---

# Reel motion editor

Turns a plain talking video into a polished editorial reel. Everything is drawn in Python (Pillow + numpy + OpenCV),
the person is cut out with a small segmentation model (so words can sit behind them), and ffmpeg encodes the result.
It runs inside Claude's sandbox with no browser. Arabic and English both work.

NOTE: This skill depends on bundled files (scripts/cut.py, timing.py, render.py, compare.py, sfx.py, mg.py, matte.py, editorial.py, fonts/, models/person_seg.onnx, assets/emoji/). They must be available in the skill folder (upload the full reel-motion-editor.zip) for the commands below to work.

Two looks:
- **Editorial (default):** warm terracotta words behind the person, light studio canvas, raw clip in grey beside the edit.
- **Punchy:** bold kinetic words, money rain, LIVE badge, stamps, emoji (section 8).

## 0. Setup (once per chat)

```bash
pip install -q imageio-ffmpeg opencv-python-headless soundfile numpy pillow onnxruntime 2>/dev/null || pip install -q --break-system-packages imageio-ffmpeg opencv-python-headless soundfile numpy pillow onnxruntime
python3 -c "from PIL import features; print('raqm', features.check('raqm'))"
```
`raqm` must print True for Arabic. If it is False: `pip install -U pillow` (or `apt-get install -y libraqm0` when allowed), then check again.
Work in a folder of your own, e.g. `/tmp/reel`, and copy the user's video there. The scripts live in this skill's `scripts/` folder; `S=<skill folder>/scripts`.

## 1. Ask for these things only

1. **The video** (vertical, up to about 60 seconds; shorter renders faster).
2. **The exact words they say in it**, word for word. You cannot hear audio, so the captions and the timing come from this text.
   If they don't want to type it, ask them to paste the auto-captions from Instagram / TikTok / CapCut.
3. Optional: 1-3 pictures for B-roll and photo cards, brand colours, the text of their call to action.

Filming tip to give them for next time: sit or stand with an **empty wall above and around the head** (framed from the knees or waist up).
That empty wall is where the big words live.

## 2. Trim, don't chop

```bash
python3 $S/cut.py input.mp4 cut.mp4 --speed 1.1 --no-jumpcuts
```
Removes the silence before the first word and after the last one, speeds up 1.1x (pitch kept), outputs 1080x1920 at 30 fps.
Without `--no-jumpcuts` it also removes pauses inside the talk (jump cuts); avoid that for a calm, continuous editorial reel.

## 3. Time every word

```bash
python3 $S/timing.py cut.mp4 "الجملة الأولى كاملة | والجملة التانية | وهكذا" words.json
```
Put ` | ` where a caption should end. Join words that belong together with `_` (`الـ_skill`, `sound_effects`) so they stay one unit.
It prints every word with its start/end time. Every effect starts on its word.

## 4. Look before you plan

```bash
python3 - <<'EOF'
import subprocess, imageio_ffmpeg as f
subprocess.run([f.get_ffmpeg_exe(),'-v','error','-y','-i','cut.mp4','-vf','fps=2,scale=216:-1,tile=8x4','-frames:v','1','sheet.jpg'])
EOF
```
Open `sheet.jpg`: where is the head, where is the empty wall, where are the hands. Rule: **no text ever covers the face.**

## 5. Write `plan.json` (editorial look)

```json
{
  "theme": "terracotta",
  "grade": 0.6,
  "progress": false,
  "captions": {"words": "words.json", "y": 1545, "size": 62, "max_words": 3},
  "studio": {"t0": 1.6, "t1": 99, "pill": "مونتاج بـ Claude", "raw_label": "الخام", "y": 840},
  "camera": [ {"type": "punch", "t": 5.5, "dur": 0.75, "zoom": 1.25, "x": 540, "y": 620} ],
  "events": [
    {"type": "scan", "mode": "in", "t0": 0, "t1": 0.45},
    {"type": "title", "text": "المونتاج ده", "t0": 0.12, "t1": 1.6, "x": "auto", "post": {"text": "ماعملتهوش بإيدي", "t": 0.7}},
    {"type": "line", "t": 1.38, "dur": 0.5},
    {"type": "broll", "t0": 1.96, "t1": 3.1, "src": {"image": "robot.png"}},
    {"type": "title", "text": "Claude", "t0": 2.0, "t1": 3.1, "x": 540, "y": 430, "size": 240, "layer": "video", "pre": {"text": "عمله كله لوحده"}, "plain_max": 1},
    {"type": "poster", "t0": 4.8, "t1": 6.3, "x": 860, "y": 330, "w": 260, "h": 330, "src": {"t": 4.0, "crop": [300, 380, 420, 540]}},
    {"type": "title", "text": "0 جنيه", "t0": 8.3, "t1": 9.6, "x": "auto", "count": {"from": 1000, "to": 0, "suffix": " جنيه"}, "pre": "التكلفة"},
    {"type": "title", "text": "برنامج مونتاج", "t0": 9.7, "t1": 12.1, "x": "auto", "pre": "من غير", "strike": {"t": 11.5}},
    {"type": "scan", "mode": "mid", "t0": 12.05, "t1": 12.55},
    {"type": "notif", "t0": 13.5, "t1": 14.2, "y": 1240, "layer": "screen", "title": "تعليق جديد", "text": "عايز الـ skill", "icon": "speech"},
    {"type": "photos", "t0": 15.1, "t1": 18.1, "items": [ {"x": 205, "y": 830, "w": 300, "h": 375, "src": {"image": "friends.png"}} ]}
  ]
}
```
How the layers work: `behind` = on the wall, behind the person (titles and posters by default); `video` = over the person, inside the card;
`screen` = over everything, in screen coordinates (notifications popping out of the card). Override with `"layer"`.

### Studio canvas (`"studio"`)
The video shrinks into a rounded card on a light canvas, the raw clip plays in grey on the left with a «الخام» label, a dark pill sits on top.
Fields: `t0`, `t1`, `pill`, `raw_label`, `x`, `y` (card centre, default 612/815), `scale` (0.6), `raw` false to hide the raw card.
Start it 1.5-2.5 s in, right before the first big reveal. Pass `--raw original.mp4` to render.py to show a different raw clip.

### Editorial effects (in `"events"`)
| type | key fields | notes |
|---|---|---|
| `title` | `text`, `t0`,`t1`, `x`/`y` or `"x": "auto"`, `size`, `pre`/`post` (string or {`text`,`t`}), `anim` `type`/`wipe`/`pop`, `out` `dissolve`/`wipe`/`cut`, `count` {`from`,`to`,`suffix`,`dur`}, `strike` {`t`,`color`}, `skew`, `zone` `top`/`middle`/`bottom` | the big magazine word. `"x":"auto"` finds the empty wall and puts it behind the head, barely touching it. Latin words type letter by letter in italic; Arabic wipes in. Small `pre`/`post` lines become pills in front of the person when the wall is busy |
| `scan` | `mode` `in` (start of the reel) / `mid` (between sections), `t0`,`t1` | glowing pixel silhouette of the person on a dark screen |
| `line` | `t`, `dur` 0.5, `x`, `amp`, `thick` | a white hand-drawn line wipes down the frame (transition) |
| `poster` | `t0`,`t1`, `x`,`y`,`w`,`h`, `rot`, `src` {`t`, `crop` [x,y,w,h]} or {`image`}, `cutout` | a framed picture hung on the wall behind the person, with halftone dots. From the video itself it cuts the person out on a warm background |
| `photos` | `t0`,`t1`, `items` [{`x`,`y`,`w`,`h`,`src`,`t`,`rot`}] | polaroid cards popping around the person (their pictures or video stills) |
| `broll` | `t0`,`t1`, `src` {`image`}, `push`, `focus` [fx,fy] | a still over the video while the matching words are said; slow push-in |
| `chip` | `text`, `t0`,`t1`, `x`,`y`, `style` `dark`/`light`, `icon` `spark`/`dot`/emoji, `size`, `rot` | small labels: "POP!", "zoom", "جاري المونتاج..." |

Every effect gets a matching sound (typing ticks for typed titles, swipe for wiped ones, whoosh for line/studio/B-roll, sparkle for the scan, pops for cards and chips, ding for notifications).
Turn one off with `"sfx": false` or choose another with `"sfx": "boing"`.

### Recipe for a 15-25 s editorial reel
1. `scan` `in` at 0, then the hook word as a `title` behind the head with a `post` pill.
2. `line` wipe, then `studio` starts (1.5-2.5 s).
3. On the product / tool name: `broll` picture + a `title` on its empty space (`layer: video`) + a `chip`.
4. Each new idea: one `title` behind the head (1.2-1.6 s on screen, long enough to read); `poster` or `chip`s for "zoom" / "sound effects" moments; a `punch` on the camera every 3-4 s.
5. Numbers: `title` with `count`. "No more X": `title` X with `strike`.
6. `scan` `mid` before the call to action; then the CTA word, `notif` cards (`layer: screen`), `photos`, and the last `title` to the end.

## 6. Check frames, then render

```bash
python3 $S/render.py --video cut.mp4 --plan plan.json --preview 0.5,2.6,4.2,7.4
```
It prints where every `auto` title went. Open every `preview_*.jpg`: nothing on the face, words spelled right, nothing cut off, captions readable.

```bash
python3 $S/render.py --video cut.mp4 --plan plan.json --out edited.mp4 --sheet result_sheet.jpg
```
About 10-15 seconds of rendering per second of video. Look at `result_sheet.jpg` before handing it over.

## 7. Themes and colours

`"theme": "terracotta"` (rust words with a light-to-dark shade, white/grey canvas, beige star, dark pills, cyan scan) or `"brand"` (purple + orange).
Override any colour with `"theme_colors": {"title1": [r,g,b], "title2": [r,g,b], "a": [...], "b": [...], "scan": [...]}`.
Colour names usable anywhere: `"a"`, `"a2"`, `"b"`, `"b2"`, `"b3"`, `"ink"`, `"white"`, `"red"`, or `[r,g,b]`.

## 8. Punchy look (optional extra effects)

Camera (`"camera"`): `punch` (`t`,`dur`,`zoom`,`x`,`y`), `shake` (`t`,`dur`,`amp`), `whip` (`t`,`dir`), `drift` (`t0`,`t1`,`amount`).
Layout (`"layout"`): `card` (`t0`,`t1`,`scale`,`rot`,`y`) on a coloured background.

| type | key fields |
|---|---|
| `word` | `text`, `t0`,`t1`, `x`,`y`, `size`, `anim` `pop`/`slam`/`slide`/`drop`/`stretch`, `color`, `box`, `glow`, `rot`, `hide_captions` |
| `counter` | `from`,`to`, `t0`,`t1`, `dur`, `prefix`,`suffix`, `digits` `en`/`ar`, `label`, `size` |
| `particles` | `kind` `money`/`coins`/`hearts`/`confetti`/`stars`/`emoji`, `mode` `rain`/`burst`/`float`, `t0`,`dur`,`t1`, `n`, `x`,`y` |
| `stamp` | `text`, `t0`,`t1`, `x`,`y`, `size`, `rot`, `color` |
| `emoji` | `name`, `t0`,`t1`, `x`,`y`, `size`, `rot` |
| `underline` / `circle` / `arrow` | hand-drawn marks (`x0`,`x1`,`y` / `x`,`y`,`rx`,`ry` / `x0`,`y0`,`x1`,`y1`,`bend`) |
| `button`, `typebar`, `timer`, `checklist`, `live`, `notif`, `flash` | app button with a clicking cursor, typing prompt bar, stopwatch, ticking list, LIVE badge, phone notification, light hit |

Emoji names: fire heart hearteyes laugh thumbsup clap party moneywings moneybag moneyface phone bell check star sparkles bulb alarm rocket clapper camera mindblown scream eyes hundred raisehands cool starstruck chart cart gift trophy zap boom pointright memo thinking cry muscle framed hourglass stopwatch robot sparkleheart crown gem loudspeaker speech target link down.

Before / after side by side: `python3 $S/compare.py --raw cut.mp4 --edit edited.mp4 --out before_after.mp4 --title "سطر أول|سطر تاني" --labels "قبل,بعد"`.

## Rules

- Never put text, emoji or stickers on the face.
- One big word on screen at a time, and long enough to read (at least 1.2 s).
- Keep the talk continuous: no jump cuts inside a sentence; trim only the start and the end.
- Write Arabic without diacritics; keep English words in English letters.
- Don't invent numbers the speaker didn't say.
- Deliver `edited.mp4` as a file.

Fonts: Alexandria, IBM Plex Sans Arabic, Lalezar (SIL Open Font License). Emoji images: Noto Color Emoji (OFL / Apache 2.0).
Person segmentation: PP-HumanSeg from the OpenCV model zoo (Apache 2.0). See `LICENSES.txt`.