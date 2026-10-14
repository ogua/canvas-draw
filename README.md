# Air Canvas (OpenCV + MediaPipe)

Draw in the air in front of a webcam. A Django web app (register / login, Live Control, gallery) launches
the computer-vision engine `air_canvas_ml.py`, which tracks your **index fingertip** (MediaPipe, 21 hand
landmarks) or a **coloured marker** (HSV segmentation) and turns the movement into strokes.

Beyond drawing it offers:

- **Shape tidying:** rough lines, circles, ellipses, triangles and rectangles snap to clean shapes.
- **Air writing → text:** write capital letters and digits in the air and they are typed out; corrections
  teach the recogniser your handwriting.
- **Performance measurement:** every session records frame rate, capture-to-screen delay, tracking time,
  detection rate and lighting; an optional pointing-accuracy test measures error and jitter. Results are
  on the **Performance** page and export to CSV.

## Requirements

- Windows 10/11, macOS or Linux, with a **webcam**
- **Python 3.10 – 3.13** (`python --version`)
- Internet access for the first setup (Python packages and the 7.5 MB hand model)

The web server must run **on the same computer as the webcam**: the drawing windows open on that machine.

## How to run

### Quick start (Windows)

Double-click **`run.bat`** (or run `run.bat` in a terminal opened in this folder).

On the first run it creates the virtual environment, installs the packages, downloads the hand model and
sets up the database. After that it just starts the app and opens http://127.0.0.1:8000 in your browser.
Press **Ctrl+C** in the terminal to stop the server.

### Step by step (any OS)

Run these in a terminal opened in this folder.

**First time only**

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate              # Windows (PowerShell / cmd)
# source .venv/bin/activate         # macOS / Linux

# 2. Install the packages
pip install -r requirements.txt

# 3. Download the MediaPipe hand model (skip if models_ml/hand_landmarker.task already exists)
curl -L -o models_ml/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

# 4. Create the database (also adds the default colours and brushes)
python manage.py migrate

# 5. Optional: an admin account for http://127.0.0.1:8000/admin
python manage.py createsuperuser
```

**Every time**

```bash
.venv\Scripts\activate              # or: source .venv/bin/activate
python manage.py runserver
```

Then open **http://127.0.0.1:8000** in your browser.

### Using the app

1. **Create an account** (or log in).
2. Open **Live Control**, choose a tracking mode and click **Get Started**.
   - *Hand tracking (MediaPipe)*: draw with your index finger. Recommended.
   - *Colour marker (HSV)*: draw with a brightly coloured object, e.g. a blue pen cap.
   - Tick **Low-light enhancement** if the room is dim.
   - Tick **pointing-accuracy test** to measure accuracy first (hold your fingertip on 9 dots, ~30 s).
3. After a few seconds two windows open: **Output** (camera + strokes + buttons) and **Paint** (clean
   white canvas). Both can be resized or maximised.
4. Draw (see the controls below). Point at **SAVE** or press `s` to save a PNG; **RECORD** or `r` records an MP4.
   Turn on **SHAPE** to tidy shapes, or **TEXT** to write words (see below).
5. Finish by clicking **Stop** on Live Control, pressing `q` in the Output window, or closing the window.
   Unsaved work is saved automatically.
6. Open **My Drawings** to view, download or delete your drawings and air-written text. **Continue**
   reopens a drawing in a new session so you can keep working on it.
7. Open **Performance** for frame rate, delay, detection and accuracy results by session, lighting and
   mode. **Export CSV** gives the raw numbers for your report.

### Running the engine without the web app

```bash
python air_canvas_ml.py                      # hand tracking
python air_canvas_ml.py --mode color         # colour-marker tracking
python air_canvas_ml.py --enhance            # low-light enhancement on
python air_canvas_ml.py --camera 1           # use a second webcam
python air_canvas_ml.py --load drawing.png   # continue a saved drawing
python air_canvas_ml.py --accuracy-test      # start with the pointing-accuracy test
python air_canvas_ml.py --help               # all options
```

Files (drawings, text, recordings, `metrics.json`) are written to `media/drawings/local/` unless you pass
`--output-dir`.

## Controls

| Gesture / key | Action |
|---|---|
| Index finger up only | Draw |
| Index + middle finger up | Lift pen / move; point at a button to press it |
| Fist or open palm | Pause tracking |
| Buttons | CLEAR, BLUE, GREEN, RED, YELLOW, BRUSH+, BRUSH−, ERASER, RECORD, SAVE, UNDO, SHAPE, TEXT |
| Keys (Output window) | `s` save, `u` undo, `c` clear, `e` eraser, `1`–`4` colours, `+`/`-` brush size, `r` record, `l` low-light on/off, `h` shapes, `t` text, `q`/Esc quit |
| Keys in TEXT mode | `Backspace` delete, `Space` / `Enter` spacing, `Tab` then a letter/digit corrects the last character |

### Shape tidying (SHAPE / `h`)

Draw a shape in one stroke and lift the pen. A near-straight stroke becomes a line; a closed stroke
becomes a circle, ellipse, triangle, rectangle (level rectangles are squared up) or 5–6-sided polygon.
Scribbles stay as drawn. **UNDO** returns to before the stroke.

### Air writing (TEXT / `t`)

Write one **capital letter or digit** at a time, using as many strokes as you need, then pause for about
a second: it is read and appears in the text bar. Strokes in text mode are grey and are not added to the
drawing. If a character is misread, press `Tab` and then the correct key: it is fixed and saved as an
example of your handwriting (`media/drawings/<user>/handwriting.json`), so recognition improves with use.
**SAVE** stores the text as a `.txt` file, shown under My Drawings.

The recogniser compares the shape of what you wrote with templates rendered from OpenCV's Hershey stroke
fonts, plus your own corrections, using point-cloud (Chamfer) distance. It needs no training data. On
synthetic tests it reads 100% of a held-out font and about 86% of heavily distorted letters; similar
pairs (O/0/Q/D, 5/S/8) are the usual mistakes.

### Performance measurement

Every session writes `metrics.json` next to its drawings, refreshed every 5 s:

| Measure | Meaning |
|---|---|
| FPS | Frames processed per second (start-up excluded) |
| Delay (mean, p95) | Camera frame captured → result on screen, in ms |
| Tracking time | Time spent in MediaPipe / HSV tracking per frame |
| Found | Share of frames where a hand or marker was detected |
| Lighting | Mean frame brightness → low / normal / bright |
| Accuracy test | Hit rate, mean error (px), jitter raw vs smoothed (px), time to reach a target (s) |

These replace estimated figures in the report with measured ones: run sessions in different lighting
and modes, then use the Performance page tables or the CSV export.

In colour mode, adjust the sliders in the **Color detectors** window until only the marker is white in
the **Mask** window (the defaults suit a blue marker).

**Tips:** face a light source rather than a window, keep your hand 40–80 cm from the camera, and use a
plain background.

## Configuration

Optional environment variables, set before `python manage.py runserver`:

| Variable | Default | Meaning |
|---|---|---|
| `AIR_CANVAS_CAMERA` | `0` | Webcam index used by Live Control (`1`, `2`… for other cameras) |
| `AIR_CANVAS_SECRET_KEY` | development key | Django secret key; set your own outside your own PC |
| `AIR_CANVAS_DEBUG` | `1` | `0` turns off debug mode |
| `AIR_CANVAS_ALLOWED_HOSTS` | `localhost,127.0.0.1` | Comma-separated host names |

PowerShell example: `$env:AIR_CANVAS_CAMERA = "1"; python manage.py runserver`

## Troubleshooting

| Problem | Fix |
|---|---|
| Session log says *could not open camera* | Close other apps using the webcam (Zoom, Teams, Camera app), check Windows **Settings → Privacy → Camera** allows desktop apps, or try `AIR_CANVAS_CAMERA=1`. |
| *hand tracking unavailable … using colour-marker mode* | `models_ml/hand_landmarker.task` is missing; download it (step 3). |
| Windows don't appear after **Get Started** | Wait 5–10 s on the first run while the model loads; check the session log on Live Control; they may open behind the browser. |
| Camera unplugged mid-session | The engine shows *reconnecting* and resumes when the camera is back; your drawing is kept. |
| Lines are jittery or missed | Improve lighting or tick **Low-light enhancement**; keep only one hand in view. |
| `pip install` times out | `pip install --default-timeout=120 -r requirements.txt` |
| Port 8000 is busy | `python manage.py runserver 8080`, then open http://127.0.0.1:8080 |

## Project layout

| Path | Purpose |
|---|---|
| `air_canvas_ml.py` | Engine: threaded capture with reconnect, tracking, gestures, smoothing, canvas, toolbar, save/load/record |
| `canvas_engine/` | Shape tidying, air-writing recogniser, session metrics, pointing-accuracy test |
| `Air_Canvas/` | Django settings and URLs |
| `authentification/` | Register, login, logout |
| `aircanvas/` | Home page, gallery, Performance page, models (Color, Brush, Project, SavedProject from the ERD in Fig. 4.2, plus SessionMetrics) |
| `live/` | Live Control page; `process_manager.py` starts/stops the engine per user |
| `models_ml/` | MediaPipe `hand_landmarker.task` model |
| `media/drawings/<user>/<session>/` | Saved PNG drawings, MP4 recordings and the session log |
| `run.bat` | One-click setup and start on Windows |

## Tests

```bash
python manage.py test
```

Covers gesture classification, smoothing, canvas/undo/eraser, save/load, low-light enhancement, camera
reconnection, toolbar buttons, HSV marker detection, PNG/MP4 output, model loading, shape tidying,
air-writing recognition and learning, metrics and the accuracy test, the Performance page and CSV,
authentication, the start/stop session flow (including after a server restart), continuing a drawing and
per-user access to saved files. No webcam is needed.
#   c a n v a s - d r a w  
 