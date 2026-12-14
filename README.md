# CardLens

**Read the holder's name, card number and expiry date from photos of an ID card, driving licence or similar card, fully offline, with a small local vision language model.**

CardLens finds the card in a photo, checks that the photo is good enough to read, reads the details with [VisionPsy2](#2-the-vision-model) running in [llama.cpp](https://github.com/ggml-org/llama.cpp), and tells you whether the card is still valid. No photo ever leaves your computer.

![CardLens reading a German driving licence](Test1_Results.png)

---

## Features

- **Card detection:** a Faster R-CNN detector finds the card and cuts it out of the photo.
- **Quality checks before reading:** blurry, dark, overexposed, glare-covered or too-small photos are stopped in milliseconds, with a clear tip on how to take a better photo.
- **Quick readability check:** a short LLM call on a small copy of the card confirms the text is legible before the full read.
- **Reads only what matters:** the holder's name, card number and expiry date (`valid until`).
- **Validity status:** the expiry date is compared with today's date: *valid*, *expires soon* (30 days or less), *expired*, or *unknown*.
- **Impossible dates are rejected:** a month must be 01–12 and the day must exist. A misread date such as `17/31` triggers a second, date-only reading instead of a wrong answer.
- **Several photos, one answer:** every good photo is read, and each detail is chosen by majority vote. Disagreements are flagged (`2 of 3 photos agree - check it`).
- **Web app and command line:** upload photos or use the webcam in the browser, or run it from the terminal.
- **Starts the model for you:** `llama-server` is started and stopped automatically.

## How it works

```mermaid
flowchart LR
    A[Photo] --> B[Card detector<br/>Faster R-CNN]
    B -->|card found| C[Quality check<br/>OpenCV, ms]
    C -->|sharp, bright, no glare| D[Quick check<br/>LLM: readable?]
    D -->|yes| E[Read details<br/>name, number, expiry]
    E --> F[Vote across photos<br/>+ validity check]
    B -->|no card| X[Ask for a new photo]
    C -->|blurry, dark, ...| X
    D -->|no| X
```

| Step | What it does | Time |
|---|---|---|
| 1. Detect | Finds the card and cuts it out with a small border | ~0.5–2 s (CPU) |
| 2. Quality check | Measures card size, sharpness, brightness and glare on the cut-out card only | a few ms |
| 3. Quick check | Asks the LLM on a 768 px copy: *is the text readable?* | ~1 s |
| 4. Read | Reads name, card number and expiry date from the enlarged card (JSON output enforced by a schema) | a few seconds |
| 5. Combine | Majority vote across photos, date validation, validity status | instant |

## Project structure

```
CardLens/
├── scripts/
│   ├── app.py                  # Web front end (Gradio)
│   ├── card_detect_read.py     # Detection, quality checks, LLM reading, command line
│   ├── id-card-detector/       # Card detector (not in the repo, see Setup)
│   └── VisionPsy2-850M-GGUF/   # Model files (not in the repo, see Setup)
├── frontend.png, CameraLive.png, Test1.png, Test1_Results.png   # Screenshots
└── README.md
```

## Setup

### Requirements

- Python 3.10 or newer
- [llama.cpp](https://github.com/ggml-org/llama.cpp) with `llama-server` (on the `PATH`, or passed with `--llama-server`)
- A webcam, if you want to take photos with the camera

### 1. Clone and install

```bash
git clone https://github.com/GVanave/cardlens.git
cd cardlens
python -m venv venv
```

Activate the virtual environment. On Windows:

```bash
venv\Scripts\activate
```

On macOS and Linux:

```bash
source venv/bin/activate
```

Then install the packages:

```bash
pip install tensorflow opencv-python numpy gradio
```

### 2. The vision model

Download the VisionPsy2-850M GGUF files and put them in a folder **inside `scripts/`**:

```
scripts/VisionPsy2-850M-GGUF/
├── VisionPsy2-850M-q4_k_m-imat.gguf     # the model
└── mmproj-VisionPsy2-850M-q8.gguf       # the vision projector
```

CardLens finds them automatically: the `.gguf` file with `mmproj` in its name is the vision projector, and the other one is the model. To use files stored elsewhere, pass `--model path/to/model.gguf --mmproj path/to/mmproj.gguf`.

### 3. The card detector

```bash
git clone https://github.com/mesutpiskin/id-card-detector scripts/id-card-detector
```

The detector file must end up at `scripts/id-card-detector/model/frozen_inference_graph.pb`. For another location, use `--detector path/to/frozen_inference_graph.pb`.

## Usage

### Web app

Run from the repository root:

```bash
python -m scripts.app
```

This starts `llama-server`, loads the detector and opens **http://127.0.0.1:7860** in your browser.

1. Upload photos (**Upload several photos**), or take them with the webcam and press **Add photo** after each one. Two or three photos of the same card give the most reliable result.
2. Press **Read card**.
3. Read the result:
   - **Green box:** the card was read. Name, card number and expiry date appear, each with a copy button.
   - **Validity box:** green when valid, yellow when it expires soon, red when expired.
   - **Orange box:** no photo was good enough. It says why (blurry, too dark, glare, …), so you can take new photos.
   - **Each photo table:** the sharpness and result of every photo, including the ones that were left out.

Press `Ctrl + C` in the terminal to stop the app and the model server.

![Web app](frontend.png)

### Command line

One photo:

```bash
python scripts/card_detect_read.py photo.jpg
```

Several photos of the same card:

```bash
python scripts/card_detect_read.py photo1.jpg photo2.jpg photo3.jpg
```

Take the photos with the webcam (`SPACE` takes a photo, `ENTER` finishes early, `ESC` cancels):

```bash
python scripts/card_detect_read.py --camera --photos 3
```

Example output:

```
Card read from 3 of 3 photo(s) in 14.2s:
   Name:         ERIKA MUSTERMANN   [3 of 3 photos agree]
   Card number:  L01X00T47          [2 of 3 photos agree - check it]
   Valid until:  02.08.2031         [3 of 3 photos agree]
   Status:       VALID until 02.08.2031 (1692 days left).
```

If no photo is readable, the script explains why and asks for new photo paths, or `c` for the camera.

**Saved files** (next to the photo, or in `--output-dir`):

| File | Content |
|---|---|
| `<photo>_detected.jpg` | The photo with the detected card boxed in green |
| `<photo>_card.png` | The cut-out card |
| `<photo>_result.txt` | Name, card number, expiry date and status |
| `<photo>_result.json` | The same as JSON, plus `expiry_date` (ISO), `status`, `photos_used` and `photos_total` |

**Exit codes:** `0` = card read, `1` = error, `2` = no readable photo.

## Options

Both `scripts/app.py` and `scripts/card_detect_read.py` take these options. Run either with `--help` for the full list.

| Option | Default | Description |
|---|---|---|
| `--min-sharpness` | `80` | Blur limit. Lower accepts blurrier photos. Each run prints the measured value, to help you tune it. |
| `--min-card-px` | `250` | Smallest allowed card height in pixels |
| `--max-glare` | `0.06` | Largest allowed share of blown-out white pixels |
| `--min-score` | `0.6` | Detector confidence threshold (0–1) |
| `--skip-quick-check` | off | Skip the quick LLM readability check |
| `--force` | off | Read the card even if the quality checks fail |
| `--photos` | `3` | Number of photos to take with `--camera` |
| `--output-dir` | next to the photo | Where to save results |
| `--model`, `--mmproj` | found in `scripts/` | Model and vision projector `.gguf` files |
| `--llama-server` | from `PATH` | Path to the `llama-server` executable |
| `--server` | `http://127.0.0.1:8080` | llama-server address. A server already running there is reused. |
| `--server-args` | | Extra llama-server options, e.g. `"-ngl 99"` to run on the GPU |
| `--ctx-size` | `8192` | llama-server context size |
| `--ui-port` | `7860` | Web app port (web app only) |

## Expiry date rules

The printed date is turned into a real date and compared with today's date.

| Printed | Understood as |
|---|---|
| `02.08.2031`, `02/08/31`, `02-08-2031` | 2 August 2031 (day first, as on European cards) |
| `2031-08-02` | 2 August 2031 |
| `02 AUG 2031`, `02. Aug. 2031`, `02 MÄR 2031` | English and German month names |
| `08/31`, `08/2031` | Month and year only (bank cards): valid to the end of August 2031 |

A date is **rejected** when the month isn't 01–12, the day doesn't exist (e.g. 31.02), or the year is more than 30 years ago or more than 15 years ahead. The model is then asked once more for the date only. If that answer is impossible too, the status says the date couldn't be read, instead of guessing.

## Troubleshooting

| Problem | Solution |
|---|---|
| `llama-server was not found` | Pass `--llama-server "C:\path\to\llama-server.exe"` |
| `Detector not found` | Clone the detector into `scripts/id-card-detector` (see [Setup](#3-the-card-detector)) or pass `--detector` |
| `No vision model found` | Put both `.gguf` files in a folder inside `scripts/`, or pass `--model` and `--mmproj` |
| `ModuleNotFoundError: No module named 'scripts'` | Start the web app from the repository root with `python -m scripts.app` |
| llama-server stops while starting | Read the last lines of `scripts/llama-server.log` |
| Sharp photos are called blurry | Lower **Minimum sharpness** in the web app's settings, or use `--min-sharpness 50` |
| Good photos are called unreadable | Untick the quick LLM check, or use `--skip-quick-check` (the small model can be wrong here) |
| Everything is slow | With an NVIDIA GPU, add `--server-args "-ngl 99"` |
| The expiry date is misread | Take a closer photo of the date, or use several photos so the majority vote can correct it |

## Limitations

- VisionPsy2-850M is a very small model. It can miss part of a name or confuse similar characters (1/7, 0/O). Using several photos and the agreement notes helps. Always check important results by hand.
- The detector returns a straight box, so a strongly tilted card isn't straightened. Hold the card flat and straight to the camera.
- Dates are read day first. A month-first date such as `08/31/2031` is only recognised when the day is above 12.

## Roadmap

### 1. Fine-tuning the small language model (SLM)

VisionPsy2-850M is a general vision model. Fine-tuning it on cards should make it much more accurate at reading names, card numbers and dates, while staying small enough to run offline.

- [ ] **Build a dataset:** images of synthetic and specimen cards (e.g. "Erika Mustermann") with the correct answer as JSON (`name`, `card_number`, `valid_until`). No real personal data.
- [ ] **Augment realistically:** blur, glare, low light, rotation, perspective, fingers over the edge and cluttered backgrounds, so the model learns from photos like the ones users really take.
- [ ] **Teach the hard cases:** similar characters (1/7, 0/O/8, 1/I), two-line names, month/year-only dates, and "unreadable": the model should answer with an empty string instead of guessing.
- [ ] **Train efficiently:** LoRA or QLoRA adapters on the language part, which works on a single consumer GPU.
- [ ] **Measure before and after:** exact match per field, character error rate, date accuracy, and how often the model returns a wrong answer instead of an empty one, on a fixed test set never used for training.
- [ ] **Export for llama.cpp:** merge the adapters, convert to GGUF and quantize (e.g. `q4_k_m`), so the fine-tuned model is a drop-in replacement through `--model`.

### 2. Deploying the application

- [ ] **Docker:** one `docker compose up` that starts `llama-server` with the model and the web app, with versions pinned, on CPU or GPU.
- [ ] **REST API:** an HTTP endpoint (e.g. `POST /read-card`, photos in, JSON out), so other systems can use CardLens without the web page.
- [ ] **Desktop app:** a Windows installer that includes Python, the detector and the model, so no setup is needed.
- [ ] **Phone access:** HTTPS for the web app, which phone browsers require for the camera.
- [ ] **Edge devices:** running on small offline hardware such as an NVIDIA Jetson or a mini PC, for reception desks or kiosks.
- [ ] **Privacy by design:** no storage of photos by default, automatic deletion of results, and an audit log without personal data, in line with the GDPR.

### 3. Other improvements

- [ ] **Automatic capture:** the camera takes the photos by itself as soon as the card is detected, sharp, well lit and held still, with live instructions on screen.
- [ ] **Faster detector:** a small YOLO model trained on cards, fast enough to check every camera frame.
- [ ] **Straightening:** detect the card's corners and flatten tilted cards before reading.
- [ ] **MRZ cross-check:** read the machine-readable zone of ID cards and passports and compare its check digits with the printed number and expiry date.

## Privacy

Everything runs locally: photos and results are never sent anywhere. Card photos and results contain personal data, so `.gitignore` keeps `test_data/`, captured photos and all result files out of the repository. Don't commit real cards.

## Credits

- Card detector: [mesutpiskin/id-card-detector](https://github.com/mesutpiskin/id-card-detector) (MIT licence)
- Model server: [llama.cpp](https://github.com/ggml-org/llama.cpp)
- Web interface: [Gradio](https://www.gradio.app/)
- Image processing: [OpenCV](https://opencv.org/) and [TensorFlow](https://www.tensorflow.org/)
