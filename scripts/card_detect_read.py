"""Read the holder's name, card number and expiry date from one or more photos of a card.

For every photo:
1. The Faster R-CNN detector from github.com/mesutpiskin/id-card-detector (MIT licence)
   finds the card.
2. OpenCV cuts it out and checks the photo quality in milliseconds:
   size, sharpness (blur), brightness and glare.
3. A quick, cheap LLM call on a small copy of the card asks only "is the text readable?".
4. Only if both checks pass, the LLM reads the name, card number and expiry date.

With several photos of the same card, each good photo is read and, for every detail, the
answer most photos agree on wins. The expiry date is then compared with today's date, so the
output also says whether the card is still valid.

If no photo is good enough, the script says why and asks for new photos: file paths, or
pictures taken with the camera (with a live sharpness meter).

The script starts llama-server by itself (and stops it at the end) unless one is already
running at --server. It finds the model in a folder next to this script: the .gguf file
whose name contains "mmproj" is the vision projector, the other .gguf file is the model.

Usage:  python card_detect_read.py photo.jpg
        python card_detect_read.py photo1.jpg photo2.jpg photo3.jpg
        python card_detect_read.py --camera --photos 3
        python app.py                                (web front end, see app.py)
Needs:  pip install tensorflow opencv-python numpy
        llama-server from llama.cpp, on the PATH or given with --llama-server

Exit codes: 0 = card read, 1 = error, 2 = no readable photo (new photos are needed).
"""
import argparse
import atexit
import base64
import calendar
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up messages

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DETECTOR = os.path.join(HERE, "id-card-detector", "model", "frozen_inference_graph.pb")
DEFAULT_SERVER = "http://127.0.0.1:8080"
SERVER_LOG = os.path.join(HERE, "llama-server.log")

# Talk to the local server directly, never through a proxy from the environment.
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# What to tell the user for each kind of problem.
ADVICE = {
    "no_card": "No card was found. Put the whole card in the frame, on a plain, darker background.",
    "too_small": "The card is too small in the photo. Move closer so the card fills most of the frame.",
    "blurry": "The photo is blurry. Hold the phone still, tap the card to focus, and use more light.",
    "too_dark": "The photo is too dark. Take it in brighter light, or turn on a lamp.",
    "too_bright": "The photo is overexposed. Move away from direct light or turn off the flash.",
    "glare": "There is glare on the card. Tilt the card slightly or move away from the light.",
    "cut_off": "Part of the card is cut off. Make sure all four corners are in the photo.",
    "not_a_card": "The model does not see a card in the cut-out. Take the photo again.",
    "unreadable": "The name or card number could not be read. Take a sharper, closer photo.",
    "bad_file": "The file could not be opened as an image. Use a JPG or PNG photo.",
    "other": "The text is hard to read. Take a new, sharp photo in good light.",
}

# --- Prompts and JSON schemas for the LLM -----------------------------------------------------

CHECK_PROMPT = (
    "Look at this card photo. Can a person read the small printed text on it clearly? "
    "Answer readable=false if the text is blurry, covered by glare, too dark, too small, "
    "or cut off, and name the main problem. Reply with JSON only."
)
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "readable": {"type": "boolean"},
        "problem": {"type": "string", "enum": ["none", "blurry", "glare", "too_dark",
                                               "too_small", "cut_off", "not_a_card", "other"]},
    },
    "required": ["readable", "problem"],
}

DATE_RULES = (
    "Rules for the expiry date: a month is always 01 to 12, never higher, and a day is 01 to 31. "
    "On cards that show only month and year (MM/YY, e.g. 08/29), the first number is the "
    "month. Today is {today}. Cards are valid for at most about 15 years, so a real expiry "
    "date lies before {latest_year}. If you read a month above 12 or another impossible date, "
    "you misread a digit (1 and 7, 0 and 8, 1 and 4 look alike): look at the date again. "
    "If you still cannot read it with certainty, use an empty string. Never guess."
)
READ_PROMPT = (
    "This image shows one identity, membership, bank or similar card. "
    "Find only these details and copy each exactly as printed:\n"
    "- name: the card holder's full name (given names and surname), in the order printed. "
    "Use only the person's name, never a field label such as 'Name' or 'Surname', and not "
    "the name of the issuer, company or country.\n"
    "- card_number: the main card or document number, usually labelled e.g. 'Card No.', "
    "'Document No.', 'ID No.', 'Ausweisnummer' or 'Kartennummer'. Copy it with its letters, "
    "digits and spaces as printed. Do not use the machine-readable zone (lines with '<<<').\n"
    "- valid_until: the expiry date, usually labelled e.g. 'Valid until', 'Valid thru', "
    "'Expiry', 'Exp', 'Gültig bis' or 'Date of expiry'. Copy the date exactly as printed. "
    "Never use the date of birth or the date of issue.\n"
    + DATE_RULES + "\n"
    "Do not translate, correct, reformat or guess. Use an empty string for any detail that "
    "is not on the card or that you cannot read clearly. "
    "If the card is too blurry to read these details reliably, set readable to false. "
    "Reply with JSON only."
)
# Asked once more, only when the first answer was not a possible date.
DATE_PROMPT = (
    "This image shows one card. Read only its expiry date, usually labelled e.g. 'Valid until', "
    "'Valid thru', 'Expiry', 'Exp' or 'Gültig bis'. Earlier it was read as '{wrong}', which is "
    "impossible: {reason}. Look closely at each digit and copy the date exactly as printed.\n"
    + DATE_RULES + " Reply with JSON only."
)
DATE_SCHEMA = {"type": "object", "properties": {"valid_until": {"type": "string"}},
               "required": ["valid_until"]}
MAX_YEARS_AHEAD = 15   # no card is valid for longer than this
MAX_YEARS_BACK = 30    # older expiry dates are treated as misreadings


def date_rules(today=None):
    today = today or datetime.date.today()
    return {"today": today.strftime("%d.%m.%Y"), "latest_year": today.year + MAX_YEARS_AHEAD + 1}


READ_SCHEMA = {
    "type": "object",
    "properties": {
        "readable": {"type": "boolean"},
        "name": {"type": "string"},
        "card_number": {"type": "string"},
        "valid_until": {"type": "string"},
    },
    "required": ["readable", "name", "card_number", "valid_until"],
}
# The details read from the card, with the labels used in the output.
FIELDS = {"name": "Name", "card_number": "Card number", "valid_until": "Valid until"}


class ServerError(Exception):
    """llama-server could not be started or reached, or gave an error."""


# --- Starting and stopping llama-server -------------------------------------------------------

def find_model_files(folder=HERE):
    """Find (model.gguf, mmproj.gguf) in the folders next to this script."""
    model = mmproj = None
    skip = {"id-card-detector", "venv", ".venv", "__pycache__", "node_modules"}
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in skip)
        for name in sorted(files):
            if name.lower().endswith(".gguf"):
                path = os.path.join(root, name)
                if "mmproj" in name.lower():
                    mmproj = mmproj or path
                else:
                    model = model or path
    return model, mmproj


def server_ready(server):
    """True when llama-server answers /health with 200 (it answers 503 while loading)."""
    try:
        with LOCAL.open(server.rstrip("/") + "/health", timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def stop_server(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()


def start_server(args):
    """Start llama-server unless one already runs at args.server. Returns the process or None."""
    if server_ready(args.server):
        print(f"Using the llama-server already running at {args.server}")
        return None
    if args.no_start_server:
        raise ServerError(f"No llama-server running at {args.server}, and --no-start-server is set.")

    exe = args.llama_server or shutil.which("llama-server")
    if not exe or not (os.path.isfile(exe) or shutil.which(exe)):
        raise ServerError("llama-server was not found. Install llama.cpp and put llama-server "
                          "on the PATH, or pass --llama-server C:\\path\\to\\llama-server.exe")
    found_model, found_mmproj = find_model_files()
    model, mmproj = args.model or found_model, args.mmproj or found_mmproj
    if not model or not mmproj:
        raise ServerError("No vision model found. Pass --model model.gguf --mmproj mmproj.gguf")

    address = urllib.parse.urlparse(args.server)
    command = [exe, "-m", model, "--mmproj", mmproj,
               "--host", address.hostname or "127.0.0.1", "--port", str(address.port or 8080),
               "-c", str(args.ctx_size)]
    command += shlex.split(args.server_args or "", posix=os.name != "nt")
    print(f"Starting llama-server with {os.path.basename(model)} "
          f"(log: {SERVER_LOG})...")
    log = open(SERVER_LOG, "w", encoding="utf-8", errors="replace")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    atexit.register(stop_server, process)
    atexit.register(log.close)

    deadline = time.monotonic() + args.server_timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            log.flush()
            with open(SERVER_LOG, encoding="utf-8", errors="replace") as file:
                tail = "".join(file.readlines()[-15:])
            raise ServerError(f"llama-server stopped (exit code {process.returncode}). "
                              f"Last lines of {SERVER_LOG}:\n{tail}")
        if server_ready(args.server):
            print(f"llama-server is ready at {args.server}")
            return process
        time.sleep(0.5)
    stop_server(process)
    raise ServerError(f"llama-server did not become ready in {args.server_timeout}s. "
                      f"See {SERVER_LOG}")


# --- 1. Detection -----------------------------------------------------------------------------

def load_detector(path):
    """Load the card detector once. Returns a function: picture -> (box, score)."""
    if not os.path.isfile(path):
        sys.exit(f"Detector not found: {path}\n"
                 "Run: git clone https://github.com/mesutpiskin/id-card-detector")
    import tensorflow as tf
    graph = tf.compat.v1.GraphDef()
    with open(path, "rb") as file:
        graph.ParseFromString(file.read())
    wrapped = tf.compat.v1.wrap_function(
        lambda: tf.compat.v1.import_graph_def(graph, name=""), [])
    run = wrapped.prune("image_tensor:0", ["detection_boxes:0", "detection_scores:0"])

    def detect(picture):
        boxes, scores = run(tf.constant(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)[None]))
        top, left, bottom, right = boxes[0][0].numpy()
        height, width = picture.shape[:2]
        box = (int(left * width), int(top * height), int(right * width), int(bottom * height))
        return box, float(scores[0][0])

    return detect


def cut_out(picture, box, border=0.03):
    """Cut out the card with a small border (no resizing)."""
    x1, y1, x2, y2 = box
    height, width = picture.shape[:2]
    pad_x, pad_y = int((x2 - x1) * border), int((y2 - y1) * border)
    return picture[max(y1 - pad_y, 0):min(y2 + pad_y, height),
                   max(x1 - pad_x, 0):min(x2 + pad_x, width)].copy()


def resize_to(picture, longest_side, enlarge=False):
    """Scale so the longest side is `longest_side` pixels (only shrink unless enlarge=True)."""
    scale = longest_side / max(picture.shape[:2])
    if scale < 1 or (enlarge and scale > 1):
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=method)
    return picture


# --- 2. Fast quality check with OpenCV --------------------------------------------------------

def sharpness(picture):
    """Variance of the Laplacian, measured at a fixed width so values are comparable.
    Higher = sharper. Typical: < 60 blurry, 60-120 borderline, > 120 sharp."""
    gray = picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    scale = 1000 / gray.shape[1]
    gray = cv2.resize(gray, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def check_quality(picture, box, card, args):
    """Return (problems, warnings, measurements). Runs in a few milliseconds."""
    problems, warnings = [], []
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    measured = {
        "card_px": min(card.shape[:2]),
        "sharpness": sharpness(gray),
        "brightness": float(gray.mean()),
        "glare": float((gray >= 250).mean()),
    }
    if measured["card_px"] < args.min_card_px:
        problems.append("too_small")
    if measured["sharpness"] < args.min_sharpness:
        problems.append("blurry")
    if measured["brightness"] < 50:
        problems.append("too_dark")
    elif measured["brightness"] > 225:
        problems.append("too_bright")
    if measured["glare"] > args.max_glare:
        problems.append("glare")

    # A card that touches the photo edge is probably cut off.
    x1, y1, x2, y2 = box
    height, width = picture.shape[:2]
    margin = 0.005 * max(height, width)
    if x1 <= margin or y1 <= margin or x2 >= width - margin or y2 >= height - margin:
        warnings.append("cut_off")
    return problems, warnings, measured


# --- 3 and 4. LLM calls -----------------------------------------------------------------------

def ask_llm(picture, prompt, schema, server, max_tokens, timeout):
    """Send one image + prompt to llama-server. Returns (parsed JSON or None, raw reply)."""
    ok, jpg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ServerError("Could not encode the image.")
    url = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()
    payload = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": prompt}]}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "reply", "schema": schema}},
    }
    request = urllib.request.Request(
        server.rstrip("/") + "/v1/chat/completions",
        json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with LOCAL.open(request, timeout=timeout) as response:
            raw = json.load(response)["choices"][0]["message"]["content"] or ""
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise ServerError(f"llama-server returned an error {error.code}: {detail}")
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ServerError(f"Cannot reach llama-server at {server} ({error}). Is it running?")
    try:
        return json.loads(raw[raw.index("{"):raw.rindex("}") + 1]), raw
    except ValueError:
        return None, raw


def quick_llm_check(card, args, log=print):
    """Small image, tiny answer: takes about a second. Returns a problem key or None."""
    small = resize_to(card, args.check_size)
    data, raw = ask_llm(small, CHECK_PROMPT, CHECK_SCHEMA, args.server,
                        max_tokens=40, timeout=60)
    if data is None:
        log(f"   Quick check gave no usable answer, continuing. Reply: {raw[:200]}")
        return None
    if data.get("readable", True):
        return None
    problem = data.get("problem", "other")
    return problem if problem in ADVICE and problem != "none" else "other"


def read_details(card, args, log=print):
    """Full read on the enlarged card. Returns (details dict, problem key or None)."""
    big = resize_to(card, 1600, enlarge=True)
    prompt = READ_PROMPT.format(**date_rules())
    data, raw = ask_llm(big, prompt, READ_SCHEMA, args.server, max_tokens=300, timeout=300)
    if data is None:
        log(f"   The model did not return JSON. Reply: {raw[:300]}")
        return dict.fromkeys(FIELDS, ""), "unreadable"
    details = {key: " ".join(str(data.get(key) or "").split()) for key in FIELDS}

    # An impossible expiry date (e.g. month 17) is a misreading: ask once more for the date only.
    wrong = details["valid_until"]
    reason = parse_expiry(wrong)[1] if wrong else None
    if reason:
        log(f"   Impossible expiry date '{wrong}' ({reason}). Asking again for the date only...")
        prompt = DATE_PROMPT.format(wrong=wrong, reason=reason, **date_rules())
        again, _ = ask_llm(big, prompt, DATE_SCHEMA, args.server, max_tokens=40, timeout=120)
        retry = " ".join(str((again or {}).get("valid_until") or "").split())
        if retry and parse_expiry(retry)[0]:
            log(f"   Second reading: '{retry}'")
            details["valid_until"] = retry
        else:
            log(f"   Second reading did not give a possible date ('{retry}').")
    # Without a name and a card number the photo is not good enough.
    if not data.get("readable", True) or not (details["name"] and details["card_number"]):
        return details, "unreadable"
    return details, None


# --- Expiry date: is the card still valid? ----------------------------------------------------

MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "MÄR": 3, "MRZ": 3, "APR": 4, "MAY": 5, "MAI": 5,
          "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "OKT": 10, "NOV": 11,
          "DEC": 12, "DEZ": 12}


def _year(text):
    year = int(text)
    return year + 2000 if year < 100 else year


def _make_date(year, month, day=None):
    """A date, or None if impossible. Without a day: the last day of that month."""
    try:
        if day is None:
            day = calendar.monthrange(year, month)[1]
        return datetime.date(year, month, day)
    except ValueError:
        return None


def parse_expiry(text, today=None):
    """Turn a printed expiry date into a date. Reads day-first dates (31.08.2031, 31/08/31),
    ISO dates (2031-08-31), month names (31 AUG 2031, 31. Aug. 2031) and month/year only
    (08/31, 08/2031), which count as valid to the end of that month.
    Rules: the month must be 01-12, the day must exist in that month, and the year must lie
    between MAX_YEARS_BACK years ago and MAX_YEARS_AHEAD years from today.
    Returns (date, None), or (None, reason) when no possible date is found.
    If several dates are found, the latest one is used."""
    today = today or datetime.date.today()
    earliest, latest = today.year - MAX_YEARS_BACK, today.year + MAX_YEARS_AHEAD
    text = text.upper()
    found, reasons = [], []

    def add(year, month, day=None):
        if not 1 <= month <= 12:
            reasons.append(f"month {month:02d} is not between 01 and 12")
        elif not earliest <= year <= latest:
            reasons.append(f"year {year} is not possible for a card today, "
                           f"expected {earliest} to {latest}")
        elif day is not None and not 1 <= day <= calendar.monthrange(year, month)[1]:
            reasons.append(f"day {day:02d} does not exist in month {month:02d}/{year}")
        else:
            found.append(_make_date(year, month, day))

    full_dates = 0
    for m in re.finditer(r"\b(\d{4})[-./](\d{1,2})[-./](\d{1,2})\b", text):
        full_dates += 1
        add(int(m[1]), int(m[2]), int(m[3]))
    for m in re.finditer(r"\b(\d{1,2})\s*[-./ ]\s*(\d{1,2})\s*[-./ ]\s*(\d{4}|\d{2})\b", text):
        full_dates += 1
        day, month, year = int(m[1]), int(m[2]), _year(m[3])
        if month > 12 >= day:  # written month first, e.g. 08/31/2031
            day, month = month, day
        add(year, month, day)
    for m in re.finditer(r"\b(\d{1,2})\.?\s*([A-ZÄ]{3,})\.?\s*(\d{4}|\d{2})\b", text):
        if MONTHS.get(m[2][:3]):
            full_dates += 1
            add(_year(m[3]), MONTHS[m[2][:3]], int(m[1]))
    if not full_dates:  # month and year only, as on bank cards
        for m in re.finditer(r"\b(\d{1,2})\s*[-./]\s*(\d{4}|\d{2})\b", text):
            add(_year(m[2]), int(m[1]))
        for m in re.finditer(r"\b([A-ZÄ]{3,})\.?\s*(\d{4})\b", text):
            if MONTHS.get(m[1][:3]):
                add(int(m[2]), MONTHS[m[1][:3]])
    if found:
        return max(found), None
    return None, reasons[0] if reasons else "no date found"


def check_validity(valid_until, today=None, soon_days=30):
    """Returns {"status": valid / expiring / expired / unknown / bad_date, "message", "date"}."""
    today = today or datetime.date.today()
    if not valid_until:
        return {"status": "unknown", "date": None,
                "message": "No expiry date was found on the card, so validity is unknown."}
    date, reason = parse_expiry(valid_until, today)
    if date is None:
        return {"status": "bad_date", "date": None,
                "message": f"The expiry date was read as '{valid_until}', which is not a "
                           f"possible date ({reason}). Validity is unknown: take a sharper, "
                           "closer photo of the expiry date, or check it by hand."}
    days = (date - today).days
    shown = f"{date:%d.%m.%Y}"
    count = lambda n: f"{n} day" if n == 1 else f"{n} days"
    if days < 0:
        return {"status": "expired", "date": date,
                "message": f"EXPIRED: the card expired on {shown} ({count(-days)} ago)."}
    if days <= soon_days:
        return {"status": "expiring", "date": date,
                "message": f"VALID, but it expires soon: on {shown} ({count(days)} left)."}
    return {"status": "valid", "date": date,
            "message": f"VALID until {shown} ({count(days)} left)."}


# --- One photo from start to finish -----------------------------------------------------------

def process(picture, detect, args, log=print):
    """Run every step on one BGR photo. Returns a dict; result["problems"] is empty on success."""
    started = time.perf_counter()
    result = {"problems": [], "warnings": [], "score": 0.0, "measured": {},
              "marked": None, "card": None, "details": dict.fromkeys(FIELDS, ""),
              "seconds": 0.0}

    def finish(problems):
        result["problems"] = list(dict.fromkeys(problems))  # keep order, drop repeats
        result["seconds"] = time.perf_counter() - started
        return result

    # 1. Detect the card
    box, score = detect(picture)
    result["score"] = score
    log(f"   Detector score: {score:.2f}")
    if score < args.min_score:
        return finish(["no_card"])

    marked = picture.copy()
    cv2.rectangle(marked, box[:2], box[2:], (0, 255, 0), max(3, picture.shape[1] // 250))
    card = cut_out(picture, box)
    result.update(marked=marked, card=card)

    # 2. Fast OpenCV quality check
    problems, warnings, measured = check_quality(picture, box, card, args)
    result.update(warnings=warnings, measured=measured)
    log("   Quality: card {card_px}px, sharpness {sharpness:.0f} (min {min}), "
        "brightness {brightness:.0f}, glare {glare:.1%}".format(min=args.min_sharpness,
                                                                **measured))
    for warning in warnings:
        log("   Warning: " + ADVICE[warning])
    if problems:
        if not args.force:
            return finish(problems)
        result["warnings"] += problems

    # 3. Quick LLM readability check
    if not args.skip_quick_check and not args.force:
        log("   Quick readability check with the LLM...")
        problem = quick_llm_check(card, args, log)
        if problem:
            return finish([problem])
        log(f"   Readable ({time.perf_counter() - started:.1f}s so far). Reading the card...")

    # 4. Read name, card number and expiry date
    details, problem = read_details(card, args, log)
    result["details"] = details
    if problem and not args.force:
        return finish([problem])
    return finish([])


# --- Several photos of the same card ----------------------------------------------------------

def _same(key, value):
    """The form used to compare answers: case, spaces and (for numbers) separators ignored."""
    value = value.upper()
    if key == "card_number":
        return re.sub(r"[^0-9A-Z]", "", value)
    if key == "valid_until":
        date = parse_expiry(value)[0]
        return date.isoformat() if date else re.sub(r"\s", "", value)
    return " ".join(value.split())


def combine(results):
    """Merge the details read from several good photos by majority vote.
    Ties go to the answer from the sharpest photos. Returns (details, agreement), where
    agreement[key] = (photos that gave the chosen answer, photos that gave any answer)."""
    details, agreement = {}, {}
    for key in FIELDS:
        groups = defaultdict(list)  # comparison form -> results that gave it
        for result in results:
            value = result["details"][key]
            if value:
                groups[_same(key, value)].append(result)
        if key == "valid_until":  # impossible dates (e.g. month 17) only count if nothing else
            possible = {form: group for form, group in groups.items()
                        if parse_expiry(group[0]["details"][key])[0]}
            groups = possible or groups
        if not groups:
            details[key], agreement[key] = "", (0, 0)
            continue
        winner = max(groups.values(), key=lambda group: (
            len(group), sum(r["measured"].get("sharpness", 0) for r in group)))
        best = max(winner, key=lambda r: r["measured"].get("sharpness", 0))
        details[key] = best["details"][key]
        agreement[key] = (len(winner), sum(len(group) for group in groups.values()))
    return details, agreement


def read_card(pictures, detect, args, log=print):
    """Process one or more photos of the same card.
    Returns a summary dict: ok, details, agreement, validity, problems, results, best."""
    results = []
    for number, picture in enumerate(pictures, 1):
        if len(pictures) > 1:
            log(f"Photo {number}/{len(pictures)}")
        if picture is None:
            results.append({"problems": ["bad_file"], "warnings": [], "score": 0.0,
                            "measured": {}, "marked": None, "card": None,
                            "details": dict.fromkeys(FIELDS, ""), "seconds": 0.0})
            continue
        results.append(process(picture, detect, args, log))

    good = [r for r in results if not r["problems"]]
    sharpest = lambda r: r["measured"].get("sharpness", 0)
    best = max(good or [r for r in results if r["marked"] is not None] or results, key=sharpest)
    summary = {"ok": bool(good), "results": results, "best": best, "photos_used": len(good),
               "details": dict.fromkeys(FIELDS, ""), "agreement": {}, "validity": None,
               "problems": [], "seconds": sum(r["seconds"] for r in results)}
    if not good:
        summary["problems"] = list(dict.fromkeys(p for r in results for p in r["problems"]))
        return summary
    summary["details"], summary["agreement"] = combine(good)
    summary["validity"] = check_validity(summary["details"]["valid_until"])
    return summary


def agreement_note(summary, key):
    """E.g. '3 of 3 photos agree', or '' when only one photo gave this detail."""
    agreed, answered = summary["agreement"].get(key, (0, 0))
    if answered < 2:
        return ""
    return f"{agreed} of {answered} photos agree" + ("" if agreed == answered else " - check it")


def summary_lines(summary):
    lines = []
    for key, label in FIELDS.items():
        note = agreement_note(summary, key)
        value = summary["details"][key] or "(not found)"
        lines.append(f"{label + ':':13} {value}" + (f"   [{note}]" if note else ""))
    lines.append(f"{'Status:':13} {summary['validity']['message']}")
    return lines


def save_results(summary, stems):
    """Write the images of each photo and, if the card was read, the details.
    `stems` gives one file name stem per photo. Returns the saved paths."""
    saved = []
    for result, stem in zip(summary["results"], stems):
        for suffix, key in (("_detected.jpg", "marked"), ("_card.png", "card")):
            if result[key] is not None:
                cv2.imwrite(stem + suffix, result[key])
                saved.append(stem + suffix)
    if summary["ok"]:
        stem = stems[0]
        with open(stem + "_result.txt", "w", encoding="utf-8") as file:
            file.write("\n".join(summary_lines(summary)) + "\n")
        validity = summary["validity"]
        with open(stem + "_result.json", "w", encoding="utf-8") as file:
            json.dump({**summary["details"],
                       "expiry_date": validity["date"].isoformat() if validity["date"] else None,
                       "status": validity["status"], "status_message": validity["message"],
                       "photos_used": summary["photos_used"],
                       "photos_total": len(summary["results"])},
                      file, ensure_ascii=False, indent=2)
        saved += [stem + "_result.txt", stem + "_result.json"]
    return saved


# --- Getting photos (command line) ------------------------------------------------------------

def capture_from_camera(args, count=None):
    """Live camera preview with a sharpness meter. SPACE takes a photo, ENTER finishes early,
    ESC cancels. Returns the paths of the photos taken."""
    count = count or args.photos
    if args.no_window:
        print("The camera needs a window; it cannot be used with --no-window.")
        return []
    camera = cv2.VideoCapture(args.camera_index)
    if not camera.isOpened():
        print(f"Cannot open camera {args.camera_index}.")
        return []
    print(f"Camera: take {count} photo(s) of the card. Move it slightly between photos. "
          "SPACE = take photo, ENTER = done, ESC = cancel.")
    title = "Camera: SPACE = take photo, ENTER = done, ESC = cancel"
    paths, flash = [], 0
    try:
        while len(paths) < count:
            ok, frame = camera.read()
            if not ok:
                print("The camera stopped sending pictures.")
                break
            value = sharpness(frame)
            sharp_enough = value >= args.min_sharpness
            view = resize_to(frame, 900)
            if flash:  # short white frame as feedback after a photo
                view = cv2.addWeighted(view, 0.5, view * 0 + 255, 0.5, 0)
                flash -= 1
            cv2.putText(view, f"Photo {len(paths) + 1}/{count}   Sharpness {value:.0f} - "
                              f"{'OK' if sharp_enough else 'hold still'}",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 200, 0) if sharp_enough else (0, 0, 255), 2)
            cv2.imshow(title, view)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                return []
            if key in (10, 13):
                break
            if key == 32:
                path = os.path.join(args.output_dir or ".",
                                    time.strftime(f"capture_%Y%m%d_%H%M%S_{len(paths) + 1}.jpg"))
                cv2.imwrite(path, frame)
                paths.append(path)
                flash = 3
                print(f"Saved {path} (sharpness {value:.0f})")
    finally:
        camera.release()
        cv2.destroyWindow(title)
    return paths


def print_problems(problems):
    print("\nThe card cannot be read from these photos:")
    for problem in problems:
        print("  -", ADVICE.get(problem, ADVICE["other"]))


def ask_for_new_photos(problems, args):
    """Explain what was wrong and ask for new photos. Returns paths, or [] to stop."""
    print_problems(problems)
    if not sys.stdin.isatty():
        return []
    while True:
        answer = input("\nPlease upload or take new photos. Enter one or more photo paths, "
                       "'c' to use the camera, or press Enter to stop: ").strip()
        if not answer:
            return []
        if answer.lower() == "c":
            paths = capture_from_camera(args)
            if paths:
                return paths
            continue
        paths = [p.strip('"\'') for p in shlex.split(answer, posix=os.name != "nt")]
        missing = [p for p in paths if not os.path.isfile(p)]
        if not missing:
            return paths
        print("File not found:", ", ".join(missing))


def show(title, picture, max_side=900):
    cv2.imshow(title, resize_to(picture, max_side))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("images", nargs="*", help="one or more photos of the same card")
    parser.add_argument("--camera", action="store_true", help="take the photos with the camera")
    parser.add_argument("--photos", type=int, default=3,
                        help="how many photos to take with the camera")
    parser.add_argument("--camera-index", type=int, default=0, help="which camera to use")
    parser.add_argument("--detector", default=DEFAULT_DETECTOR, help="frozen_inference_graph.pb")
    parser.add_argument("--output-dir", help="where to save results (default: next to the photo)")

    llm = parser.add_argument_group("LLM server")
    llm.add_argument("--server", default=DEFAULT_SERVER, help="llama-server address")
    llm.add_argument("--llama-server", help="path to llama-server (default: from the PATH)")
    llm.add_argument("--model", help="model .gguf (default: found next to this script)")
    llm.add_argument("--mmproj", help="vision projector .gguf (default: found next to this script)")
    llm.add_argument("--ctx-size", type=int, default=8192, help="llama-server context size")
    llm.add_argument("--server-args", default="",
                     help='extra llama-server options, e.g. "-ngl 99"')
    llm.add_argument("--server-timeout", type=int, default=180,
                     help="seconds to wait for llama-server to load the model")
    llm.add_argument("--no-start-server", action="store_true",
                     help="never start llama-server; only use one that is already running")

    checks = parser.add_argument_group("quality checks")
    checks.add_argument("--min-score", type=float, default=0.6, help="detector threshold 0-1")
    checks.add_argument("--min-sharpness", type=float, default=80,
                        help="blur threshold; lower accepts blurrier photos")
    checks.add_argument("--min-card-px", type=int, default=250,
                        help="smallest allowed card height in pixels")
    checks.add_argument("--max-glare", type=float, default=0.06,
                        help="largest allowed share of white, blown-out pixels")
    checks.add_argument("--check-size", type=int, default=768,
                        help="image size for the quick LLM check (smaller = faster)")
    checks.add_argument("--skip-quick-check", action="store_true",
                        help="skip the quick LLM readability check")
    checks.add_argument("--force", action="store_true",
                        help="read the card even if the quality checks fail")
    parser.add_argument("--max-attempts", type=int, default=3,
                        help="how many times to ask for new photos")
    parser.add_argument("--no-window", action="store_true", help="only save the images")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not args.images and not args.camera:
        parser.error("give one or more photos, or use --camera")
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    try:
        start_server(args)  # stopped automatically when the script ends
    except ServerError as error:
        print(error)
        return 1
    detect = load_detector(args.detector)  # load once, reuse for every new photo

    sources = capture_from_camera(args) if args.camera else args.images
    for attempt in range(1, args.max_attempts + 1):
        if not sources:
            break
        print(f"\nAttempt {attempt}/{args.max_attempts}: {len(sources)} photo(s)")
        pictures = [cv2.imread(source) for source in sources]
        stems = [os.path.join(args.output_dir or os.path.dirname(os.path.abspath(source)),
                              os.path.splitext(os.path.basename(source))[0])
                 for source in sources]
        try:
            summary = read_card(pictures, detect, args)
        except ServerError as error:
            print(error)
            return 1
        saved = save_results(summary, stems)

        if summary["ok"]:
            print(f"\nCard read from {summary['photos_used']} of {len(sources)} photo(s) "
                  f"in {summary['seconds']:.1f}s:")
            for line in summary_lines(summary):
                print("  ", line)
            print("Saved", ", ".join(saved))
            if not args.no_window and summary["best"]["marked"] is not None:
                show("Detected card (press any key to close)", summary["best"]["marked"])
                show("Cut-out card", summary["best"]["card"])
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            return 0

        if attempt == args.max_attempts:
            print_problems(summary["problems"])
            break
        sources = ask_for_new_photos(summary["problems"], args)

    print("\nNo readable photo. Please upload or take new photos of the card and try again.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
