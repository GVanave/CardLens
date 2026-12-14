"""Web front end for the card reader.

Starts llama-server (if it is not running yet), loads the card detector, and opens a page in
your browser. Add one or more photos of the same card (upload them, or take them with the
camera), then press "Read card". The page shows the holder's name, the card number, the expiry
date and whether the card is still valid. With several photos, each detail is the answer most
photos agree on. If no photo is good enough, the page says why and asks for new photos.

Usage:  python app.py
        python app.py --ui-port 7861 --server-args "-ngl 99"
Takes the same options as card_detect_read.py (see python app.py --help).
Needs:  pip install gradio tensorflow opencv-python numpy
"""
import copy
import html
import inspect
import os
import sys
import time

import cv2
import gradio as gr

import scripts.card_detect_read as cdr

# Status box colours: border, then background and text for light mode and for dark mode.
COLORS = {
    "good": ("#2e7d32", "#e8f5e9", "#1b5e20", "#16301a", "#b9f6ca"),
    "warn": ("#f9a825", "#fff8e1", "#5d4100", "#332a0a", "#ffe082"),
    "bad": ("#ef6c00", "#fff3e0", "#7a3500", "#3a2410", "#ffcc80"),
    "error": ("#c62828", "#ffebee", "#8e0000", "#3b1416", "#ffab91"),
    "info": ("#1565c0", "#e3f2fd", "#0d3c75", "#10263f", "#90caf9"),
}
# Gradio's dark theme colours <b> and <li> white, so every element in the box gets the colour
# explicitly (!important), with its own colours in dark mode (Gradio puts .dark on the page).
# One selector per rule: Gradio rewrites .dark rules and mishandles comma-separated selectors.
CSS = ".status-box{border-left:6px solid;padding:12px 16px;border-radius:6px;font-size:15px;" \
      "margin-bottom:6px}.status-box ul{margin:8px 0 0 0;padding-left:20px}" + "".join(
    f".status-{kind}{{border-left-color:{border}!important;background:{light_bg}!important}}"
    f".status-{kind}{{color:{light_text}!important}}"
    f".status-{kind} *{{color:{light_text}!important}}"
    f".dark .status-{kind}{{background:{dark_bg}!important;color:{dark_text}!important}}"
    f".dark .status-{kind} *{{color:{dark_text}!important}}"
    for kind, (border, light_bg, light_text, dark_bg, dark_text) in COLORS.items())
VALIDITY_COLORS = {"valid": "good", "expiring": "warn", "expired": "error", "unknown": "info",
                   "bad_date": "bad"}
START = "Add one or more photos of the card, then press Read card."
TABLE_HEADERS = ["Photo", "Sharpness", "Result", *cdr.FIELDS.values()]


def status_box(kind, title, items=()):
    points = "".join(f"<li>{html.escape(item)}</li>" for item in items)
    return (f'<div class="status-box status-{kind}"><b>{html.escape(title)}</b>'
            f"{f'<ul>{points}</ul>' if points else ''}</div>")


def to_rgb(picture):
    return None if picture is None else cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)


def copy_button():
    """Gradio 6 uses buttons=["copy"]; Gradio 4/5 used show_copy_button=True."""
    if "buttons" in inspect.signature(gr.Textbox.__init__).parameters:
        return {"buttons": ["copy"]}
    return {"show_copy_button": True}


def no_mirror():
    """Gradio mirrors the webcam by default, and the captured photo too, so the text on the
    card comes out reversed. Turn that off (Gradio 6: webcam_options; Gradio 4/5: mirror_webcam)."""
    if "webcam_options" in inspect.signature(gr.Image.__init__).parameters:
        return {"webcam_options": gr.WebcamOptions(mirror=False)}
    return {"mirror_webcam": False}


def photo_table(summary):
    rows = []
    for number, result in enumerate(summary["results"], 1):
        if result["problems"]:
            outcome = "Not used: " + ", ".join(p.replace("_", " ") for p in result["problems"])
        else:
            outcome = "Read"
        rows.append([number, round(result["measured"].get("sharpness", 0)), outcome,
                     *[result["details"][key] for key in cdr.FIELDS]])
    return rows


def build_ui(detect, defaults):
    results_dir = defaults.output_dir

    def gallery_items(photos):
        return [(photo, f"Photo {number}") for number, photo in enumerate(photos, 1)]

    def add_photo(photo, photos):
        photos = list(photos or [])
        if photo is not None:
            photos.append(photo)
        return None, photos, gallery_items(photos), f"**{len(photos)} photo(s) added.**"

    def add_files(files, photos):
        photos = list(photos or [])
        for file in files or []:
            picture = cv2.imread(file if isinstance(file, str) else file.name)
            if picture is not None:
                photos.append(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
        return None, photos, gallery_items(photos), f"**{len(photos)} photo(s) added.**"

    def clear_photos():
        return (None, [], [], "**0 photo(s) added.**", status_box("info", START), "",
                None, None, *[""] * len(cdr.FIELDS), [], "")

    def read(photo, photos, min_sharpness, quick_check, force):
        photos = list(photos or [])
        if photo is not None:  # a photo still in the box counts too
            photos.append(photo)
        blank = (None, None, *[""] * len(cdr.FIELDS), [], "")
        if not photos:
            return status_box("info", START), "", *blank
        args = copy.copy(defaults)
        args.min_sharpness, args.skip_quick_check, args.force = min_sharpness, not quick_check, force
        pictures = [cv2.cvtColor(p, cv2.COLOR_RGB2BGR) for p in photos]
        try:
            summary = cdr.read_card(pictures, detect, args)
        except cdr.ServerError as error:
            return status_box("error", "The LLM server did not answer.", [str(error)]), "", *blank

        if results_dir:
            stamp = time.strftime("card_%Y%m%d_%H%M%S")
            cdr.save_results(summary, [os.path.join(results_dir, f"{stamp}_{n}")
                                       for n in range(1, len(pictures) + 1)])
        best = summary["best"]
        images = (to_rgb(best["marked"]), to_rgb(best["card"]))
        table = photo_table(summary)
        timing = f"{len(pictures)} photo(s) · {summary['seconds']:.1f}s"

        if not summary["ok"]:
            advice = [cdr.ADVICE.get(p, cdr.ADVICE["other"]) for p in summary["problems"]]
            box = status_box("bad", "No photo could be read. Please upload new photos or "
                                    "take them again:", advice)
            return box, "", *images, *[""] * len(cdr.FIELDS), table, timing

        notes = [f"{label}: {cdr.agreement_note(summary, key)}" for key, label in cdr.FIELDS.items()
                 if cdr.agreement_note(summary, key)]
        missing = [label for key, label in cdr.FIELDS.items() if not summary["details"][key]]
        if missing:
            notes.append("Not found on the card: " + ", ".join(missing) + ".")
        read_box = status_box("good", f"Card read from {summary['photos_used']} of "
                                      f"{len(pictures)} photo(s).", notes)
        validity = summary["validity"]
        validity_box = status_box(VALIDITY_COLORS[validity["status"]], validity["message"])
        return (read_box, validity_box, *images,
                *[summary["details"][key] for key in cdr.FIELDS], table, timing)

    # Gradio 6 takes css in launch(), Gradio 4/5 in Blocks().
    css_in_blocks = "css" in inspect.signature(gr.Blocks.__init__).parameters
    with gr.Blocks(title="Card reader", **({"css": CSS} if css_in_blocks else {})) as demo:
        gr.Markdown("# Card reader\nAdd one or more photos of the **same card**: upload them, "
                    "or take them with the camera and press **Add photo** after each one. "
                    "Several photos give a more reliable result. Then press **Read card**.")
        photos = gr.State([])
        with gr.Row():
            with gr.Column():
                photo = gr.Image(label="Take or upload a photo", sources=["webcam", "upload"],
                                 type="numpy", height=320, **no_mirror())
                with gr.Row():
                    add = gr.Button("Add photo")
                    files = gr.UploadButton("Upload several photos", file_count="multiple",
                                            file_types=["image"])
                count = gr.Markdown("**0 photo(s) added.**")
                gallery = gr.Gallery(label="Photos to read", columns=4, height=150, object_fit="contain",
                                     interactive=False)
                with gr.Row():
                    read_button = gr.Button("Read card", variant="primary")
                    clear = gr.Button("New card")
                with gr.Accordion("Settings", open=False):
                    min_sharpness = gr.Slider(10, 300, value=defaults.min_sharpness, step=5,
                                              label="Minimum sharpness "
                                                    "(lower accepts blurrier photos)")
                    quick_check = gr.Checkbox(value=not defaults.skip_quick_check,
                                              label="Quick LLM readability check before reading")
                    force = gr.Checkbox(value=defaults.force,
                                        label="Read the card even if the photos look bad")
            with gr.Column():
                status = gr.HTML(status_box("info", START))
                validity = gr.HTML()
                fields = [gr.Textbox(label=label, interactive=False, **copy_button())
                          for label in cdr.FIELDS.values()]
                timing = gr.Markdown()
        with gr.Row():
            detected = gr.Image(label="Best photo", interactive=False, height=260)
            cutout = gr.Image(label="Cut-out card", interactive=False, height=260)
        table = gr.Dataframe(headers=TABLE_HEADERS, label="Each photo", interactive=False,
                             wrap=True)

        add.click(add_photo, [photo, photos], [photo, photos, gallery, count])
        files.upload(add_files, [files, photos], [files, photos, gallery, count])
        outputs = [status, validity, detected, cutout, *fields, table, timing]
        read_button.click(read, [photo, photos, min_sharpness, quick_check, force], outputs)
        clear.click(clear_photos, None, [photo, photos, gallery, count] + outputs)
    demo.card_reader_css = None if css_in_blocks else CSS
    return demo


def main():
    parser = cdr.build_parser()
    parser.description = "Web front end for the card reader."
    parser.add_argument("--ui-port", type=int, default=7860, help="port for the web page")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    try:
        cdr.start_server(args)  # stopped automatically when the app ends
    except cdr.ServerError as error:
        sys.exit(str(error))
    print("Loading the card detector...")
    detect = cdr.load_detector(args.detector)

    demo = build_ui(detect, args)
    # One request at a time: the detector and the LLM each handle one image at a time.
    css = {"css": demo.card_reader_css} if demo.card_reader_css else {}
    demo.queue(default_concurrency_limit=1).launch(**css,
        server_name="127.0.0.1", server_port=args.ui_port, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
