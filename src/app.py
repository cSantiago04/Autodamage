"""
app.py
Local demo page for the Autodamage pipeline: upload a photo of a damaged car (optionally
add the VIN) and get the damage outlined on the photo, the repair cost estimate, and a
plain-English report, plus nearby body shops.

Run (from repo root):
    python -m src.app
Then open http://127.0.0.1:7860. It only runs on this machine.
"""

import argparse
import os

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()  # lets PIL open iPhone HEIC/HEIF photos

from src import pipeline
from src.gemma.report import write_report
from src.shops.finder import find_shops, shops_markdown

MAX_SIDE = 1600        # phone photos are ~4000 px; downscale for speed and memory
DAMAGE_CUTOFF = 0.80   # one confidence cutoff for every damage type
DAMAGE_COLOR = (255, 77, 61)
PHOTO_TYPES = ["image", ".heic", ".heif"]  # browsers often don't label HEIC as an image type

# Light: white / gray / light blue. Dark: black / dark gray / dark blue.
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.sky,
    neutral_hue=gr.themes.colors.gray,
    font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "Arial", "sans-serif"],
).set(
    body_background_fill="#ffffff",
    body_background_fill_dark="#08090b",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#111318",
    background_fill_secondary="#f2f4f7",
    background_fill_secondary_dark="#1b1e24",
    block_background_fill="#f2f4f7",
    block_background_fill_dark="#1b1e24",
    block_border_color="#dde3ea",
    block_border_color_dark="#2a2e36",
    border_color_primary="#dde3ea",
    border_color_primary_dark="#2a2e36",
    input_background_fill="#ffffff",
    input_background_fill_dark="#111318",
    button_primary_background_fill="#8cc8f2",
    button_primary_background_fill_dark="#1e3a8a",
    button_primary_background_fill_hover="#6fb6ea",
    button_primary_background_fill_hover_dark="#2547a3",
    button_primary_text_color="#0b2540",
    button_primary_text_color_dark="#e6edff",
)

CSS = """
#title { text-align: center; margin: 8px 0 4px; }
#title h1 { font-size: 2.6rem; font-weight: 800; letter-spacing: 0.5px; margin: 0; }
#theme-toggle { position: absolute; top: 14px; right: 22px; z-index: 1000; width: auto !important;
                background: transparent !important; border: none !important; }
#theme-toggle label { gap: 8px; }
#theme-toggle input[type="checkbox"] {
  appearance: none; -webkit-appearance: none; width: 42px; height: 22px; border-radius: 11px;
  background: #cfd6df !important; background-image: none !important; border: none;
  position: relative; cursor: pointer; transition: background 0.2s;
}
#theme-toggle input[type="checkbox"]::before {
  content: ""; position: absolute; top: 3px; left: 3px; width: 16px; height: 16px;
  border-radius: 50%; background: #ffffff; transition: transform 0.2s;
}
#theme-toggle input[type="checkbox"]:checked { background: #3b63c4 !important; }
#theme-toggle input[type="checkbox"]:checked::before { transform: translateX(20px); }
#photo { position: relative; }
body.dragging #photo { outline: 3px dashed #5aa9e6; outline-offset: 4px; }
body.dragging #photo::after { content: "Drop photo to analyze"; position: absolute; inset: 0; display: flex;
  align-items: center; justify-content: center; font-size: 1.4rem; font-weight: 700;
  background: rgba(90, 169, 230, 0.18); pointer-events: none; z-index: 10; }
#filename { opacity: 0.75; font-size: 0.9rem; min-height: 1.4em; }
#cost-card { padding: 18px 20px; border-radius: 12px; background: var(--block-background-fill);
             border: 1px solid var(--block-border-color); }
#cost-card .amount { font-size: 2.2rem; font-weight: 800; color: #2b7bc4; }
.dark #cost-card .amount { color: #7aa2ff; }
#cost-card .label { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; opacity: 0.7; }
#cost-card .vehicle { font-size: 1.1rem; font-weight: 600; margin-top: 6px; }
#cost-card .fine { font-size: 0.8rem; opacity: 0.65; margin-top: 8px; }
"""

# Applies the saved theme on page load and reports it to the switch
LOAD_THEME_JS = """() => {
  const saved = localStorage.getItem('autodamage-theme');
  if (saved) document.body.classList.toggle('dark', saved === 'dark');
  return document.body.classList.contains('dark');
}"""
TOGGLE_THEME_JS = """(dark) => {
  document.body.classList.toggle('dark', dark);
  localStorage.setItem('autodamage-theme', dark ? 'dark' : 'light');
}"""

# Ctrl+V or drag-and-drop anywhere on the page: the image is fed to the upload button's file
# input, so it goes through the same upload -> analyze path. Text pastes (e.g. a VIN) are untouched.
UPLOAD_JS = """() => {
  const send = (file) => {
    const input = document.querySelector('input[data-testid="Upload photo-upload-button"]');
    if (!file || !input) return;
    const dt = new DataTransfer();
    dt.items.add(file);
    input.files = dt.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  };
  document.addEventListener('paste', (e) => {
    const items = e.clipboardData ? Array.from(e.clipboardData.items) : [];
    const item = items.find(i => i.kind === 'file' && i.type.startsWith('image/'));
    const blob = item && item.getAsFile();
    if (!blob) return;
    e.preventDefault();
    const ext = (blob.type.split('/')[1] || 'png').replace('jpeg', 'jpg');
    send(new File([blob], 'pasted-image.' + ext, { type: blob.type }));
  });
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files');
  let depth = 0;
  document.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    depth++; document.body.classList.add('dragging');
  });
  document.addEventListener('dragleave', (e) => {
    if (!hasFiles(e)) return;
    if (--depth <= 0) { depth = 0; document.body.classList.remove('dragging'); }
  });
  document.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
  document.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0; document.body.classList.remove('dragging');
    send(e.dataTransfer.files[0]);
  });
}"""
PASTE_HINT = "_or drag a photo onto the page, or paste one with Ctrl+V_"

EMPTY_CARD = ('<div id="cost-card"><div class="label">Estimated repair cost</div>'
              '<div class="amount">&mdash;</div><div class="fine">Upload a photo to get an estimate.</div></div>')


def _font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _outline(mask):
    """Boolean edge pixels of a mask, thickened for visibility."""
    m = mask.astype(bool)
    inner = m.copy()
    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    edge = m & ~inner
    thick = edge.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
        thick |= np.roll(np.roll(edge, dy, 0), dx, 1)
    return thick


def draw_damage(image, damage, masks):
    """Shades and outlines each damage and labels it '#n type'."""
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    c = np.array(DAMAGE_COLOR, dtype=np.float32)
    for m in masks:
        arr[m] = 0.6 * arr[m] + 0.4 * c
        arr[_outline(m)] = c
    out = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    font = _font(max(14, out.width // 55))
    for i, d in enumerate(damage, start=1):
        b = d["bbox"]
        draw.text((b["x1"] + 4, max(0, b["y1"] - 4)), f"#{i} {d['damage_type']}", fill=(255, 255, 255),
                  font=font, anchor="lb", stroke_width=3, stroke_fill=(0, 0, 0))
    return out


def _vehicle_name(v):
    if not v:
        return None
    name = " ".join(str(x) for x in (v.get("year"), v.get("make"), v.get("model"), v.get("trim")) if x)
    return name or None


def cost_card(result, vehicle_note=None):
    est = result["estimate"]
    vehicle = _vehicle_name(result["vehicle"]) or vehicle_note or "Vehicle: add the VIN for exact pricing"
    if est["line_items"]:
        lo, hi = est["total"]
        amount = f"${lo:,} &ndash; ${hi:,}"
        rate = est["assumptions"]["labor_rate_per_hour"]
        fine = (f"{est['vehicle_class'].capitalize()} vehicle, labor ${rate[0]}-${rate[1]}/hr. "
                f"{est['disclaimer']}")
    else:
        amount = "$0"
        fine = "No priced damage found in this photo."
    return (f'<div id="cost-card"><div class="label">Estimated repair cost</div>'
            f'<div class="amount">{amount}</div><div class="vehicle">{vehicle}</div>'
            f'<div class="fine">{fine}</div></div>')


def damage_rows(result):
    """One row per repaired part (what gets priced), plus damage that couldn't be priced."""
    dmg = result["damage"]
    rows = []
    for li in result["estimate"]["line_items"]:
        found = ", ".join(f"#{i} {dmg[i - 1]['damage_type']}" for i in li["damage_ids"])
        part = " ".join(li["location"] + [li["part"].replace("_", " ")])
        rows.append([found, part, li["action"], f"${li['total'][0]:,} - ${li['total'][1]:,}"])
    for i in result["estimate"].get("unpriced", []):
        rows.append([f"#{i} {dmg[i - 1]['damage_type']}", "not matched to a part", dmg[i - 1]["repair_action"], "-"])
    return rows


def analyze(path, vin):
    """Returns (filename, damage image, cost card, rows, notes, result, report placeholder)."""
    if not path:
        return PASTE_HINT, None, EMPTY_CARD, [], "", None, ""
    try:
        image = Image.open(path)
        image = ImageOps.exif_transpose(image).convert("RGB")  # phone photos store rotation in EXIF
    except Exception:
        return (f"**{os.path.basename(path)}**", None, EMPTY_CARD, [],
                "_Couldn't read that file as a photo. Try a JPG, PNG or HEIC image._", None, "")
    image.thumbnail((MAX_SIDE, MAX_SIDE))

    notes, vehicle_note = [], None
    vin = (vin or "").strip()
    try:
        r = pipeline.analyze_image(image, vin=vin or None, damage_threshold=DAMAGE_CUTOFF, include_masks=True)
    except ValueError as e:  # invalid VIN (fails before the models run): analyze the photo without it
        vehicle_note = f"VIN problem: {e}"
        r = pipeline.analyze_image(image, vin=None, damage_threshold=DAMAGE_CUTOFF, include_masks=True)
    except Exception as e:  # NHTSA unreachable
        vehicle_note = f"Couldn't decode the VIN ({type(e).__name__})"
        r = pipeline.analyze_image(image, vin=None, damage_threshold=DAMAGE_CUTOFF, include_masks=True)

    if not r["vehicle_found"]:
        notes.append("No vehicle detected in the photo.")
    if not r["damage"]:
        notes.append("No damage detected. Try a closer, well-lit photo of the damaged area.")
    # unpriced damage is in the table and the missing-VIN hint is on the cost card
    notes += [w for w in r["estimate"]["warnings"] if not w.startswith(("Not priced", "No vehicle make"))]

    filename = f"**{os.path.basename(path)}**"
    report_placeholder = "_Writing report..._" if r["damage"] else ""
    return (filename, draw_damage(image, r["damage"], r["damage_masks"]), cost_card(r, vehicle_note),
            damage_rows(r), "\n\n".join(f"_{n}_" for n in notes), r, report_placeholder)


def report_ui(result):
    if not result or not result["damage"]:
        return ""
    text, source = write_report(result)
    tag = ("_Written by Gemma from the estimate; every dollar amount was checked against it._"
           if source == "gemma" else "_Template report (Gemma isn't running)._")
    return f"{text}\n\n{tag}"


def find_shops_ui(location, radius_miles):
    location = (location or "").strip()
    if not location:
        return "Enter a ZIP code or 'City, State'."
    try:
        return shops_markdown(find_shops(location, radius_miles=radius_miles), radius_miles)
    except ValueError as e:
        return str(e)
    except Exception as e:  # network / service errors
        return f"Couldn't reach OpenStreetMap right now ({type(e).__name__}). Try again in a minute."


def build_ui():
    with gr.Blocks(title="AutoDamage") as demo:
        dark = gr.Checkbox(label="Dark mode", value=False, elem_id="theme-toggle", container=False)
        gr.HTML('<div id="title"><h1>AutoDamage</h1></div>')

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                photo = gr.Image(label="Photo", interactive=False, height=520, elem_id="photo")
                upload = gr.UploadButton("Upload photo", file_types=PHOTO_TYPES, type="filepath", variant="primary")
                filename = gr.Markdown(PASTE_HINT, elem_id="filename")
                vin = gr.Textbox(label="VIN (optional)", placeholder="17 characters, e.g. 1HGCM82633A004352",
                                 info="Press Enter to update the estimate with the exact vehicle")
            with gr.Column(scale=4):
                card = gr.HTML(EMPTY_CARD)
                table = gr.Dataframe(headers=["Damage", "Part", "Repair", "Estimate"], label="Damages",
                                     interactive=False, wrap=True)
                notes = gr.Markdown()
                gr.Markdown("### Report")
                report = gr.Markdown()
                with gr.Accordion("Find a body shop nearby", open=False):
                    with gr.Row():
                        shop_loc = gr.Textbox(label="ZIP code or City, State", placeholder="e.g. 80202 or Denver, CO",
                                              scale=3)
                        shop_radius = gr.Slider(2, 25, value=10, step=1, label="Radius (miles)", scale=2)
                    shop_btn = gr.Button("Find shops")
                    shops = gr.Markdown()

        path = gr.State(None)
        result = gr.State(None)
        outputs = [filename, photo, card, table, notes, result, report]

        upload.upload(lambda p: p, inputs=upload, outputs=path).then(
            analyze, inputs=[path, vin], outputs=outputs).then(report_ui, inputs=result, outputs=report)
        vin.submit(analyze, inputs=[path, vin], outputs=outputs).then(report_ui, inputs=result, outputs=report)
        shop_btn.click(find_shops_ui, inputs=[shop_loc, shop_radius], outputs=shops)

        demo.load(None, outputs=dark, js=LOAD_THEME_JS)
        dark.input(None, inputs=dark, js=TOGGLE_THEME_JS)
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    print("Loading models...")
    pipeline.load_models()
    build_ui().launch(server_name="127.0.0.1", server_port=args.port, theme=THEME, css=CSS, js=UPLOAD_JS)


if __name__ == "__main__":
    main()
