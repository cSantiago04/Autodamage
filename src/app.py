"""
app.py
Local demo page for the Autodamage pipeline: upload a photo of a damaged car
(optionally a VIN) and see the detected damage, the parts it's on, and the likely
repair for each, drawn on the photo.

Run (from repo root):
    python -m src.app
    python -m src.app --part-checkpoint models/part_detector/maskrcnn_hitl_finetuned_best.pth
Then open the printed local URL (http://127.0.0.1:7860). It only runs on this machine.
"""

import argparse
import colorsys
import os

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src import pipeline
from src.gemma.report import write_report
from src.shops.finder import find_shops, shops_markdown

MAX_SIDE = 1600  # phone photos are ~4000 px; downscale for speed and GPU memory
EXAMPLES_DIR = "data/Test Images"

ACTION_COLORS = {  # damage outline color by repair action
    "refinish only": (46, 204, 113), "paintless dent repair": (46, 204, 113),
    "repair": (241, 196, 15), "repair and refinish": (243, 156, 18), "replace": (231, 76, 60),
}


def _part_color(name):
    """Stable, distinct-ish color per part name."""
    h = (sum(ord(c) * (i + 1) for i, c in enumerate(name)) % 360) / 360
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


def _font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _outline(mask):
    """Boolean edge pixels of a mask."""
    m = mask.astype(bool)
    inner = m.copy()
    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    edge = m & ~inner
    # thicken for visibility
    thick = edge.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
        thick |= np.roll(np.roll(edge, dy, 0), dx, 1)
    return thick


def draw_parts(image, parts):
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    labels = []
    for p in parts:
        c = np.array(_part_color(p["part"]), dtype=np.float32)
        m = p["mask"]
        arr[m] = 0.6 * arr[m] + 0.4 * c
        arr[_outline(m)] = c
        ys, xs = np.nonzero(m)
        if len(xs):
            labels.append((int(xs.mean()), int(ys.mean()), p["part"].replace("_", " "), tuple(int(v) for v in c)))
    out = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    font = _font(max(14, out.width // 60))
    for x, y, text, c in labels:
        d.text((x, y), text, fill=(255, 255, 255), font=font, anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0))
    return out


def draw_damage(image, damage, masks):
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    tags = []
    for i, (d, m) in enumerate(zip(damage, masks), start=1):
        c = np.array(ACTION_COLORS.get(d["repair_action"], (255, 255, 255)), dtype=np.float32)
        arr[m] = 0.55 * arr[m] + 0.45 * c
        arr[_outline(m)] = c
        b = d["bbox"]
        tags.append((b["x1"], b["y1"], f"#{i} {d['damage_type']}", tuple(int(v) for v in c)))
    out = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(out)
    font = _font(max(14, out.width // 55))
    for x, y, text, c in tags:
        dr.text((x + 4, max(0, y - 4)), text, fill=c, font=font, anchor="lb", stroke_width=3, stroke_fill=(0, 0, 0))
    return out


def analyze(image, vin, threshold, use_tuned=True):
    """Damage image, parts image, damage rows, cost rows, notes markdown."""
    return _run(image, vin, threshold, use_tuned)[:5]


def write_report_ui(result):
    if not result:
        return "Analyze a photo first."
    text, source = write_report(result)
    tag = ("_Written by Gemma from the estimate above; every dollar amount was checked against it._"
           if source == "gemma" else
           "_Template report (Gemma unavailable, or its text didn't match the estimate)._")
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


def _run(image, vin, threshold, use_tuned=True):
    """analyze() outputs plus the raw pipeline result (kept for the report)."""
    if image is None:
        return None, None, [], [], "Upload a photo first.", None
    image = image.convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    threshold = None if use_tuned else threshold  # None = tuned per-damage-type cutoffs

    notes = []
    vin = (vin or "").strip()
    try:
        r = pipeline.analyze_image(image, vin=vin or None, damage_threshold=threshold, include_masks=True)
    except ValueError as e:  # invalid VIN: still analyze the photo
        notes.append(f"**VIN problem:** {e}")
        r = pipeline.analyze_image(image, vin=None, damage_threshold=threshold, include_masks=True)
    except Exception as e:  # e.g. NHTSA unreachable
        notes.append(f"**Couldn't decode VIN:** {e}")
        r = pipeline.analyze_image(image, vin=None, damage_threshold=threshold, include_masks=True)

    rows = [[i, d["damage_type"], f"{d['confidence']:.2f}",
             (d["part"] or "-").replace("_", " ") + (f" (+{', '.join(d['also_on'])})" if d["also_on"] else ""),
             f"{d['extent']:.0%} of part" if d["extent"] is not None else f"{d['image_fraction']:.1%} of photo",
             d["repair_action"], d["action_basis"]]
            for i, d in enumerate(r["damage"], start=1)]

    v = r["vehicle"]
    if v:
        notes.insert(0, f"**Vehicle (VIN):** {v['year']} {v['make']} {v['model']}"
                        + (f" {v['trim']}" if v["trim"] else "") + (f" · {v['body_style']}" if v["body_style"] else "")
                        + (f"  \n_NHTSA note: {v['warnings']}_" if v["warnings"] else ""))
    if not r["vehicle_found"]:
        notes.append("No vehicle detected in the photo.")
    if not rows:
        notes.append("No damage detected above the confidence threshold.")
    if any("collision" in d["action_basis"] for d in r["damage"]):
        notes.append("Repairs were escalated one level: the photo shows signs of a real collision "
                     "(broken lamp / shattered glass, or 4+ separate damages).")
    notes.append(f"**Parts detected:** {', '.join(p.replace('_', ' ') for p in r['parts_detected']) or 'none'}")

    est = r["estimate"]
    cost_rows = [[", ".join(f"#{i}" for i in li["damage_ids"]),
                  " ".join(li["location"] + [li["part"].replace("_", " ")]),
                  li["action"], f"${li['total'][0]:,} - ${li['total'][1]:,}"]
                 for li in est["line_items"]]
    if est["line_items"]:
        lo, hi = est["total"]
        rate = est["assumptions"]["labor_rate_per_hour"]
        notes.insert(0, f"## Estimated repair cost: ${lo:,} - ${hi:,}\n"
                        f"_{est['vehicle_class']} vehicle, labor ${rate[0]}-${rate[1]}/hr. {est['disclaimer']}_")
    for w in est["warnings"]:
        notes.append(f"_Estimate note: {w}_")

    return (draw_damage(image, r["damage"], r["damage_masks"]), draw_parts(image, r["parts"]),
            rows, cost_rows, "\n\n".join(notes), r)


def build_ui():
    with gr.Blocks(title="Autodamage") as demo:
        gr.Markdown("# Autodamage\nUpload a photo of a damaged car. Optionally add the VIN to identify the exact vehicle.")
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="pil", label="Photo")
                vin = gr.Textbox(label="VIN (optional)", placeholder="17 characters, e.g. 1HGCM82633A004352")
                tuned = gr.Checkbox(value=True, label="Use tuned confidence cutoffs per damage type",
                                    info="Tuned on validation data to favor fewer false alarms")
                thr = gr.Slider(0.3, 0.95, value=0.5, step=0.05, label="Single confidence cutoff (when unchecked)",
                                info="Higher = fewer false alarms, more missed damage")
                btn = gr.Button("Analyze", variant="primary")
                if os.path.isdir(EXAMPLES_DIR):
                    ex = [[os.path.join(EXAMPLES_DIR, f)] for f in sorted(os.listdir(EXAMPLES_DIR))
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))]
                    if ex:
                        gr.Examples(ex, inputs=[img], label="Test photos")
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("Damage + repair"):
                        out_dmg = gr.Image(label="Green = cosmetic, orange = repair, red = replace")
                    with gr.Tab("Parts"):
                        out_parts = gr.Image(label="Detected parts")
                notes = gr.Markdown()
                cost_table = gr.Dataframe(headers=["damage", "part", "repair", "estimate"],
                                          label="Cost estimate (one line per repaired part)", wrap=True)
                with gr.Accordion("Plain-English report", open=True):
                    report_btn = gr.Button("Write report (Gemma, ~5-60 s)")
                    report_md = gr.Markdown()
                with gr.Accordion("Find a body shop nearby", open=False):
                    with gr.Row():
                        shop_loc = gr.Textbox(label="ZIP code or City, State", placeholder="e.g. 80202 or Denver, CO",
                                              scale=3)
                        shop_radius = gr.Slider(2, 25, value=10, step=1, label="Radius (miles)", scale=2)
                    shop_btn = gr.Button("Find shops (OpenStreetMap, ~10-30 s)")
                    shop_md = gr.Markdown()
                table = gr.Dataframe(headers=["#", "damage", "conf", "part", "extent", "repair", "why"],
                                     label="Damage list", wrap=True)
        last_result = gr.State(None)
        btn.click(_run, inputs=[img, vin, thr, tuned],
                  outputs=[out_dmg, out_parts, table, cost_table, notes, last_result]).then(
            lambda: "", outputs=report_md)
        report_btn.click(write_report_ui, inputs=last_result, outputs=report_md)
        shop_btn.click(find_shops_ui, inputs=[shop_loc, shop_radius], outputs=shop_md)
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-checkpoint", default=None, help="part model (defaults to the pipeline's)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    print("Loading models...")
    pipeline.load_models(part_checkpoint=args.part_checkpoint)
    build_ui().launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
