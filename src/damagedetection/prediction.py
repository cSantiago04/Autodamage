"""
prediction.py
Prediction for a single image - damage detection
Call load_model() once at startup, then predict_damage() per request.
"""

import json
import os

import torch
from PIL import Image
import torchvision.transforms.functional as F

from src.damagedetection.train import build_model


_model = None
_category_names = None
_device = None
_thresholds = {}  # per-damage-type confidence cutoffs from <checkpoint>.thresholds.json
_default_threshold = 0.5


# Original CarDD checkpoint predates <checkpoint>.classes.json
CARDD_CLASSES = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
DEFAULT_CHECKPOINT = "models/damage_detector/maskrcnn_unified_v3_best.pth"


def class_names_for(checkpoint_path):
    path = os.path.splitext(checkpoint_path)[0] + ".classes.json"
    return json.load(open(path)) if os.path.exists(path) else CARDD_CLASSES


def load_model(checkpoint_path=DEFAULT_CHECKPOINT, nms_thresh=0.3):
    """Also loads per-damage-type cutoffs from <checkpoint>.thresholds.json if present
    (made by tune_thresholds.py)."""
    global _model, _category_names, _device, _thresholds, _default_threshold

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = class_names_for(checkpoint_path)
    _category_names = {i + 1: n for i, n in enumerate(classes)}

    thr_path = os.path.splitext(checkpoint_path)[0] + ".thresholds.json"
    if os.path.exists(thr_path):
        cfg = json.load(open(thr_path))
        _thresholds, _default_threshold = cfg.get("per_class", {}), cfg.get("default", 0.5)
    else:
        _thresholds, _default_threshold = {}, 0.5

    _model = build_model(len(classes) + 1, pretrained=False)
    _model.load_state_dict(torch.load(checkpoint_path, map_location=_device))
    _model = _model.to(_device)
    _model.roi_heads.nms_thresh = nms_thresh
    _model.eval()

    return _model


def cutoff_for(damage_type, confidence_threshold=None):
    """The confidence a detection of this type needs: one number if given, else the tuned
    per-type cutoff (falling back to the default)."""
    if confidence_threshold is not None:
        return confidence_threshold
    return _thresholds.get(damage_type, _default_threshold)


def predict_damage(image: Image.Image, confidence_threshold=None, return_masks=False):
    """
    Given a PIL Image, returns detected damage instances above the confidence cutoff.
    confidence_threshold=None uses the tuned per-damage-type cutoffs (if the checkpoint has
    them, else 0.5); a number applies that one cutoff to every type.
    With return_masks=True each result also has "mask": a boolean numpy array (H, W),
    needed to work out which car part the damage is on.
    """
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    img_tensor = F.to_tensor(image.convert("RGB")).to(_device)

    with torch.no_grad():
        prediction = _model([img_tensor])[0]

    scores = prediction['scores']
    keep = torch.tensor([s.item() > cutoff_for(_category_names[l.item()], confidence_threshold)
                         for s, l in zip(scores, prediction['labels'])],
                        dtype=torch.bool, device=scores.device)
    # With tuned (stricter) cutoffs, never return nothing when the model did see something
    # above the default cutoff: keep the single most confident detection. On the test sets
    # this keeps empty results on damaged-car photos at the old level while still cutting
    # false alarms ~40-60%.
    if confidence_threshold is None and not keep.any() and len(scores) and scores.max() > _default_threshold:
        keep[int(scores.argmax())] = True
    masks = (prediction['masks'][keep][:, 0] > 0.5).cpu().numpy() if return_masks else None

    results = []
    for i, (box, label, score) in enumerate(zip(prediction['boxes'][keep], prediction['labels'][keep],
                                                prediction['scores'][keep])):
        x1, y1, x2, y2 = box.tolist()
        r = {
            "damage_type": _category_names[label.item()],
            "confidence": round(score.item(), 4),
            "bbox": {"x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)}
        }
        if return_masks:
            r["mask"] = masks[i]
        results.append(r)

    return results