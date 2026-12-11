"""
model_store.py
Downloads the app's trained checkpoints from the Hugging Face Hub when they're missing,
so the demo runs right after cloning the repo (checkpoints are too large for git).

The vehicle detector isn't stored here: torchvision downloads its COCO weights itself.

Usage (from repo root):
    python -m src.model_store download      # fetch any missing checkpoints into models/
    python -m src.model_store upload        # one time, maintainer only: push local checkpoints
                                            # (needs `hf auth login` with a write token)

The Hub repo can be overridden with the AUTODAMAGE_MODEL_REPO environment variable.
"""

import argparse
import os

MODEL_REPO = os.environ.get("AUTODAMAGE_MODEL_REPO", "")  # set to "<hf-username>/autodamage-models"
MODELS_DIR = "models"

# Paths relative to models/; the same layout is used in the Hub repo
FILES = [
    "damage_detector/maskrcnn_unified_v3_best.pth",
    "damage_detector/maskrcnn_unified_v3_best.classes.json",
    "damage_detector/maskrcnn_unified_v3_best.thresholds.json",
    "part_detector/maskrcnn_hitl_finetuned_best.pth",
    "part_detector/maskrcnn_hitl_finetuned_best.classes.json",
]

MODEL_CARD = """---
license: other
license_name: research-only
tags:
- object-detection
- instance-segmentation
- mask-rcnn
- car-damage
---

# Autodamage models

Checkpoints for the Autodamage demo: photo of car damage -> damaged part -> repair action ->
cost estimate. Code and full results: see the project's GitHub README.

| File | Model | Trained on |
|---|---|---|
| `damage_detector/maskrcnn_unified_v3_best.pth` | Mask R-CNN (ResNet-50 FPN, torchvision), 7 damage classes | CarDD + Humans in the Loop car damages + undamaged Carparts-seg photos as negatives |
| `part_detector/maskrcnn_hitl_finetuned_best.pth` | Mask R-CNN (ResNet-50 FPN, torchvision), 18 part classes | Carparts-seg, fine-tuned on Humans in the Loop car parts |

Each `.classes.json` lists the class names in label order (label 0 is background);
`.thresholds.json` holds the per-damage-type confidence cutoffs tuned on validation data.

These are `state_dict`s for `torchvision.models.detection.maskrcnn_resnet50_fpn` with the box and
mask heads resized to the number of classes.

## License and intended use
For research and demonstration only. The damage model is trained partly on CarDD, which is
released for non-commercial research use; respect the licenses of the source datasets.
Estimates from this project are rough and are not a substitute for a professional appraisal.
"""


def _repo(repo_id=None):
    repo_id = repo_id or MODEL_REPO
    if not repo_id:
        raise FileNotFoundError(
            "Model checkpoints are missing and no download location is set.\n"
            f"Missing in {MODELS_DIR}/: {', '.join(missing_files())}\n"
            "Either copy the checkpoints into models/ (see README > Quick start), train them with the "
            "commands in the README, or set AUTODAMAGE_MODEL_REPO=<hf-username>/autodamage-models "
            "to download them from the Hugging Face Hub.")
    return repo_id


def missing_files():
    return [f for f in FILES if not os.path.exists(os.path.join(MODELS_DIR, f))]


def ensure_models(repo_id=None):
    """Downloads any missing checkpoint files. No network access if everything is present."""
    missing = missing_files()
    if not missing:
        return
    from huggingface_hub import hf_hub_download

    repo_id = _repo(repo_id)
    for f in missing:
        print(f"Downloading {f} from {repo_id} ...")
        hf_hub_download(repo_id=repo_id, filename=f, local_dir=MODELS_DIR)


def upload_models(repo_id=None, private=False):
    """One-time upload of the local checkpoints and a model card to the Hub."""
    from huggingface_hub import HfApi

    repo_id = _repo(repo_id)
    missing = missing_files()
    if missing:
        raise FileNotFoundError(f"Missing locally, can't upload: {missing}")
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_file(path_or_fileobj=MODEL_CARD.encode("utf-8"), path_in_repo="README.md",
                    repo_id=repo_id, commit_message="Add model card")
    api.upload_folder(folder_path=MODELS_DIR, repo_id=repo_id, allow_patterns=FILES,
                      commit_message="Upload Autodamage checkpoints")
    print(f"Uploaded to https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["download", "upload"])
    parser.add_argument("--repo", default=None, help="Hub repo id, e.g. username/autodamage-models")
    parser.add_argument("--private", action="store_true", help="upload: create the repo as private")
    args = parser.parse_args()
    if args.action == "download":
        ensure_models(args.repo)
        print("All checkpoints present." if not missing_files() else "Some files are still missing.")
    else:
        upload_models(args.repo, private=args.private)


if __name__ == "__main__":
    main()
