# Autodamage
### Classification of cars and car damage to estimate costs of repairs
### By Christian Meraz-Santiago

##### NOTES: I do not include data folders in the repo. Model checkpoints are not included. 

The end goal of this project is to have a deployable where a user can provide an image of damage on a vehicle and get a prediction of the cost of repairs and be provided with general information about what is damaged. Many mechanics/body-shops are infamously known to upcharge unknowing customers, so being able to easily get an estimate of what the repairs should cost along with helpful information should give the user a good idea of what they are in for.


## Demo
Upload, paste, or drag a photo of the damaged vehicles (optionally provide the VIN for more detailed insights). The page outlines damage, prices each repair, and provides information about the image.

![AutoDamage estimate: damage outlined on the photo, the cost range, the decoded vehicle, and one line per repaired part](docs/images/demo_estimate.png)

![AutoDamage report: the plain-English report written from the estimate, with questions to ask the body shop](docs/images/demo_report.png)

## How it works

1. **Vehicle:** Decoded from the VIN with NHTSA's free vPIC API to identify exact make and model, if pre-trained model isn't able to.
2. **Damage:** Mask R-CNN segments the damage and its type with a tuned confidence cutoff per type.
3. **Parts:** A second Mask R-CNN segments the car's parts; each damage is matched to the part it overlaps most.
4. **Repairs:** Rules turn damage type and how much of the part is damaged into what the repair action should be (replace, refinish, dent repair, etc.)
5. **Cost:** A rules-based estimator (labor hours x rate + parts + paints material), calibrated against US cost ranges, gives a rage per part and in total.
6. **Report:** Gemma 4 (currently working only locally with Ollama) writes the report.
7. **Shops:** (Work in progress) Shows nearby body/collision shops from OpenStreetMap.

## Local Demo Quick Start
Run the demo page above on local machine.

**1. Install** (Python 3.14)
```
git clone https://github.com/cSantiago04/Autodamage.git && cd Autodamage
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Installs CPU version of PyTorch and other requirements. For training, install the CUDA build from https://pytorch.org/get-started/locally/.

**2. Add the model checkpoints** (not in in github)
```
models/damage_detector/maskrcnn_unified_v3_best.pth
models/damage_detector/maskrcnn_unified_v3_best.classes.json
models/damage_detector/maskrcnn_unified_v3_best.thresholds.json
models/part_detector/maskrcnn_hitl_finetuned_best.pth
models/part_detector/maskrcnn_hitl_finetuned_best.classes.json
```

Can optionally train them. The vehicle detector's weights download automatically on first fun.

**3. Run**
```
python -m src.app            # then open http://127.0.0.1:7860
python -m pytest tests/      # optional: 56 tests, no models or network needed
```

**Optional**
Install Ollama (https://ollama.com/download) and run `ollama pull gemma4:e4b`. Without it, the report is a basic template report built from the same estimate. 

## Repository Structure
```
Autodamage/
├── data/                                  # Datasets (gitignored, not tracked)
│   ├── carclassificationdataset1/         # Stanford Cars
│   ├── CarDD_release/                     # CarDD damage dataset
│   ├── Car parts and car damages dataset/ # Humans in the Loop parts + damage (everyday photos)
│   ├── carpartsseg/                       # Ultralytics Carparts-seg
│   ├── damage_unified/                    # Merged damage dataset (built by build_damage_dataset.py)
│   └── Test Images/                       # A few real damaged-car photos for the demo
├── models/                                # Trained checkpoints (gitignored, not tracked)
│   ├── classifier/                        # ResNet-50 Stanford Cars baseline
│   ├── damage_detector/                   # CarDD-only and unified damage models
│   └── part_detector/                     # Carparts-seg and HITL fine-tuned part models
├── notebooks/                             # Exploration and prototyping
│   ├── carclassification.ipynb
│   └── damagedetection.ipynb
├── src/
│   ├── carclassification/
│   │   ├── data_loader.py                 # Stanford Cars parsing + DataLoaders
│   │   ├── train.py                       # ResNet-50 training loop
│   │   ├── evaluate.py                    # Test set evaluation + confusion matrix
│   │   ├── prediction.py                  # Single-image ResNet prediction
│   │   ├── vin_decoder.py                 # VIN -> year/make/model/trim via NHTSA vPIC
│   │   └── vehicle_detector.py            # COCO-pretrained Faster R-CNN: find + crop the damaged vehicle
│   ├── damagedetection/
│   │   ├── data_loader.py                 # Parses COCO annotations (incl. empty images, oversampling), builds DataLoaders
│   │   ├── train.py                       # Model definition + training loop, saves best checkpoint
│   │   ├── build_damage_dataset.py        # Merges CarDD + HITL damage + negatives into the unified dataset
│   │   ├── convert_hitl.py                # Humans in the Loop (Supervisely) -> COCO
│   │   ├── evaluate_map.py                # COCO mAP (box + mask), per class, precision/recall at a cutoff
│   │   ├── prediction.py                  # Single-image damage prediction (boxes, optional masks)
│   │   ├── convert_carparts.py            # Carparts-seg YOLO polygons -> COCO, 12 merged part classes
│   │   ├── part_prediction.py             # Single-image car-part segmentation
│   │   ├── repair_action.py               # Damage -> part matching (mask overlap) + repair-action rules
│   │   ├── evaluate_part_matching.py      # Is each damage matched to the right part?
│   │   ├── evaluate_repair_action.py      # Rules vs. hand severity labels (+ cutoff grid search)
│   │   └── tune_thresholds.py             # Per-damage-type confidence cutoffs, tuned on validation
│   ├── gemma/
│   │   ├── client.py                      # Ollama client for Gemma 4 (image + JSON-schema output, text)
│   │   ├── report.py                      # Stage 4: plain-English report from the estimate (amounts checked)
│   │   ├── eval_car_classification.py     # Zero-shot Gemma vs. ResNet on the Stanford Cars test split
│   │   └── identify_car.py                # Optional make/model guess from the photo (user confirms)
│   ├── costestimation/
│   │   ├── cost_tables.json               # Editable labor hours, rates, part prices (rough assumptions)
│   │   ├── estimator.py                   # Rules-based damage list -> repair cost range
│   │   └── calibration.py                 # Price table vs. published cost ranges for 17 common jobs
│   ├── shops/
│   │   └── finder.py                      # Stage 5: nearby body shops via OpenStreetMap (no API key)
│   ├── app.py                             # Gradio demo page
│   └── pipeline.py                        # Photo + VIN -> vehicle, damage, parts, repair actions, estimate
├── tests/
│   ├── test_estimator.py                  # pytest tests for the cost estimator
│   ├── test_vin_decoder.py                # pytest tests for VIN validation/decoding
│   ├── test_repair_action.py              # pytest tests for part matching + repair-action rules
│   ├── test_part_prediction.py            # pytest tests for duplicate-part suppression
│   ├── test_report.py                     # pytest tests for the report + dollar-amount check
│   └── test_shops.py                      # pytest tests for the shop finder (network mocked)
├── docs/images/                           # README screenshots
├── labels/
│   └── severity_labels.csv                # Hand severity labels for CarDD test damages
├── .gitignore
├── README.md
└── requirements.txt
```


## Datasets: 
- **CarDD** (damage detection): https://cardd-ustc.github.io/ (download: https://drive.google.com/file/d/1bbyqVCKZX5Ur5Zg-uKj0jD0maWAVeOLx/view). Non-commercial research use. Citation: Wang, Li, Wu, "CarDD: A New Dataset for Vision-Based Car Damage Detection," IEEE Transactions on Intelligent Transportation Systems, 2023. doi:10.1109/TITS.2023.3258480
- **Humans in the Loop, Car Parts and Car Damages** (everyday damage photos + part labels, CC0): https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/
- **Ultralytics Carparts-seg** (part segmentation; undamaged photos also used as negatives): https://docs.ultralytics.com/datasets/segment/carparts-seg
- **Stanford Cars** (ResNet-50 car classification baseline): https://www.kaggle.com/datasets/eduardo4jesus/stanford-cars-dataset
- **COCO Car Damage Detection** (early prototyping only, not used by the final models): https://www.kaggle.com/datasets/lplenka/coco-car-damage-detection-dataset