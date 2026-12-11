# Autodamage
### Classification of cars and car damage to estimate costs of repairs
### By Christian Meraz-Santiago
###### Note: I do not include the data folder in the repo, all data links are provided and can be downloaded from the original source.
###### Model checkpoints (~176 MB each) are not included in the repo; see Quick start.
The end goal of this project is to have a deployable where a user can provide an image of a damage on a vehicle and get a prediction of the cost of repairs and be provided with general information about what is damaged, information about the particular vehicle, and locations to get it fixed nearby. Many mechanics/body-shops are infamously known to upcharge unknowing customers, so being able to easily get an estimate of what the repairs should cost along with helpful information should give the user a good idea of what they are in for.

## Demo
Upload, paste, or drag in a photo of the damage (iPhone HEIC works too) and optionally add the VIN. The page outlines the damage, prices each repair, and writes a plain-English report.

![AutoDamage estimate: damage outlined on the photo, the cost range, the decoded vehicle, and one line per repaired part](docs/images/demo_estimate.png)

![AutoDamage report: the plain-English report written from the estimate, with questions to ask the body shop](docs/images/demo_report.png)

## How it works
Photo of the damage (+ optional VIN) -> what's damaged -> which part -> what repair -> what it should cost -> a plain-English report and nearby body shops.

1. **Vehicle:** decoded from the VIN with NHTSA's free vPIC API (identifying the exact car from a photo wasn't reliable enough; see Stage 1 and the car identification experiments). A COCO-pretrained Faster R-CNN finds the car in the photo.
2. **Damage:** Mask R-CNN segments the damage and its type (scratch, paint damage, dent, crack, broken, missing part, flat tire), with a tuned confidence cutoff per type.
3. **Parts:** a second Mask R-CNN segments the car's parts; each damage is matched to the part it overlaps most.
4. **Repair action:** rules turn damage type + how much of the part is damaged into refinish only / paintless dent repair / repair and refinish / replace.
5. **Cost:** a rules-based estimator (labor hours x rate + parts + paint materials), calibrated against published US cost ranges, gives a low/high range per part and in total.
6. **Report:** Gemma 4 (local, via Ollama) rewrites the estimate in plain English; every dollar amount is checked against the estimate.
7. **Shops:** nearby body / collision shops from OpenStreetMap.

## Quick start (local demo)
Runs the demo page above on your own machine (nothing is uploaded anywhere except the VIN to NHTSA and, if you search for shops, the location to OpenStreetMap).

**1. Install** (tested with Python 3.14 on Windows)
```
git clone https://github.com/cSantiago04/Autodamage.git && cd Autodamage
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
This installs the CPU build of PyTorch, which is all the demo needs (about 4 s per photo on a laptop/desktop CPU, under 1 s on a GPU). For training, install the CUDA build first from https://pytorch.org/get-started/locally/.

**2. Add the model checkpoints** (not in git, ~176 MB each). Put these five files in `models/`:
```
models/damage_detector/maskrcnn_unified_v3_best.pth
models/damage_detector/maskrcnn_unified_v3_best.classes.json
models/damage_detector/maskrcnn_unified_v3_best.thresholds.json
models/part_detector/maskrcnn_hitl_finetuned_best.pth
models/part_detector/maskrcnn_hitl_finetuned_best.classes.json
```
Or train them with the commands in Stage 2 / Stage 2b below. The vehicle detector's weights download automatically on first run (torchvision, ~170 MB).

**3. Run**
```
python -m src.app            # then open http://127.0.0.1:7860
python -m pytest tests/      # optional: 56 tests, no models or network needed
```

**Optional: plain-English report with Gemma.** Install Ollama (https://ollama.com/download) and run `ollama pull gemma4:e4b`. Without it, the "Write report" button gives a template report built from the same estimate.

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

## Stage 1: Car Classification
Classifies the make/model/year of a car from an image using a ResNet-50 model.
### Dataset being used for car classification: 
https://www.kaggle.com/datasets/eduardo4jesus/stanford-cars-dataset

### Approach
-Images are cropped by their bounding box before resizing  
-Split: 70% Train, 15% val, 15% test, stratified by class for balanced representations across all 196 classes  
-Model: ResNet-50 pretrained on ImageNet, fine-tuned with swapped final layer for 196 classes  
-Data Augmentation (Random horizontal flip, rotation, color jitter) Applied to training set  
-Best checkpoint saved based on validation accuracy, not just the final epoch

### Results
No augmentation, 10 epochs |79.62% test accuracy|  
(Best checkpoint) With augmentation, 20 epochs |84.37% test accuracy|

### Error Analysis
Confusion matrix shows misclassifications are concentrated on similar versions of the same car, such as different body styles (coupe vs. convertible), trims, or adjacent model years.

## Stage 2: Damage Detection
Detects and localizes vehicle damage from an image using a Mask R-CNN model, identifying bounding box and damage type (scratch, dent, etc.)
### Dataset being used for damage detection:
https://drive.google.com/file/d/1bbyqVCKZX5Ur5Zg-uKj0jD0maWAVeOLx/view  
Citation:  
@article{wang2023cardd,  
  title={CarDD: A New Dataset for Vision-Based Car Damage Detection},  
  author={Wang, Xinkuang and Li, Wenjing and Wu, Zhongcheng},  
  journal={IEEE Transactions on Intelligent Transportation Systems},  
  volume={24},  
  number={7},  
  pages={7202--7214},  
  year={2023},  
  doi={10.1109/TITS.2023.3258480}
}
###### Early prototyping done on this dataset: (https://www.kaggle.com/datasets/lplenka/coco-car-damage-detection-dataset)

### Approach
-COCO-format annotations parsed into Pytorch's detection format  
-Mask R-CNN with ResNet-50 FPN backbone, fine-tuned for 6 damage classes (+ background)
-Data Augmentation applied  
-Trained with SGD + momentum, using a step learning rate scheduler  
-Best checkpoint saved based on validation loss  
-Non-maximum suppression (NMS) threshold tuned (0.3) to reduce overlapping box predictions  

### Results

CarDD, 10 epochs, fixed LR, Val_Loss = 0.6055 | Test_Loss = 0.5758  
(Best Checkpoint) CarDD, 15 epochs, LR scheduler, Val_loss = 0.5772 | Test_Loss  = 0.5450

### COCO Evaluation (CarDD test set, 374 images)
`python -m src.damagedetection.evaluate_map`

| Class | Box AP | Mask AP | Mask AP50 | Precision @0.5 conf | Recall @0.5 conf |
|---|---|---|---|---|---|
| dent | 0.300 | 0.317 | 0.632 | 0.50 | 0.73 |
| scratch | 0.302 | 0.275 | 0.618 | 0.49 | 0.73 |
| crack | 0.221 | 0.121 | 0.341 | 0.42 | 0.63 |
| glass shatter | 0.822 | 0.852 | 0.981 | 0.87 | 0.94 |
| lamp broken | 0.555 | 0.597 | 0.754 | 0.55 | 0.86 |
| tire flat | 0.795 | 0.828 | 0.904 | 0.64 | 0.94 |
| **All** | **0.499** | **0.498** | **0.705** | | |

Glass shatter and flat tires are reliable; dents, scratches and especially cracks are the weak classes. At the app's 0.5 confidence cutoff about half of dent/scratch detections don't match a labeled damage (some of that is ambiguous extents, e.g. one long scratch predicted as two). Raising the cutoff to 0.8 lifts dent/scratch precision to ~0.70 at ~0.55 recall.

### Error Analysis
-Occasional damage-type confusion on similar categories, such scratches near headlights being misclassified as "lamp broken"  
-False-postive detections on undamaged areas (especially true for flat tire classifications)  
-Further improvement and tuning is planned

### Unified damage detector (current model)
The CarDD-only model works on CarDD-style close-ups but not on everyday photos: on the Humans in the Loop test photos it found 1% of scratches, and it flagged damage on 45 of 60 photos of undamaged cars. Retrained on a merged dataset (`python -m src.damagedetection.build_damage_dataset`):
-**Sources:** CarDD + Humans in the Loop damage labels (814 photos of everyday damaged cars) + 400 undamaged Carparts-seg photos as negatives (no annotations), so the model learns what intact glass and panels look like  
-**Unified classes:** scratch, paint damage (paint chip / flaking / corrosion), dent, crack, broken (lamp broken / glass shatter / broken part; the part model says *which* part broke), missing part, tire flat  
-**Training:** fine-tuned from the CarDD checkpoint, 6 epochs (3 at LR 0.005, then 0.0005, 5e-5, 5e-6), best val loss 0.599  
```
python -m src.damagedetection.train --data-root data/damage_unified --img-dir-pattern ".." --include-empty --init-from models/damage_detector/maskrcnn_cardd_best.pth --checkpoint models/damage_detector/maskrcnn_unified_best.pth --epochs 6 --lr-step-size 4
python -m src.damagedetection.evaluate_map --data-root data/damage_unified --img-dir-pattern ".." --split test_hitl --checkpoint models/damage_detector/maskrcnn_unified_v3_best.pth
```
(The run was interrupted twice and resumed from its best checkpoint with `--init-from`; the final model is `maskrcnn_unified_v3_best.pth`.)

| Test set | CarDD-only model | Unified model |
|---|---|---|
| CarDD test, mask AP (unified classes) | 0.459 | 0.451 |
| HITL test (everyday damaged cars), mask AP | 0.006 | 0.052 |
| Undamaged cars: photos with false damage (conf >= 0.5) | 45 / 60 | **2 / 60** |

-False alarms on clean cars are essentially gone, with CarDD accuracy unchanged  
-Everyday-photo accuracy is up ~9x but still low (scratch recall 7%, paint damage 1%); "missing part" is the best HITL class (mask AP 0.19). HITL is only 624 of the 3,840 training images and its annotation style differs from CarDD (many small, loosely drawn scratches), so it's underweighted  
-On damaged-car photos it still adds some false positives (e.g. a "dent" on an intact rear quarter panel) and can draw one oversized dent mask over a whole crumpled area  

**Tried: oversampling the everyday (HITL) photos 3x** (`--oversample "hitl=3"`, HITL = 37% of each epoch instead of 16%). Not adopted:

| | Unified (current) | HITL oversampled 3x |
|---|---|---|
| CarDD test, mask AP | **0.451** | 0.442 |
| HITL test, mask AP | 0.052 | **0.063** |
| Undamaged cars with false damage | **2 / 60** | 5 / 60 |
| Detections per HITL photo | 5.2 | 7.2 |

It finds somewhat more everyday damage (scratch recall 7% -> 9%, paint damage 1% -> 4%, missing part AP 0.19 -> 0.25) but adds false positives everywhere, and false positives turn directly into wrong dollars in the estimate. The everyday-photo gap looks like a labeling-style mismatch (HITL draws many small, loose scratch polygons) more than a data-volume problem.

### Per-damage-type confidence cutoffs
One 0.5 cutoff for every damage type let many false alarms through, and each one becomes a wrong line in the estimate. `tune_thresholds.py` picks a cutoff per type on the **validation** set (F1; cutoffs only move up from 0.5), saved as `<checkpoint>.thresholds.json` and used by default (`predict_damage(confidence_threshold=None)`). If nothing passes the stricter cutoffs but the model saw something above 0.5, the single most confident detection is kept, so a damaged car never gets an empty estimate. Tuned cutoffs: scratch 0.75, dent 0.60, crack 0.60, broken 0.85, tire flat 0.95 (paint damage, missing part stay at 0.5).

Held-out test sets (detections matched at IoU 0.5):

| | 0.5 for all | Tuned + fallback |
|---|---|---|
| CarDD: false alarms / recall | 509 / 0.73 | **301** / 0.66 |
| Everyday (HITL): false alarms / recall | 422 / 0.14 | **162** / 0.08 |
| Everyday damaged photos with nothing found | 2 / 120 | 2 / 120 |
| Undamaged cars flagged | 2 / 60 | 2 / 60 |

A precision-weighted objective (F0.5) was tried first: ~85% fewer false alarms, but 50 of 120 everyday damaged-car photos came back with no damage at all, so the balanced version is used. Trade-off seen on one test photo: the tuned cutoffs drop a false "scratch" but also a real broken headlight (confidence 0.79 < 0.85); the demo has a checkbox to switch back to a single cutoff.

## Stage 2b: Part Detection + Repair Action
CarDD labels damage type but not *which part* is damaged, and the cost stage needs the part and the likely repair.
### Part detection
-**Stage 1:** Mask R-CNN trained on Ultralytics Carparts-seg (https://docs.ultralytics.com/datasets/segment/carparts-seg), 3,833 mostly undamaged whole-car photos, 12 merged part classes  
-**Stage 2 (current model):** fine-tuned from that checkpoint on the Humans in the Loop "Car Parts and Car Damages" dataset (https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/, CC0): 998 photos of damaged cars, 18 part classes including fender, quarter panel, rocker panel, roof, grille  
-Note: in that download the folder names are swapped ("Car damages dataset" holds the part labels). 441 photos have both part and damage labels; 120 of them are held out as the test set  
-Fine-tuning (not pooling the datasets) because Carparts-seg never labels fenders / quarter panels / side windows, so pooled training would call those "background" on half the photos  
-Overlapping masks of different parts are de-duplicated (one panel, one name)  
```
python -m src.damagedetection.convert_hitl
python -m src.damagedetection.train --data-root "data/Car parts and car damages dataset" --img-dir-pattern "Car damages dataset/File1/img" --checkpoint models/part_detector/maskrcnn_hitl_finetuned_best.pth --init-from models/part_detector/maskrcnn_carparts_best.pth --epochs 20
python -m src.damagedetection.evaluate_part_matching --checkpoint models/part_detector/maskrcnn_hitl_finetuned_best.pth
```
### Repair action
No dataset labels severity, and the cost stage doesn't need an abstract severity anyway: it needs the repair. So each damage goes straight to an action, using the same names as the cost estimator:
-Each damage mask is matched to the part mask it overlaps most; **extent** = fraction of that part the damage covers  
-Glass shatter / lamp broken -> replace; flat tire -> repair (plug)  
-Crack or dent on glass, a light, or the grille -> replace  
-Dent: extent < 5% -> paintless dent repair, < 20% -> repair and refinish, else replace  
-Scratch: < 25% -> refinish only, else repair and refinish  
-Crack: < 10% -> repair and refinish, else replace  
-No part matched -> same idea using the fraction of the image  
-**Collision context:** if the photo shows a broken lamp / shattered glass or 4+ separate damages, dent/scratch/crack actions go up one level. On the hand labels the outlined damage's own size barely predicts the repair (severe damages had a *smaller* median outline than moderate ones); a small dent on a panel that took a real hit still means replacement  

Rules live at the top of `src/damagedetection/repair_action.py`. Sanity check against 100 hand severity labels (`labels/severity_labels.csv`, labeled by Claude from the images; refinish/PDR ~ minor, repair ~ moderate, replace ~ severe): `python -m src.damagedetection.evaluate_repair_action`
### Results
**Is each damage matched to the right part?** 1,413 labeled damages on the 120 held-out HITL photos (ground-truth damage masks):

| Part model | Correct part | Wrong part | No part found |
|---|---|---|---|
| Carparts-seg only | 49.8% | 24.6% | 25.6% |
| HITL, trained from COCO weights | 82.4% | 15.3% | 2.3% |
| **Carparts-seg -> fine-tuned on HITL** | **88.0%** (87.5% with de-duplication) | 9.8% | 2.3% |

Per part (fine-tuned): front bumper 94%, front door 92%, back bumper 92%, hood 90%, quarter panel 85%, fender 83% (0% before: no class), headlight 82%; weakest is back door 63% (confused with front door / quarter panel). Fine-tuning mostly helps doors: training from COCO weights confused front and back doors 106 times.

**On CarDD close-ups:** damages landing on a detected part went from 46/100 to 84/100.

**Repair actions vs. 100 hand labels:** 56% with extent rules alone -> 69% with collision context -> **71%** with the fine-tuned part model (crack 80%, dent 60%, scratch 60%, lamp / glass 100%, tire 80%).

**Remaining weak spot: the damage detector** on everyday photos (see "Unified damage detector" above). The retrained model removed false damage on undamaged cars (45/60 -> 2/60 photos) and the false "dent" on an intact windshield, but recall on everyday scratches and paint damage is still low. Oversampling the everyday photos found a bit more damage but added false positives (see above); per-type cutoffs then cut false alarms further.

## Car Identification Experiments (Gemma 4 vs. ResNet)
Tested whether a general vision-language model (Gemma 4, run locally via Ollama) could identify the car better than the ResNet, which only knows 196 models up to 2012.
### Setup
1. Install Ollama: https://ollama.com/download
2. `ollama pull gemma4:e4b` (fits a 12GB GPU)
### Run (from repo root)
```
python -m src.gemma.eval_car_classification --mode closed --limit 200
python -m src.gemma.eval_car_classification --mode open --limit 200
```
### Results
Zero-shot gemma4:e4b on 200 images of the same Stanford Cars test split:

| Mode | Metric | Gemma 4 e4b | ResNet-50 (fine-tuned) |
|---|---|---|---|
| Closed (pick 1 of 196 classes) | exact class | 31.0% | 84.37% |
| Open (name it freely) | make | 61.5% | - |
| Open | make + model | 19.0% | - |
| Open | year within 1 | 21.0% | - |

On 3 real damaged-car photos (Civic Si coupe, Altima coupe, Acura RSX, none of which are in Stanford Cars) the ResNet got 0/3; Gemma and Qwen2.5-VL got 3/3 makes but only 1/3 models.
**Decision:** identifying the exact car from a photo isn't reliable enough for pricing, so the app gets the vehicle from its **VIN** (decoded with NHTSA's free vPIC API, `src/carclassification/vin_decoder.py`). A vision model can still pre-fill a guess for the user to confirm.

## Stage 3: Cost Estimation
Turns the detected damage (part + repair action + extent) into a low/high repair cost range. Connected end to end: **photo (+ VIN) -> damage -> part -> repair action -> $ range**, shown in the demo page.
### Approach
-No public dataset of labeled repair costs exists, so v1 is rules-based, structured like a real body-shop estimate: labor hours x labor rate + parts + paint materials (billed per refinish hour), with flat prices for paintless dent repair, windshield chips, tire plugs, etc.  
-**From the vision pipeline** (`estimate_from_assessment`): each part-model class maps to a price-table part (e.g. `quarter_panel`, `back_glass` -> rear window, `mirror` -> side mirror); the repair action comes straight from `repair_action.py`; the part's damaged extent picks the size bucket for repair hours (< 5% minor, < 20% moderate, else severe). A flat tire is priced as the tire  
-Multiple damages on the **same physical part** (same part mask) are merged into one repair at the most work any of them needs, so a panel is repaired and painted once; two different doors stay separate lines  
-The VIN's make sets the vehicle class (luxury / exotic makes scale part and labor costs); without a VIN the car is priced as standard, with a note  
-Damage that couldn't be matched to a part is listed but not priced  
-Every number is a [low, high] range, so the output is always a range  
-`estimate_repair` also accepts free-text part names ("driver front door"), used by the standalone demo below  
### Calibration
The numbers in `src/costestimation/cost_tables.json` were first rough guesses; they're now calibrated against published US cost ranges for 17 common jobs (`python -m src.costestimation.calibration`, sources cited per job):
-Labor $60-105/hr (posted national average ~$75-86/hr, ~$54-105 across states) and paint materials $28-45 per refinish hour  
-Refinish hours include blending into adjacent panels; "refinish only" jobs include prep time  
-Part prices adjusted per job (e.g. bumper cover, windshield incl. ADAS recalibration, tire, curb rash)  

| | Before | After |
|---|---|---|
| Jobs with estimate midpoint within -25%/+33% of the published midpoint | 10 / 17 | **17 / 17** |
| Jobs whose range overlaps the published range | 17 / 17 | 17 / 17 |

A test (`test_price_table_stays_calibrated_to_published_ranges`) keeps future table edits inside these bands.
### Caveat
The calibration sources are consumer cost guides, which are broad and sometimes disagree, **not real shop quotes**. Fender and hood replacement still sit on the high side (midpoint ratio ~1.25; their published range comes from one guide). Real calibration would use actual repair quotes. Edit the JSON to change prices; no code changes needed.
Detection errors flow straight into dollars: on one test photo a false "dent" on an intact rear quarter panel became the single most expensive line ($1,005-$3,780), because replacing a quarter panel is major bodywork.
### Run
```
python -m src.app                                                   # demo page with the estimate
python -m src.costestimation.estimator                              # standalone demo estimate
python -m pytest tests/
```

## Stage 4: Plain-English Report
`src/gemma/report.py` turns the structured result (vehicle, each repaired part with its repair and cost, total) into a short report for the car owner: a summary, one bullet per repair in everyday words, questions to ask a body shop, and a reminder to get two or three quotes.
-Gemma 4 (e4b, local via Ollama, free) **only writes**: it never sees the photo or decides anything, so it can't invent damage  
-**Safety check:** every dollar amount in Gemma's text must be one of the amounts in the estimate; otherwise, or if Ollama isn't running, a plain template report is used  
-~6 s per report once the model is loaded (first call ~1-2 min while it loads)  

## Stage 5: Nearby Repair Shops
`src/shops/finder.py` lists body / collision shops near a ZIP code or city using **OpenStreetMap** (Nominatim to geocode, Overpass to search; free, no API key). Body / collision shops are listed first, then other repair shops, by distance, with address, phone and website when mapped.
-Coverage is volunteer-mapped: decent in cities, less complete than Google Places, and some entries lack addresses or phones  
-A search takes ~10-30 s (Overpass is a free community server)  
