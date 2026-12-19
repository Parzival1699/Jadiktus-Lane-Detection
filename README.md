# Team Jadiktus: Lane and Road-Mark Detection (YOLOv8n-seg)

Computer Vision course project, **Camarines Sur Polytechnic Colleges, College of Computer Studies**
Instructor: GULANE, Elena Clarexe

## Group members (BS Computer Science - A)
- MALANON, Remar
- ATIENZA, Lawrence
- ORTINERO, Frederick
- RAÑA, Mark Vincent
- PARRO, Carl Gerald
- MORANDARTE, John Careal

## Assigned Group Project Specialization
**Specialization 7: Lane and Road-Mark Detection**. A vision-based 4WD robot that detects lane/road markings, finds the approximate lane center, compares it with the robot's position and adjusts steering.

**Status: Midterm (SEE -> RECOGNIZE).** The robot control part (DECIDE -> ACT) is added in the Final.

## Project description
A YOLOv8n-seg instance-segmentation model, fine-tuned on a public road-lane dataset, detects five kinds of road markings. A rule-based lane-analysis step turns the masks into a lane-center point, a steering hint and an (experimental) straight / left-curve / right-curve estimate. The demo runs on images, folders of images, video files and webcams, on a CPU.

## System overview / workflow
```
Image / video frame / webcam
   -> Preprocessing 1: rotate frame upright (our phone/camera videos are portrait)
   -> Preprocessing 2: crop road band (15-42 % of frame height; removes sky and dashboard)
   -> YOLOv8n-seg (letterbox 640, conf >= 0.35)
   -> lane masks + class + confidence
   -> lane analysis (near / mid / far bands): lane center, offset, steering hint, road-pattern estimate
   -> visual output (overlay, labels, center point, FPS)
```
Offline workflow: Kaggle/Roboflow dataset -> COCO-to-YOLO conversion (5 classes) -> train/val split -> fine-tune on a Colab T4 -> evaluate on val and test -> `best.pt` used by the demo.

## Hardware used
| Component | Specification | Purpose |
|---|---|---|
| Camera | SJCAM C100+, 4k downscaled to 480p], motorcycle-mounted, portrait video | demonstration and unseen-scenario footage |
| Training GPU | NVIDIA Tesla T4 (Google Colab) | training and evaluation |
| Demo computer | Ryzen 5 5600G desktop PC, 16 GB RAM, CPU only | live demo, about 11-16 FPS |

Robot hardware (chassis, motors, driver, controller) is documented in the Final.

## Software / tools
Python 3.13.15 (Colab) and Python 3.13.7 for the demo, Ultralytics 8.4.182, PyTorch 2.11.0, OpenCV, NumPy, KaggleHub, Google Colab. See `requirements.txt`.

## Computer Vision methodology
Instance segmentation was chosen over bounding boxes because lane markings are long, thin and diagonal. Details: preprocessing, model, training settings, parameters and the lane-analysis algorithm are documented in the project report. Key settings:

| Setting | Value |
|---|---|
| Model | YOLOv8n-seg, COCO-pretrained, fine-tuned 80 epochs (batch 16, imgsz 640, AdamW auto lr 0.001111, seed 0) |
| Augmentation | rotation +-10 deg, HSV-value 0.5, mosaic, scale 0.5, translate 0.1, flip 0.5, erasing 0.4 |
| Demo confidence / label threshold | 0.35 / 0.5 |
| Road crop | rows 15 % - 42 % of the (upright) frame |
| Steering dead zone / curve threshold | +-0.08 / 0.03 |
| Video smoothing | 0.7 old + 0.3 new (offset and curvature) |

## Dataset overview
Public dataset, not collected by the team: **JPJ** (bestgetsbetter, 2023, CC BY 4.0) via Kaggle "Road Lane Instance Segmentation" (sovitrath). 1,133 images, five classes used (divider-line, dotted-line, double-line, road-sign-line, solid-line), split into 868 training / 153 validation / 112 testing images. Full details and counts: [`dataset/README.md`](dataset/README.md).

## Model / algorithm
YOLOv8n-seg, 3,386,095 parameters (fused), 11.9 GFLOPs, `best.pt` = 7.0 MB. Details and loading instructions: [`models/README.md`](models/README.md).

## Installation and setup
```bash
git clone [this repository URL]
cd Jadiktus-Lane-Detection
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```
The trained model is `models/best.pt` (included in the repository).

## Running the system
```bash
# video file (add --rotate cw if the video is sideways)
python src/vision/demo_yolo.py --source demo.mp4 --rotate cw --model models/best.pt

# one image or a folder of images, saving annotated results
python src/vision/demo_yolo.py --source test_frames/ --model models/best.pt --out_dir results/midterm/own_test

# webcam
python src/vision/demo_yolo.py --source 0 --model models/best.pt
```
Keys (video): `o` overlay on/off, space pause, `s` screenshot, `q` quit. Images: any key = next, `q` = quit.
Useful options: `--rotate none|cw|ccw|180`, `--no_crop` (for full dashcam-style frames), `--conf`, `--imgsz 480` (faster), `--save out.mp4`.

**Training / evaluation:** open `src/training/Jadiktus_lane_colab_v2.ipynb` in Google Colab, choose a T4 GPU runtime and run the cells in order (downloads the dataset, trains, evaluates, exports `best.pt`).

## Sample results
Mask metrics on the held-out **testing split (112 images)**:

| Class | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| divider-line | 0.658 | 0.577 | 0.615 | 0.628 | 0.437 |
| dotted-line | 0.828 | 0.658 | 0.733 | 0.778 | 0.391 |
| double-line (only 4 test instances) | 0.374 | 0.500 | 0.428 | 0.508 | 0.304 |
| road-sign-line | 0.714 | 0.520 | 0.602 | 0.575 | 0.322 |
| solid-line | 0.887 | 0.771 | 0.825 | 0.870 | 0.522 |
| **all classes** | **0.692** | **0.605** | **0.646** | **0.672** | **0.395** |

Bounding-box mAP50 on the testing split: 0.755. Speed: 11.5-16.3 FPS (37-46 ms model time) on the Ryzen 5 5600G CPU; 5.1 / 9.1 / 9.1 ms preprocess / inference / postprocess per image on the T4.

Figures (add the files to `results/midterm/`):
![Normalized confusion matrix](results/midterm/confusion_matrix_normalized.png)
![Training curves](results/midterm/results.png)
![Predictions on test images](results/midterm/val_batch0_pred.jpg)

**Own motorcycle footage (not used for training):** the five tested frames (2 straight, 1 left curve, 2 right curve) show road-edge lines and dividers detected with high confidence, but the **road-pattern estimate was correct on 0 of 5 frames** (2 wrong, 3 unknown) and is experimental. No labeled evaluation of the own footage was done for the Midterm.

## Known limitations
- Public car-dashcam training data vs. our motorcycle camera view (domain gap).
- Class imbalance: dotted-line is about 70 % of instances; double-line has only 63 training images.
- The test split probably contains near-duplicate frames of the training recordings, so test scores are likely optimistic.
- Lane center and road pattern are rule-based and depend on both lane boundaries being detected.

## Links to required project materials
| Material | Location |
|---|---|
| Project report (PDF) | [add link or file path] |
| Source code | `src/` |
| Dataset information | [`dataset/README.md`](dataset/README.md) |
| Trained model | [`models/best.pt`](models/) |
| Demonstration evidence | [`demonstration/README.md`](demonstration/README.md) |
| Results | [`results/`](results/) |

## Repository structure
```
Jadiktus-Lane-Detection/
├── README.md
├── requirements.txt
├── src/
│   ├── vision/      demo_yolo.py  (inference + lane analysis + visual output)
│   ├── training/    Jadiktus_lane_colab_v2.ipynb  (dataset prep, training, evaluation)
│   ├── testing/     how the own-footage test is run
│   └── robot/       Final project
├── dataset/         README.md (source, classes, splits)
├── models/          best.pt, README.md
├── results/         midterm/, test_1/, test_2/
└── demonstration/   README.md (photos, screenshots, video links)
```

## Acknowledgments and licenses
- Dataset: bestgetsbetter. (2023). *JPJ* [Data set]. Roboflow Universe, CC BY 4.0, obtained via sovitrath's Kaggle dataset "Road Lane Instance Segmentation".
- Model and framework: Ultralytics YOLOv8 (AGPL-3.0), PyTorch, OpenCV, NumPy.
- Full references are in the project report.
"# Jadiktus-Lane-Detection" 
