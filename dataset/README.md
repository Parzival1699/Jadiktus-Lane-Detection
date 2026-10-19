# Dataset

## Source
- **JPJ** by bestgetsbetter (2023), Roboflow Universe: https://universe.roboflow.com/bestgetsbetter/jpj
- Obtained through the Kaggle mirror **"Road Lane Instance Segmentation"** by sovitrath:
  https://www.kaggle.com/datasets/sovitrath/road-lane-instance-segmentation
- License: **CC BY 4.0**. Images were **not** collected by the team.
- 1,133 images, COCO instance-segmentation (polygon) format. Roboflow export: auto-orient and resize to 640x640 (stretch), no augmentation.

## How to get it
The dataset is **not stored in this repository**. The notebook `src/training/Jadiktus_lane_colab_v2.ipynb` downloads it:

```python
import kagglehub
path = kagglehub.dataset_download("sovitrath/road-lane-instance-segmentation")
```
and converts it to YOLO-segmentation format (sections 2-4 of the notebook).

## Classes used (index order)
0 divider-line, 1 dotted-line, 2 double-line, 3 road-sign-line, 4 solid-line.
The sixth class, `random-line` (926 instances), is excluded and treated as background.

## Splits
| Split | Images | Source |
|---|---|---|
| Training | 868 | dataset's training part (1,021 images), grouped by source file name; seed searched so every class has >= 10 validation images |
| Validation | 153 | same |
| Testing | 112 | dataset's own validation part, untouched until final evaluation |

Instances per class:

| | divider | dotted | double | road-sign | solid |
|---|---|---|---|---|---|
| Training | 335 | 5,038 | 108 | 213 | 1,469 |
| Validation | 61 | 904 | 21 | 33 | 261 |
| Testing | 26 | 621 | 4 | 24 | 203 |

Images per class in training: 173 / 743 / 63 / 100 / 802. `double-line` has fewer than 100 training images (108 instances) and only 4 test instances, so its test metrics are unreliable.

## Team's own footage
Motorcycle-mounted camera footage (portrait video) was used **only** for demonstration and qualitative testing, never for training.
