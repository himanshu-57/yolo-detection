# Vehicle Detection with YOLOv8

Upload a road image to detect buses, motorcycles, cars and trucks.

**Live demo:** https://yolo-detection-mf5a8u8xdfzkgyp6uq45yq.streamlit.app/

## Model
- YOLOv8n, pretrained weights fine-tuned for 30 epochs at 640 px
- Trained on a Kaggle T4 GPU
- Dataset: [Roboflow Universe vehicles dataset](https://universe.roboflow.com/exjobb-dq06p/vehicles-k83q3) (3,906 train, 220 validation, 153 test images)

## Test results

| mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---|---|---|
| 0.922 | 0.684 | 0.896 | 0.881 |

## Limitations
- Works on still images only.
- The test set is small, so performance on other roads and lighting may be lower.
- Struggles with aerial photos with small vehicles.