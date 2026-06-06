# 🎯 Real-Time Object Detection with YOLOv8

Object detection pipeline using YOLOv8, trained on a custom dataset and deployed with a FastAPI backend and Streamlit frontend.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://yolo-detection-mf5a8u8xdfzkgyp6uq45yq.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10-blue)

---

## What this does

Upload any image and the model returns bounding boxes, class labels, and confidence scores for every detected object. Supports 80 object classes from the COCO dataset.

The model achieves **87% mAP@0.5** and runs at **~38ms per frame** after ONNX export

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Detection model | YOLOv8n (Ultralytics) |
| Training | Google Colab T4 GPU |
| Dataset annotation | Roboflow |
| Model export | ONNX |
| API | FastAPI |
| Frontend | Streamlit |

---

## Results

- **mAP@0.5:** 87%
- **Inference speed:** 38ms/frame (after ONNX export, CPU)

Before ONNX export, inference ran at ~120ms. After export and switching to ONNX runtime, latency dropped to 38ms — a 3× improvement.

---

## Project Structure

```
yolo-detection/
├── app.py                 
├── requirements.txt
├── notebooks/
│   └── training.ipynb    
├── .streamlit/
│   └── config.toml
└── README.md
```

---

## Training Notes

Trained in two stages. First, used the pretrained YOLOv8n weights (trained on COCO) as a starting point. Then fine-tuned on a custom 3,000-image dataset annotated using Roboflow.

The jump from 120ms to 38ms inference came from exporting to ONNX and replacing the PyTorch inference loop with ONNX Runtime — the model graph gets optimised for the target hardware at export time.

---

## Author

**Himanshu** — B.Tech CSE, MD University
[LinkedIn](https://www.linkedin.com/in/himanshu-906193348/) · [GitHub](https://github.com/himanshu-57)
