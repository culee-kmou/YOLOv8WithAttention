# YOLOv8 + Attention Module Comparative Experiment Code

## Experiment Overview
- **Objective**: Compare the effects of applying Attention Modules (CA, CBAM) to YOLOv8
- **Task**: Maritime Object Detection (Binary Classification)
- **Classes**: fishingboat, ship

## Directory Structure
```
YOLOv8withAttention/
├── README.md
├── train_all_compare.py
├── augment_dataset.py
├── yolov8n.pt
├── modules/
│   ├── coord_attention.py
│   ├── cbam.py
│   └── clip_fusion.py
└── yolo_dataset/
    ├── data.yaml
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

## Compared Models
1. YOLOv8n (Baseline)
2. YOLOv8n + Coordinate Attention (CA)
3. YOLOv8n + CBAM
4. YOLOv8n + CA + CLIP Semantic Fusion
5. YOLOv8n + CBAM + CLIP Semantic Fusion

## How to Run

### Environment
```bash
pip install ultralytics torch torchvision
```

### Dataset Path
Edit `train_all_compare.py`:
```python
data='/path/to/yolo_dataset/data.yaml'
```

### Training
```bash
python train_all_compare.py --epochs 200 --seed 42
```

## Notes
This codebase was used for controlled comparative experiments reported in the associated journal manuscript.
