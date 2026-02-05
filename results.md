# Maritime Object Detection: YOLOv8 with Attention Modules

## 1. Experimental Setup

### 1.1 Dataset
| Item | Description |
|------|-------------|
| Task | Maritime Object Detection (2-class) |
| Classes | fishingboat (0), ship (1) |
| Total Images | 420 |
| Fishingboat | 210 images |
| Ship | 210 images |
| Train/Val Split | 80% / 20% |
| Image Size | 640 × 640 |

### 1.2 Models
| Model | Description | Base Architecture |
|-------|-------------|-------------------|
| **YOLO** | YOLOv8n Baseline | YOLOv8 nano |
| **YOLO+CA** | YOLOv8n + Channel Attention | YOLOv8 nano + CA module |
| **YOLO+CBAM** | YOLOv8n + CBAM | YOLOv8 nano + CBAM module |
| **YOLO+CA+CLIP** | YOLOv8n + CA + CLIP Fusion | YOLOv8 nano + CA + Semantic |
| **YOLO+CBAM+CLIP** | YOLOv8n + CBAM + CLIP Fusion | YOLOv8 nano + CBAM + Semantic |

### 1.3 Training Configuration
| Parameter | Value |
|-----------|-------|
| Epochs | 200 |
| Batch Size | 64 |
| Optimizer | SGD |
| Learning Rate | 0.01 |
| Image Size | 640 |
| Device | CUDA (GPU) |

---

## 2. Main Results

### 2.1 Object Detection Performance (200 epochs)

| Model | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 |
|-------|-----------|--------|----------|--------|-----------|
| **YOLO** | 0.8725 | 0.7387 | 0.8000 | 0.8036 | 0.5855 |
| **YOLO+CA** | **0.9347** | 0.7040 | 0.8032 | **0.8261** | **0.6127** |
| **YOLO+CBAM** | 0.8842 | **0.7383** | **0.8047** | 0.8051 | 0.5780 |
| **YOLO+CA+CLIP** | 0.8365 | 0.7243 | 0.7763 | 0.7742 | 0.5702 |
| **YOLO+CBAM+CLIP** | 0.8252 | 0.7020 | 0.7586 | 0.7512 | 0.5393 |

### 2.2 Best Performance Summary

| Metric | Best Model | Value |
|--------|------------|-------|
| Precision | **YOLO+CA** | **0.9347** |
| Recall | YOLO | **0.7387** |
| F1-Score | YOLO+CBAM | **0.8047** |
| mAP@50 | **YOLO+CA** | **0.8261** |
| mAP@50-95 | **YOLO+CA** | **0.6127** |
| Training Stability | YOLO | Val mAP Std: 0.1136 |

### 2.3 Performance Improvement over Baseline

| Model | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 |
|-------|-----------|--------|----------|--------|-----------|
| **YOLO+CA** | **+7.13%** | -4.69% | +0.39% | **+2.80%** | **+4.65%** |
| **YOLO+CBAM** | +1.34% | -0.05% | +0.58% | +0.19% | -1.29% |
| **YOLO+CA+CLIP** | -4.13% | -1.95% | -2.96% | -3.67% | -2.61% |
| **YOLO+CBAM+CLIP** | -5.42% | -4.97% | -5.18% | -6.53% | -7.90% |

---

## 3. Training Stability Analysis

| Model | Avg Train Loss | Avg Val Loss | Final Train Loss | Final Val Loss | Val mAP Std |
|-------|----------------|--------------|------------------|----------------|-------------|
| **YOLO** | 2.8245 | 3.5335 | 1.8541 | 2.9621 | **0.1136** |
| **YOLO+CA** | 2.8291 | 3.5908 | 1.8322 | 2.7686 | 0.1260 |
| **YOLO+CBAM** | 2.8718 | 3.5980 | 1.8741 | 3.0156 | 0.1164 |
| **YOLO+CA+CLIP** | 3.1941 | - | 2.0157 | 3.0985 | 0.1249 |
| **YOLO+CBAM+CLIP** | 3.3395 | - | 2.0914 | 3.0963 | 0.1181 |

### Best Epoch Information

| Model | Best Epoch | Best mAP@50 |
|-------|------------|-------------|
| **YOLO** | 181 | 0.8216 |
| **YOLO+CA** | 164 | **0.8341** |
| **YOLO+CBAM** | 163 | 0.8050 |
| **YOLO+CA+CLIP** | 173 | 0.7854 |
| **YOLO+CBAM+CLIP** | 152 | 0.7518 |

---

## 4. Per-Class Performance (Confusion Matrix)

### 4.1 Fishingboat Class

| Model | TP | FP | TN | FN | Precision | Recall | F1 |
|-------|----|----|----|----|-----------|--------|-----|
| YOLO | 155 | 51 | 61 | 28 | 0.7524 | 0.8470 | 0.7969 |
| YOLO+CA | 149 | 57 | 63 | 26 | 0.7233 | 0.8514 | 0.7822 |
| YOLO+CBAM | 154 | 52 | 62 | 36 | 0.7476 | 0.8105 | 0.7778 |
| YOLO+CA+CLIP | 148 | 58 | 60 | 33 | 0.7184 | 0.8177 | 0.7649 |
| YOLO+CBAM+CLIP | 137 | 69 | 65 | 46 | 0.6650 | 0.7486 | 0.7044 |

### 4.2 Ship Class

| Model | TP | FP | TN | FN | Precision | Recall | F1 |
|-------|----|----|----|----|-----------|--------|-----|
| YOLO | 44 | 10 | 233 | 8 | 0.8148 | 0.8462 | 0.8302 |
| YOLO+CA | 42 | 12 | 232 | 9 | 0.7778 | 0.8235 | 0.8000 |
| YOLO+CBAM | 43 | 11 | 241 | 9 | 0.7963 | 0.8269 | 0.8113 |
| YOLO+CA+CLIP | 41 | 13 | 236 | 9 | 0.7593 | 0.8200 | 0.7885 |
| YOLO+CBAM+CLIP | 43 | 11 | 251 | 12 | 0.7963 | 0.7818 | 0.7890 |

---

## 5. Model Efficiency

| Model | Parameters | Training Time | Params/mAP | Time/mAP (sec) |
|-------|------------|---------------|------------|----------------|
| YOLO | 3,011,238 | 0h 49m 28s | 5,142,744 | 5,069.87 |
| **YOLO+CA** | 3,036,710 | 0h 49m 49s | **4,955,943** | **4,878.16** |
| YOLO+CBAM | 3,037,126 | 0h 49m 44s | 5,254,904 | 5,164.22 |
| YOLO+CA+CLIP | 3,587,686 | 1h 3m 15s | 6,291,650 | 6,656.63 |
| YOLO+CBAM+CLIP | 3,588,102 | 1h 2m 13s | 6,653,301 | 6,922.07 |

---

## 6. Key Findings

### 6.1 Attention Module Effects

1. **CA (Channel Attention) - Best Performance**
   - Precision: +7.13% improvement (0.8725 → 0.9347)
   - mAP@50: +2.80% improvement (0.8036 → 0.8261)
   - mAP@50-95: +4.65% improvement (0.5855 → 0.6127)
   - Best efficiency (lowest Params/mAP ratio)

2. **CBAM (Convolutional Block Attention Module)**
   - F1-Score: +0.58% improvement
   - Most balanced Precision-Recall trade-off
   - Recall maintained while improving precision

3. **CLIP Semantic Fusion - Negative Effect**
   - CA+CLIP: -3.67% mAP@50 compared to baseline
   - CBAM+CLIP: -6.53% mAP@50 compared to baseline
   - Additional semantic fusion hurts performance on this dataset

### 6.2 Model Comparison Summary

- **YOLO+CA**: Best overall performance (mAP@50: 0.8261, mAP@50-95: 0.6127)
- **YOLO+CBAM**: Best F1-Score (0.8047), balanced detection
- **YOLO (Baseline)**: Best recall (0.7387), most stable training
- **CLIP variants**: Not recommended for this task

### 6.3 Observations

1. CA attention module significantly improves detection performance
2. CBAM provides balanced improvement with minimal recall loss
3. CLIP semantic fusion is counterproductive for small datasets
4. Simple attention (CA) outperforms complex attention (CBAM+CLIP)

---

## 7. Conclusion

1. **Best Overall Model**: YOLO+CA with mAP@50 of 0.8261 (+2.80% over baseline)
2. **Best Precision Model**: YOLO+CA with precision of 0.9347 (+7.13% over baseline)
3. **Best Efficiency**: YOLO+CA with lowest Params/mAP ratio
4. **Recommendation**:
   - Use YOLO+CA for best detection performance
   - Use YOLO+CBAM for balanced precision/recall
   - Avoid CLIP fusion for small-scale maritime datasets

---

## Appendix: Raw Data Sources

- Detection results: `/data/harim/논문자료1 - 코드/comparison_results_ep200.json`
- Training logs: `/data/harim/논문자료1 - 코드/runs/`
- Original dataset: `/data/harim/논문자료1 - 코드/yolo_dataset/`
