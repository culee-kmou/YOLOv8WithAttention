"""
5개 모델 비교 학습 스크립트 (확장판)
1. YOLOv8n (Baseline)
2. YOLOv8n + CA
3. YOLOv8n + CBAM
4. YOLOv8n + CA + CLIP
5. YOLOv8n + CBAM + CLIP

포함 지표:
- 기본: Precision, Recall, F1-Score
- 평균: Train/Val Loss, mAP
- 클래스별: 클래스별 Precision/Recall/F1, Confusion Matrix
- 학습 안정성: Val 표준편차, Best epoch
- 모델 효율성: 파라미터 대비 성능, 학습 시간
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import C2f
from datetime import datetime
import json
import time
import numpy as np
import csv

# 커스텀 모듈
from modules.coord_attention import CoordAtt
from modules.cbam import CBAM


# ============================================================
# Semantic Fusion Module (CLIP-style)
# ============================================================
class SemanticFusion(nn.Module):
    """CLIP-style Semantic Fusion"""
    def __init__(self, in_channels, num_classes=2, embed_dim=256):
        super().__init__()
        self.embed_dim = embed_dim

        self.vis_proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.SiLU(inplace=True)
        )

        self.class_prototypes = nn.Parameter(torch.randn(num_classes, embed_dim))
        self.scale = embed_dim ** -0.5

        self.out_proj = nn.Sequential(
            nn.Conv2d(embed_dim, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True)
        )
        nn.init.trunc_normal_(self.class_prototypes, std=0.02)

    def forward(self, x):
        B, C, H, W = x.shape
        identity = x

        vis = self.vis_proj(x)
        vis_flat = vis.flatten(2)

        prototypes = F.normalize(self.class_prototypes, dim=-1)
        vis_norm = F.normalize(vis_flat, dim=1)

        attn = torch.einsum('cd,bdp->bcp', prototypes, vis_norm) * self.scale
        attn = F.softmax(attn, dim=-1)

        attended = torch.einsum('bcp,bdp->bcd', attn, vis_flat)
        enhanced = torch.einsum('bcd,cd->bd', attended, prototypes)
        enhanced = enhanced.unsqueeze(-1).unsqueeze(-1)

        vis_enhanced = vis * (1 + enhanced)
        out = self.out_proj(vis_enhanced)

        return identity + out


# ============================================================
# C2f Wrapper Classes
# ============================================================
class C2fWithCA(nn.Module):
    """C2f + CA"""
    def __init__(self, original_c2f):
        super().__init__()
        self.c2f = original_c2f
        out_channels = original_c2f.cv2.conv.out_channels
        self.ca = CoordAtt(out_channels)
        if hasattr(original_c2f, 'f'): self.f = original_c2f.f
        if hasattr(original_c2f, 'i'): self.i = original_c2f.i

    def forward(self, x):
        return self.ca(self.c2f(x))


class C2fWithCBAM(nn.Module):
    """C2f + CBAM"""
    def __init__(self, original_c2f):
        super().__init__()
        self.c2f = original_c2f
        out_channels = original_c2f.cv2.conv.out_channels
        self.cbam = CBAM(out_channels)
        if hasattr(original_c2f, 'f'): self.f = original_c2f.f
        if hasattr(original_c2f, 'i'): self.i = original_c2f.i

    def forward(self, x):
        return self.cbam(self.c2f(x))


class C2fWithCAClip(nn.Module):
    """C2f + CA + CLIP"""
    def __init__(self, original_c2f):
        super().__init__()
        self.c2f = original_c2f
        out_channels = original_c2f.cv2.conv.out_channels
        self.ca = CoordAtt(out_channels)
        self.semantic = SemanticFusion(out_channels)
        if hasattr(original_c2f, 'f'): self.f = original_c2f.f
        if hasattr(original_c2f, 'i'): self.i = original_c2f.i

    def forward(self, x):
        return self.semantic(self.ca(self.c2f(x)))


class C2fWithCBAMClip(nn.Module):
    """C2f + CBAM + CLIP"""
    def __init__(self, original_c2f):
        super().__init__()
        self.c2f = original_c2f
        out_channels = original_c2f.cv2.conv.out_channels
        self.cbam = CBAM(out_channels)
        self.semantic = SemanticFusion(out_channels)
        if hasattr(original_c2f, 'f'): self.f = original_c2f.f
        if hasattr(original_c2f, 'i'): self.i = original_c2f.i

    def forward(self, x):
        return self.semantic(self.cbam(self.c2f(x)))


# ============================================================
# Injection Functions
# ============================================================
def inject_modules(model, wrapper_class):
    """모델에 attention 모듈 주입"""
    device = next(model.parameters()).device
    count = 0

    def replace_c2f(module):
        nonlocal count
        for name, child in module.named_children():
            if isinstance(child, C2f):
                wrapped = wrapper_class(child).to(device)
                setattr(module, name, wrapped)
                count += 1
            else:
                replace_c2f(child)

    replace_c2f(model)
    return count


# ============================================================
# Custom Trainers with History Tracking
# ============================================================
class ExtendedTrainerMixin:
    """학습 히스토리 추적을 위한 Mixin"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_losses = []
        self.val_losses = []
        self.val_maps = []
        self.best_epoch = 0
        self.best_map = 0

    def on_train_epoch_end(self, **kwargs):
        """에폭 종료 시 호출"""
        super().on_train_epoch_end(**kwargs) if hasattr(super(), 'on_train_epoch_end') else None

        # 현재 손실 저장
        if hasattr(self, 'loss') and self.loss is not None:
            if hasattr(self.loss, 'item'):
                self.train_losses.append(self.loss.item())
            elif isinstance(self.loss, (int, float)):
                self.train_losses.append(float(self.loss))


class BaselineTrainer(ExtendedTrainerMixin, DetectionTrainer):
    """Baseline (no modification)"""
    pass


class CATrainer(ExtendedTrainerMixin, DetectionTrainer):
    """CA Trainer"""
    def setup_model(self):
        super().setup_model()
        if self.model:
            count = inject_modules(self.model, C2fWithCA)
            print(f"[CA] Injected {count} modules")


class CBAMTrainer(ExtendedTrainerMixin, DetectionTrainer):
    """CBAM Trainer"""
    def setup_model(self):
        super().setup_model()
        if self.model:
            count = inject_modules(self.model, C2fWithCBAM)
            print(f"[CBAM] Injected {count} modules")


class CAClipTrainer(ExtendedTrainerMixin, DetectionTrainer):
    """CA + CLIP Trainer"""
    def setup_model(self):
        super().setup_model()
        if self.model:
            count = inject_modules(self.model, C2fWithCAClip)
            print(f"[CA+CLIP] Injected {count} modules")


class CBAMClipTrainer(ExtendedTrainerMixin, DetectionTrainer):
    """CBAM + CLIP Trainer"""
    def setup_model(self):
        super().setup_model()
        if self.model:
            count = inject_modules(self.model, C2fWithCBAMClip)
            print(f"[CBAM+CLIP] Injected {count} modules")


# ============================================================
# Metrics Functions
# ============================================================
def calculate_f1(p, r):
    if p + r == 0:
        return 0.0
    return 2 * (p * r) / (p + r)


def parse_results_csv(csv_path):
    """results.csv 파일에서 학습 히스토리 파싱"""
    train_losses = []
    val_losses = []
    val_maps = []
    val_map50s = []
    precisions = []
    recalls = []

    try:
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 컬럼명 정리 (공백 제거)
                row = {k.strip(): v for k, v in row.items()}

                # Train loss (box_loss + cls_loss + dfl_loss)
                train_box = float(row.get('train/box_loss', 0) or 0)
                train_cls = float(row.get('train/cls_loss', 0) or 0)
                train_dfl = float(row.get('train/dfl_loss', 0) or 0)
                train_losses.append(train_box + train_cls + train_dfl)

                # Val loss
                val_box = float(row.get('val/box_loss', 0) or 0)
                val_cls = float(row.get('val/cls_loss', 0) or 0)
                val_dfl = float(row.get('val/dfl_loss', 0) or 0)
                val_losses.append(val_box + val_cls + val_dfl)

                # Metrics
                val_maps.append(float(row.get('metrics/mAP50-95(B)', 0) or 0))
                val_map50s.append(float(row.get('metrics/mAP50(B)', 0) or 0))
                precisions.append(float(row.get('metrics/precision(B)', 0) or 0))
                recalls.append(float(row.get('metrics/recall(B)', 0) or 0))

    except Exception as e:
        print(f"  Warning: Could not parse {csv_path}: {e}")

    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_maps': val_maps,
        'val_map50s': val_map50s,
        'precisions': precisions,
        'recalls': recalls,
    }


def get_confusion_matrix_metrics(trainer):
    """Confusion Matrix 기반 메트릭 계산"""
    confusion_data = {
        'classes': [],
        'per_class': {},
    }

    try:
        if hasattr(trainer, 'validator') and trainer.validator:
            validator = trainer.validator

            # 클래스 이름
            if hasattr(validator, 'names'):
                confusion_data['classes'] = list(validator.names.values()) if isinstance(validator.names, dict) else validator.names

            # Confusion Matrix
            if hasattr(validator, 'confusion_matrix') and validator.confusion_matrix is not None:
                cm = validator.confusion_matrix
                if hasattr(cm, 'matrix'):
                    matrix = cm.matrix
                    n_classes = len(confusion_data['classes'])

                    for i, cls_name in enumerate(confusion_data['classes']):
                        if i < matrix.shape[0]:
                            tp = matrix[i, i] if i < matrix.shape[1] else 0
                            fp = sum(matrix[:, i]) - tp if i < matrix.shape[1] else 0
                            fn = sum(matrix[i, :]) - tp if i < matrix.shape[0] else 0
                            tn = matrix.sum() - tp - fp - fn

                            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                            f1 = calculate_f1(precision, recall)

                            confusion_data['per_class'][cls_name] = {
                                'TP': int(tp),
                                'FP': int(fp),
                                'TN': int(tn),
                                'FN': int(fn),
                                'precision': precision,
                                'recall': recall,
                                'f1': f1,
                            }
    except Exception as e:
        print(f"  Warning: Could not get confusion matrix: {e}")

    return confusion_data


# ============================================================
# Training Function
# ============================================================
def train_model(trainer_class, model_name, epochs=200, seed=42, batch=64):
    """모델 학습 및 전체 메트릭 수집"""
    print(f"\n{'#'*70}")
    print(f"#  {model_name}")
    print(f"#  Epochs: {epochs}")
    print(f"{'#'*70}\n")

    start_time = time.time()

    # GPU 메모리 정리
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    args = dict(
        model='yolov8n.pt',
        data='/data/harim/논문자료1 - 코드/yolo_dataset/data.yaml',
        epochs=epochs,
        imgsz=640,
        batch=batch,  # 배치 사이즈
        name=f'{model_name}_ep{epochs}',
        project='/data/harim/논문자료1 - 코드/runs',
        device=0 if torch.cuda.is_available() else 'cpu',
        workers=4,
        patience=100,
        save=True,
        seed=seed,
        exist_ok=True,
        verbose=True,
        plots=True,  # confusion matrix 등 생성

        # Hyperparameters
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=5,

        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
    )

    trainer = trainer_class(overrides=args)
    trainer.train()

    training_time = time.time() - start_time

    # ============================================================
    # 결과 수집
    # ============================================================
    result = {
        'model': model_name,
        'epochs': epochs,

        # 1. 기본 지표
        'precision': 0,
        'recall': 0,
        'f1': 0,
        'map50': 0,
        'map': 0,

        # 2. 평균 지표
        'avg_train_loss': 0,
        'avg_val_loss': 0,
        'final_train_loss': 0,
        'final_val_loss': 0,

        # 3. 클래스별 지표
        'classes': [],
        'per_class_metrics': {},
        'confusion_matrix': {},

        # 4. 학습 안정성 지표
        'val_map_std': 0,
        'val_loss_std': 0,
        'best_epoch': 0,
        'best_map50': 0,

        # 5. 모델 효율성
        'params': 0,
        'training_time_sec': training_time,
        'training_time_str': '',
        'params_per_map': 0,  # 파라미터 대비 성능
        'time_per_map': 0,    # 시간 대비 성능
    }

    # 파라미터 수
    if trainer.model:
        result['params'] = sum(p.numel() for p in trainer.model.parameters())

    # 기본 메트릭
    if hasattr(trainer, 'metrics') and trainer.metrics:
        m = trainer.metrics

        # metrics가 dict인 경우와 객체인 경우 모두 처리
        if isinstance(m, dict):
            # dict 타입인 경우
            result['precision'] = float(m.get('metrics/precision(B)', 0) or 0)
            result['recall'] = float(m.get('metrics/recall(B)', 0) or 0)
            result['f1'] = calculate_f1(result['precision'], result['recall'])
            result['map50'] = float(m.get('metrics/mAP50(B)', 0) or 0)
            result['map'] = float(m.get('metrics/mAP50-95(B)', 0) or 0)
        elif hasattr(m, 'box'):
            # 객체 타입인 경우
            result['precision'] = float(m.box.mp) if hasattr(m.box, 'mp') else 0
            result['recall'] = float(m.box.mr) if hasattr(m.box, 'mr') else 0
            result['f1'] = calculate_f1(result['precision'], result['recall'])
            result['map50'] = float(m.box.map50) if hasattr(m.box, 'map50') else 0
            result['map'] = float(m.box.map) if hasattr(m.box, 'map') else 0

            # 클래스별 메트릭 (객체 타입에서만 가능)
            if hasattr(m.box, 'ap_class_index') and hasattr(m.box, 'p') and hasattr(m.box, 'r'):
                try:
                    names = trainer.data.get('names', {}) if hasattr(trainer, 'data') else {}
                    for i, cls_idx in enumerate(m.box.ap_class_index):
                        cls_name = names.get(cls_idx, f'class_{cls_idx}')
                        if cls_name not in result['classes']:
                            result['classes'].append(cls_name)

                        p = float(m.box.p[i]) if i < len(m.box.p) else 0
                        r = float(m.box.r[i]) if i < len(m.box.r) else 0

                        result['per_class_metrics'][cls_name] = {
                            'precision': p,
                            'recall': r,
                            'f1': calculate_f1(p, r),
                            'ap50': float(m.box.ap50[i]) if hasattr(m.box, 'ap50') and i < len(m.box.ap50) else 0,
                            'ap': float(m.box.ap[i]) if hasattr(m.box, 'ap') and i < len(m.box.ap) else 0,
                        }
                except Exception as e:
                    print(f"  Warning: Could not get per-class metrics: {e}")

    # results.csv에서 학습 히스토리 파싱
    results_csv = Path(trainer.save_dir) / 'results.csv'
    if results_csv.exists():
        history = parse_results_csv(results_csv)

        if history['train_losses']:
            result['avg_train_loss'] = np.mean(history['train_losses'])
            result['final_train_loss'] = history['train_losses'][-1]

        if history['val_losses']:
            result['avg_val_loss'] = np.mean(history['val_losses'])
            result['final_val_loss'] = history['val_losses'][-1]
            result['val_loss_std'] = np.std(history['val_losses'])

        if history['val_maps']:
            result['val_map_std'] = np.std(history['val_maps'])
            result['best_epoch'] = int(np.argmax(history['val_maps']) + 1)
            result['best_map50'] = max(history['val_map50s']) if history['val_map50s'] else 0

    # Confusion Matrix 정보
    confusion_data = get_confusion_matrix_metrics(trainer)
    if confusion_data['per_class']:
        result['confusion_matrix'] = confusion_data['per_class']
        if not result['classes']:
            result['classes'] = confusion_data['classes']

    # 학습 시간 포맷
    hours = int(training_time // 3600)
    minutes = int((training_time % 3600) // 60)
    seconds = int(training_time % 60)
    result['training_time_str'] = f"{hours}h {minutes}m {seconds}s"

    # 효율성 지표
    if result['map'] > 0:
        result['params_per_map'] = result['params'] / result['map']
        result['time_per_map'] = training_time / result['map']

    # 결과 출력
    print(f"\n{'='*70}")
    print(f"  {model_name} Results:")
    print(f"{'='*70}")
    print(f"\n  [1. 기본 지표]")
    print(f"  Precision:    {result['precision']:.4f}")
    print(f"  Recall:       {result['recall']:.4f}")
    print(f"  F1-Score:     {result['f1']:.4f}")
    print(f"  mAP@50:       {result['map50']:.4f}")
    print(f"  mAP@50-95:    {result['map']:.4f}")

    print(f"\n  [2. 평균 지표]")
    print(f"  Avg Train Loss: {result['avg_train_loss']:.4f}")
    print(f"  Avg Val Loss:   {result['avg_val_loss']:.4f}")
    print(f"  Final Train Loss: {result['final_train_loss']:.4f}")
    print(f"  Final Val Loss:   {result['final_val_loss']:.4f}")

    print(f"\n  [3. 클래스별 지표]")
    for cls_name, cls_metrics in result['per_class_metrics'].items():
        print(f"  {cls_name}:")
        print(f"    Precision: {cls_metrics['precision']:.4f}, Recall: {cls_metrics['recall']:.4f}, F1: {cls_metrics['f1']:.4f}")

    if result['confusion_matrix']:
        print(f"\n  [Confusion Matrix]")
        for cls_name, cm_data in result['confusion_matrix'].items():
            print(f"  {cls_name}: TP={cm_data['TP']}, FP={cm_data['FP']}, TN={cm_data['TN']}, FN={cm_data['FN']}")

    print(f"\n  [4. 학습 안정성]")
    print(f"  Val mAP Std:  {result['val_map_std']:.4f}")
    print(f"  Val Loss Std: {result['val_loss_std']:.4f}")
    print(f"  Best Epoch:   {result['best_epoch']}")
    print(f"  Best mAP@50:  {result['best_map50']:.4f}")

    print(f"\n  [5. 모델 효율성]")
    print(f"  Parameters:   {result['params']:,}")
    print(f"  Training Time: {result['training_time_str']}")
    print(f"  Params/mAP:   {result['params_per_map']:,.0f}")
    print(f"  Time/mAP:     {result['time_per_map']:.2f} sec")

    print(f"{'='*70}\n")

    # 학습 후 GPU 메모리 정리
    if torch.cuda.is_available():
        del trainer
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    return result


# ============================================================
# Save Results
# ============================================================
def save_results(results, output_path):
    """결과를 txt 파일로 저장 (확장 버전)"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 120 + "\n")
        f.write(f"  YOLOv8 + Attention Module Comparison Results (Extended)\n")
        f.write(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 120 + "\n\n")

        # ============================================================
        # 1. 기본 지표 테이블
        # ============================================================
        f.write("=" * 120 + "\n")
        f.write("  1. 기본 지표 (Basic Metrics)\n")
        f.write("=" * 120 + "\n\n")

        header = f"{'Model':<15} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'mAP@50':>10} {'mAP@50-95':>12}\n"
        f.write(header)
        f.write("-" * 120 + "\n")

        for r in results:
            f.write(f"{r['model']:<15} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f} {r['map50']:>10.4f} {r['map']:>12.4f}\n")
        f.write("-" * 120 + "\n\n")

        # ============================================================
        # 2. 평균 지표 테이블
        # ============================================================
        f.write("=" * 120 + "\n")
        f.write("  2. 평균 지표 (Average Metrics)\n")
        f.write("=" * 120 + "\n\n")

        header = f"{'Model':<15} {'Avg Train Loss':>15} {'Avg Val Loss':>15} {'Final Train Loss':>18} {'Final Val Loss':>16}\n"
        f.write(header)
        f.write("-" * 120 + "\n")

        for r in results:
            f.write(f"{r['model']:<15} {r['avg_train_loss']:>15.4f} {r['avg_val_loss']:>15.4f} {r['final_train_loss']:>18.4f} {r['final_val_loss']:>16.4f}\n")
        f.write("-" * 120 + "\n\n")

        # ============================================================
        # 3. 클래스별 지표
        # ============================================================
        f.write("=" * 120 + "\n")
        f.write("  3. 클래스별 지표 (Per-Class Metrics)\n")
        f.write("=" * 120 + "\n\n")

        for r in results:
            f.write(f"  [{r['model']}]\n")
            if r['per_class_metrics']:
                for cls_name, metrics in r['per_class_metrics'].items():
                    f.write(f"    {cls_name}: Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, F1={metrics['f1']:.4f}, AP@50={metrics.get('ap50', 0):.4f}\n")
            else:
                f.write("    (No per-class data available)\n")
            f.write("\n")

        # ============================================================
        # 3.1 Confusion Matrix
        # ============================================================
        f.write("=" * 120 + "\n")
        f.write("  3.1 Confusion Matrix (TP, FP, TN, FN)\n")
        f.write("=" * 120 + "\n\n")

        for r in results:
            f.write(f"  [{r['model']}]\n")
            if r['confusion_matrix']:
                for cls_name, cm_data in r['confusion_matrix'].items():
                    f.write(f"    {cls_name}: TP={cm_data['TP']:>5}, FP={cm_data['FP']:>5}, TN={cm_data['TN']:>5}, FN={cm_data['FN']:>5}\n")
            else:
                f.write("    (No confusion matrix data available)\n")
            f.write("\n")

        # ============================================================
        # 4. 학습 안정성 지표
        # ============================================================
        f.write("=" * 120 + "\n")
        f.write("  4. 학습 안정성 지표 (Training Stability)\n")
        f.write("=" * 120 + "\n\n")

        header = f"{'Model':<15} {'Val mAP Std':>12} {'Val Loss Std':>14} {'Best Epoch':>12} {'Best mAP@50':>12}\n"
        f.write(header)
        f.write("-" * 120 + "\n")

        for r in results:
            f.write(f"{r['model']:<15} {r['val_map_std']:>12.4f} {r['val_loss_std']:>14.4f} {r['best_epoch']:>12} {r['best_map50']:>12.4f}\n")
        f.write("-" * 120 + "\n\n")

        # ============================================================
        # 5. 모델 효율성
        # ============================================================
        f.write("=" * 120 + "\n")
        f.write("  5. 모델 효율성 (Model Efficiency)\n")
        f.write("=" * 120 + "\n\n")

        header = f"{'Model':<15} {'Parameters':>15} {'Training Time':>15} {'Params/mAP':>15} {'Time/mAP (sec)':>16}\n"
        f.write(header)
        f.write("-" * 120 + "\n")

        for r in results:
            f.write(f"{r['model']:<15} {r['params']:>15,} {r['training_time_str']:>15} {r['params_per_map']:>15,.0f} {r['time_per_map']:>16.2f}\n")
        f.write("-" * 120 + "\n\n")

        # ============================================================
        # Best Results Summary
        # ============================================================
        f.write("=" * 120 + "\n")
        f.write("  Best Results Summary\n")
        f.write("=" * 120 + "\n\n")

        if results:
            best_precision = max(results, key=lambda x: x['precision'])
            best_recall = max(results, key=lambda x: x['recall'])
            best_f1 = max(results, key=lambda x: x['f1'])
            best_map50 = max(results, key=lambda x: x['map50'])
            best_map = max(results, key=lambda x: x['map'])
            best_stability = min(results, key=lambda x: x['val_map_std']) if any(r['val_map_std'] > 0 for r in results) else results[0]
            best_efficiency = min(results, key=lambda x: x['params_per_map']) if any(r['params_per_map'] > 0 for r in results) else results[0]

            f.write(f"  Best Precision:  {best_precision['model']} ({best_precision['precision']:.4f})\n")
            f.write(f"  Best Recall:     {best_recall['model']} ({best_recall['recall']:.4f})\n")
            f.write(f"  Best F1-Score:   {best_f1['model']} ({best_f1['f1']:.4f})\n")
            f.write(f"  Best mAP@50:     {best_map50['model']} ({best_map50['map50']:.4f})\n")
            f.write(f"  Best mAP@50-95:  {best_map['model']} ({best_map['map']:.4f})\n")
            f.write(f"  Best Stability:  {best_stability['model']} (Val mAP Std: {best_stability['val_map_std']:.4f})\n")
            f.write(f"  Best Efficiency: {best_efficiency['model']} (Params/mAP: {best_efficiency['params_per_map']:,.0f})\n\n")

        # ============================================================
        # Baseline Comparison
        # ============================================================
        baseline = next((r for r in results if r['model'] == 'Baseline'), None)
        if baseline:
            f.write("=" * 120 + "\n")
            f.write("  Improvement over Baseline\n")
            f.write("=" * 120 + "\n\n")

            for r in results:
                if r['model'] != 'Baseline':
                    p_diff = r['precision'] - baseline['precision']
                    r_diff = r['recall'] - baseline['recall']
                    f1_diff = r['f1'] - baseline['f1']
                    map50_diff = r['map50'] - baseline['map50']
                    map_diff = r['map'] - baseline['map']

                    f.write(f"  [{r['model']}]\n")
                    f.write(f"    Precision: {p_diff:+.4f} ({p_diff/baseline['precision']*100 if baseline['precision'] > 0 else 0:+.2f}%)\n")
                    f.write(f"    Recall:    {r_diff:+.4f} ({r_diff/baseline['recall']*100 if baseline['recall'] > 0 else 0:+.2f}%)\n")
                    f.write(f"    F1-Score:  {f1_diff:+.4f} ({f1_diff/baseline['f1']*100 if baseline['f1'] > 0 else 0:+.2f}%)\n")
                    f.write(f"    mAP@50:    {map50_diff:+.4f} ({map50_diff/baseline['map50']*100 if baseline['map50'] > 0 else 0:+.2f}%)\n")
                    f.write(f"    mAP@50-95: {map_diff:+.4f} ({map_diff/baseline['map']*100 if baseline['map'] > 0 else 0:+.2f}%)\n\n")

        f.write("\n" + "=" * 120 + "\n")

    # JSON 저장
    json_path = output_path.replace('.txt', '.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        # numpy 타입 변환
        def convert_numpy(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(v) for v in obj]
            return obj

        json.dump(convert_numpy(results), f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to:")
    print(f"  {output_path}")
    print(f"  {json_path}")


# ============================================================
# Main Function
# ============================================================
def main(epochs=200, seed=42, batch=64):
    """메인 함수"""
    print("\n" + "=" * 70)
    print("  5-Model Comparison Training (Extended Metrics)")
    print("  1. Baseline (YOLOv8n)")
    print("  2. YOLOv8n + CA")
    print("  3. YOLOv8n + CBAM")
    print("  4. YOLOv8n + CA + CLIP")
    print("  5. YOLOv8n + CBAM + CLIP")
    print(f"  Epochs: {epochs}")
    print("=" * 70 + "\n")

    # Model configurations
    models = [
        (BaselineTrainer, 'Baseline'),
        (CATrainer, 'CA'),
        (CBAMTrainer, 'CBAM'),
        (CAClipTrainer, 'CA_CLIP'),
        (CBAMClipTrainer, 'CBAM_CLIP'),
    ]

    results = []
    total_start_time = time.time()

    for trainer_class, name in models:
        try:
            result = train_model(trainer_class, name, epochs, seed, batch)
            results.append(result)
        except Exception as e:
            print(f"Error training {name}: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'model': name,
                'epochs': epochs,
                'precision': 0, 'recall': 0, 'f1': 0,
                'map50': 0, 'map': 0,
                'avg_train_loss': 0, 'avg_val_loss': 0,
                'final_train_loss': 0, 'final_val_loss': 0,
                'classes': [], 'per_class_metrics': {}, 'confusion_matrix': {},
                'val_map_std': 0, 'val_loss_std': 0, 'best_epoch': 0, 'best_map50': 0,
                'params': 0, 'training_time_sec': 0, 'training_time_str': '0h 0m 0s',
                'params_per_map': 0, 'time_per_map': 0,
                'error': str(e)
            })

    total_time = time.time() - total_start_time
    total_hours = int(total_time // 3600)
    total_minutes = int((total_time % 3600) // 60)

    # Save results
    output_path = f'/data/harim/논문자료1 - 코드/comparison_results_ep{epochs}.txt'
    save_results(results, output_path)

    # Print final comparison
    print("\n" + "=" * 120)
    print("                              FINAL COMPARISON")
    print("=" * 120)

    print(f"\n{'Model':<15} {'Params':>12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'mAP@50':>10} {'mAP@50-95':>12} {'Time':>12}")
    print("-" * 120)
    for r in results:
        print(f"{r['model']:<15} {r['params']:>12,} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f} {r['map50']:>10.4f} {r['map']:>12.4f} {r['training_time_str']:>12}")
    print("-" * 120)
    print(f"\nTotal Training Time: {total_hours}h {total_minutes}m")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch', type=int, default=64)
    args = parser.parse_args()

    main(epochs=args.epochs, seed=args.seed, batch=args.batch)
