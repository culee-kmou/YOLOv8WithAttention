"""
데이터 증강 스크립트
336장 → 1000장 이상으로 확대

증강 기법:
1. 기하학적 변환: 회전, 뒤집기, 크롭
2. 색상 변환: 밝기, 대비, 색조, 채도
3. 노이즈: 가우시안 노이즈, 블러
4. 날씨 효과: 안개, 비, 태양광
"""
import os
import cv2
import numpy as np
import albumentations as A
from pathlib import Path
import shutil
from tqdm import tqdm
import random


def read_yolo_labels(label_path):
    """YOLO 형식 라벨 읽기"""
    labels = []
    if label_path.exists():
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    labels.append([cls, x_center, y_center, width, height])
    return labels


def write_yolo_labels(label_path, labels):
    """YOLO 형식 라벨 저장"""
    with open(label_path, 'w') as f:
        for label in labels:
            cls, x_center, y_center, width, height = label
            f.write(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def yolo_to_albumentations(labels, img_width, img_height):
    """YOLO 형식을 Albumentations 형식으로 변환"""
    bboxes = []
    class_labels = []

    for label in labels:
        cls, x_center, y_center, width, height = label

        # YOLO (center, width, height) → Albumentations (x_min, y_min, x_max, y_max) normalized
        x_min = x_center - width / 2
        y_min = y_center - height / 2
        x_max = x_center + width / 2
        y_max = y_center + height / 2

        # 경계 체크
        x_min = max(0, min(1, x_min))
        y_min = max(0, min(1, y_min))
        x_max = max(0, min(1, x_max))
        y_max = max(0, min(1, y_max))

        if x_max > x_min and y_max > y_min:
            bboxes.append([x_min, y_min, x_max, y_max])
            class_labels.append(cls)

    return bboxes, class_labels


def albumentations_to_yolo(bboxes, class_labels):
    """Albumentations 형식을 YOLO 형식으로 변환"""
    labels = []

    for bbox, cls in zip(bboxes, class_labels):
        x_min, y_min, x_max, y_max = bbox

        # Albumentations → YOLO
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        width = x_max - x_min
        height = y_max - y_min

        # 유효한 박스만 저장
        if width > 0.001 and height > 0.001:
            labels.append([cls, x_center, y_center, width, height])

    return labels


def get_augmentation_pipeline(aug_type='standard'):
    """증강 파이프라인 생성"""

    if aug_type == 'geometric':
        # 기하학적 변환
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_REFLECT),
            A.RandomScale(scale_limit=0.2, p=0.5),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))

    elif aug_type == 'color':
        # 색상 변환
        return A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.CLAHE(clip_limit=4.0, p=0.3),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))

    elif aug_type == 'noise':
        # 노이즈 및 블러
        return A.Compose([
            A.GaussNoise(var_limit=(10, 50), p=0.5),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.MotionBlur(blur_limit=7, p=0.3),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))

    elif aug_type == 'weather':
        # 날씨 효과
        return A.Compose([
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.3),
            A.RandomRain(slant_lower=-10, slant_upper=10, drop_length=20, drop_width=1, p=0.2),
            A.RandomSunFlare(src_radius=100, p=0.2),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))

    elif aug_type == 'strong':
        # 강한 증강 (복합)
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=20, p=0.5, border_mode=cv2.BORDER_REFLECT),
            A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.7),
            A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=30, p=0.5),
            A.OneOf([
                A.GaussNoise(var_limit=(10, 50), p=1),
                A.GaussianBlur(blur_limit=(3, 7), p=1),
                A.MotionBlur(blur_limit=7, p=1),
            ], p=0.3),
            A.OneOf([
                A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=1),
                A.RandomRain(slant_lower=-10, slant_upper=10, p=1),
            ], p=0.2),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))

    else:  # standard
        # 표준 증강
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.4),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))


def augment_dataset(
    src_images_dir,
    src_labels_dir,
    dst_images_dir,
    dst_labels_dir,
    augmentations_per_image=3,
    target_total=1000
):
    """데이터셋 증강"""

    src_images_dir = Path(src_images_dir)
    src_labels_dir = Path(src_labels_dir)
    dst_images_dir = Path(dst_images_dir)
    dst_labels_dir = Path(dst_labels_dir)

    # 출력 디렉토리 생성
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_labels_dir.mkdir(parents=True, exist_ok=True)

    # 이미지 파일 목록
    image_files = list(src_images_dir.glob('*.png')) + list(src_images_dir.glob('*.jpg')) + list(src_images_dir.glob('*.jpeg'))
    print(f"Found {len(image_files)} original images")

    # 증강 파이프라인들
    aug_types = ['geometric', 'color', 'noise', 'weather', 'strong', 'standard']

    # 원본 복사 및 증강
    total_generated = 0
    aug_count = 0

    # 1. 원본 이미지 먼저 복사
    print("\n[1/2] Copying original images...")
    for img_path in tqdm(image_files, desc="Copying originals"):
        # 이미지 복사
        dst_img_path = dst_images_dir / img_path.name
        shutil.copy(img_path, dst_img_path)

        # 라벨 복사
        label_name = img_path.stem + '.txt'
        src_label_path = src_labels_dir / label_name
        dst_label_path = dst_labels_dir / label_name
        if src_label_path.exists():
            shutil.copy(src_label_path, dst_label_path)

        total_generated += 1

    print(f"Copied {total_generated} original images")

    # 2. 증강 이미지 생성
    print(f"\n[2/2] Generating augmented images (target: {target_total})...")

    # 목표 수량에 도달할 때까지 증강
    while total_generated < target_total:
        # 무작위로 이미지 선택
        img_path = random.choice(image_files)

        # 이미지 읽기
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # 라벨 읽기
        label_name = img_path.stem + '.txt'
        src_label_path = src_labels_dir / label_name
        labels = read_yolo_labels(src_label_path)

        if not labels:
            continue

        # YOLO → Albumentations bbox 형식
        bboxes = []
        class_labels = []
        for label in labels:
            cls, x_center, y_center, width, height = label
            bboxes.append([x_center, y_center, width, height])
            class_labels.append(cls)

        # 무작위 증강 타입 선택
        aug_type = random.choice(aug_types)
        transform = get_augmentation_pipeline(aug_type)

        try:
            # 증강 적용
            transformed = transform(
                image=img,
                bboxes=bboxes,
                class_labels=class_labels
            )

            aug_img = transformed['image']
            aug_bboxes = transformed['bboxes']
            aug_class_labels = transformed['class_labels']

            # 유효한 박스가 있을 때만 저장
            if len(aug_bboxes) > 0:
                aug_count += 1

                # 파일명 생성
                aug_name = f"{img_path.stem}_aug{aug_count:04d}"
                dst_img_path = dst_images_dir / f"{aug_name}.jpg"
                dst_label_path = dst_labels_dir / f"{aug_name}.txt"

                # 이미지 저장 (JPG로 저장하여 용량 절약)
                aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(dst_img_path), aug_img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

                # 라벨 저장
                new_labels = []
                for bbox, cls in zip(aug_bboxes, aug_class_labels):
                    x_center, y_center, width, height = bbox
                    new_labels.append([cls, x_center, y_center, width, height])
                write_yolo_labels(dst_label_path, new_labels)

                total_generated += 1

                if total_generated % 100 == 0:
                    print(f"  Generated: {total_generated}/{target_total}")

        except Exception as e:
            continue

    print(f"\nAugmentation complete!")
    print(f"  Original images: {len(image_files)}")
    print(f"  Augmented images: {aug_count}")
    print(f"  Total images: {total_generated}")

    return total_generated


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Data Augmentation for YOLO')
    parser.add_argument('--target', type=int, default=1500, help='Target total images')
    parser.add_argument('--output', type=str, default='/data/harim/detect/yolo_dataset_augmented', help='Output directory')
    args = parser.parse_args()

    # 경로 설정
    src_base = Path('/data/harim/detect/yolo_dataset')
    dst_base = Path(args.output)

    print("=" * 60)
    print("  Data Augmentation for Ship Detection")
    print(f"  Target: {args.target} images")
    print(f"  Output: {dst_base}")
    print("=" * 60)

    # Train 데이터 증강
    print("\n[Train Data Augmentation]")
    train_count = augment_dataset(
        src_images_dir=src_base / 'images/train',
        src_labels_dir=src_base / 'labels/train',
        dst_images_dir=dst_base / 'images/train',
        dst_labels_dir=dst_base / 'labels/train',
        target_total=args.target
    )

    # Val 데이터는 원본 그대로 복사
    print("\n[Val Data - Copying originals only]")
    val_src_images = src_base / 'images/val'
    val_src_labels = src_base / 'labels/val'
    val_dst_images = dst_base / 'images/val'
    val_dst_labels = dst_base / 'labels/val'

    val_dst_images.mkdir(parents=True, exist_ok=True)
    val_dst_labels.mkdir(parents=True, exist_ok=True)

    val_count = 0
    for img_path in val_src_images.glob('*'):
        if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
            shutil.copy(img_path, val_dst_images / img_path.name)
            label_path = val_src_labels / (img_path.stem + '.txt')
            if label_path.exists():
                shutil.copy(label_path, val_dst_labels / label_path.name)
            val_count += 1

    print(f"Copied {val_count} validation images")

    # data.yaml 생성
    data_yaml = dst_base / 'data.yaml'
    with open(data_yaml, 'w') as f:
        f.write(f"path: {dst_base}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("\n")
        f.write("nc: 2\n")
        f.write("names:\n")
        f.write("  0: fishingboat\n")
        f.write("  1: ship\n")

    print(f"\nCreated data.yaml at {data_yaml}")

    # 최종 통계
    print("\n" + "=" * 60)
    print("  Final Statistics")
    print("=" * 60)
    print(f"  Train images: {train_count}")
    print(f"  Val images: {val_count}")
    print(f"  Total: {train_count + val_count}")
    print(f"  Output: {dst_base}")
    print("=" * 60)


if __name__ == "__main__":
    main()
