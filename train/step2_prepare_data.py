"""
BƯỚC 2: Chuẩn bị data cho YOLOv8
- Convert labels.npy → file .txt (YOLO format)
- Chia train/val (80/20)
- Tạo file data.yaml
"""

import numpy as np
import os
import shutil
import random
from pathlib import Path

# ============================================================
# CẤU HÌNH - chỉnh đường dẫn cho đúng với máy bạn
# ============================================================
TRAIN_DIR    = r"G:\all download\thầy thường\train"
IMAGE_DIR    = os.path.join(TRAIN_DIR, "images")
LABELS_PATH  = os.path.join(TRAIN_DIR, "labels.npy")

# Thư mục output sau khi xử lý (tạo cạnh thư mục train)
OUTPUT_DIR   = r"G:\all download\thầy thường\dataset_yolo"

CLASS_NAMES  = [
    "auto", "bus", "car", "light_motor_vehicle",
    "motorcycle", "multi-axle", "tractor", "truck"
]

VAL_RATIO    = 0.2   # 20% dùng để validate
RANDOM_SEED  = 42

# ============================================================
# TẠO CẤU TRÚC THƯ MỤC
# ============================================================
print("=" * 50)
print("CHUẨN BỊ DATA CHO YOLOv8")
print("=" * 50)

for split in ["train", "val"]:
    Path(os.path.join(OUTPUT_DIR, "images", split)).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(OUTPUT_DIR, "labels", split)).mkdir(parents=True, exist_ok=True)

print(f"[✓] Đã tạo cấu trúc thư mục tại: {OUTPUT_DIR}")

# ============================================================
# LOAD DATA
# ============================================================
labels      = np.load(LABELS_PATH, allow_pickle=True)
image_files = sorted(os.listdir(IMAGE_DIR))
image_files = image_files[:len(labels)]


print(f"[✓] Đã load {len(labels)} labels và {len(image_files)} ảnh")

# ============================================================
# CHIA TRAIN / VAL
# ============================================================
random.seed(RANDOM_SEED)
indices = list(range(len(image_files)))
random.shuffle(indices)

val_size    = int(len(indices) * VAL_RATIO)
val_idx     = set(indices[:val_size])
train_idx   = set(indices[val_size:])

print(f"[✓] Train: {len(train_idx)} ảnh | Val: {len(val_idx)} ảnh")

# ============================================================
# COPY ẢNH + GHI FILE .TXT LABEL
# ============================================================
print("\nĐang xử lý... (có thể mất vài phút)")

skipped = 0
for i, img_name in enumerate(image_files):
    split    = "val" if i in val_idx else "train"
    src_img  = os.path.join(IMAGE_DIR, img_name)
    dst_img  = os.path.join(OUTPUT_DIR, "images", split, img_name)

    # Copy ảnh
    shutil.copy2(src_img, dst_img)

    # Ghi file label .txt
    label_array = labels[i]
    stem        = Path(img_name).stem          # tên file không đuôi
    label_path  = os.path.join(OUTPUT_DIR, "labels", split, stem + ".txt")

    if label_array is None or len(label_array) == 0:
        skipped += 1
        # Tạo file rỗng (YOLO vẫn cần file label tồn tại)
        open(label_path, "w").close()
        continue

    with open(label_path, "w") as f:
        for box in label_array:
            class_id       = int(box[0])
            x_c, y_c, w, h = box[1], box[2], box[3], box[4]
            # Format YOLO: class_id x_center y_center width height
            f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")

    # In tiến độ mỗi 1000 ảnh
    if (i + 1) % 1000 == 0:
        print(f"  Đã xử lý {i + 1}/{len(image_files)} ảnh...")

print(f"\n[✓] Hoàn thành! ({skipped} ảnh không có label)")

# ============================================================
# TẠO FILE data.yaml (YOLOv8 cần file này để train)
# ============================================================
yaml_content = f"""# Vehicle Detection Dataset
path: {OUTPUT_DIR.replace(chr(92), "/")}
train: images/train
val: images/val

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""

yaml_path = os.path.join(OUTPUT_DIR, "data.yaml")
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(yaml_content)
    
print(f"[✓] Đã tạo file: {yaml_path}")

# ============================================================
# KIỂM TRA KẾT QUẢ
# ============================================================
print("\n" + "=" * 50)
print("KẾT QUẢ:")
for split in ["train", "val"]:
    n_img = len(os.listdir(os.path.join(OUTPUT_DIR, "images", split)))
    n_lbl = len(os.listdir(os.path.join(OUTPUT_DIR, "labels", split)))
    print(f"  {split}: {n_img} ảnh, {n_lbl} labels")

print(f"\nCấu trúc thư mục output:")
print(f"  {OUTPUT_DIR}/")
print(f"  ├── images/train/  ← ảnh train")
print(f"  ├── images/val/    ← ảnh validate")
print(f"  ├── labels/train/  ← label .txt train")
print(f"  ├── labels/val/    ← label .txt validate")
print(f"  └── data.yaml      ← config cho YOLOv8")
print("=" * 50)
print("Xong! Chạy step3_train.py để bắt đầu train.")
