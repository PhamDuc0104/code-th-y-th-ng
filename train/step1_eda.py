import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import os
import random
 
# ============================================================
# CẤU HÌNH - chỉnh đường dẫn cho đúng với máy bạn
# ============================================================
TRAIN_DIR = r"G:\all download\thầy thường\train"
IMAGE_DIR = os.path.join(TRAIN_DIR, "images")
LABELS_PATH = os.path.join(TRAIN_DIR, "labels.npy")
 
# 8 class của dataset
CLASS_NAMES = [
    "auto",           # 0
    "bus",            # 1
    "car",            # 2
    "light_motor_vehicle",  # 3
    "motorcycle",     # 4
    "multi-axle",     # 5
    "tractor",        # 6
    "truck",          # 7
]
 
# Màu cho từng class khi vẽ bounding box
COLORS = [
    "#e74c3c", "#3498db", "#2ecc71", "#f39c12",
    "#9b59b6", "#1abc9c", "#e67e22", "#34495e"
]
 
# ============================================================
# LOAD DỮ LIỆU
# ============================================================
print("=" * 50)
print("VEHICLE DETECTION - EDA")
print("=" * 50)
 
labels = np.load(LABELS_PATH, allow_pickle=True)
image_files = sorted(os.listdir(IMAGE_DIR))
 
print(f"Tổng số ảnh:          {len(image_files)}")
print(f"Tổng số label arrays: {len(labels)}")
 
# ============================================================
# ĐẾM SỐ LƯỢNG TỪNG CLASS
# ============================================================
class_counts = {i: 0 for i in range(8)}
 
for label_array in labels:
    if label_array is None or len(label_array) == 0:
        continue
    for box in label_array:
        class_id = int(box[0])
        class_counts[class_id] += 1
 
total_objects = sum(class_counts.values())
print(f"\nTổng số object:       {total_objects}")
print("\nSố lượng từng class:")
for i, name in enumerate(CLASS_NAMES):
    print(f"  [{i}] {name:<25} {class_counts[i]:>5} objects")
 
# ============================================================
# BIỂU ĐỒ 1: Phân phối class (Bar chart)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Vehicle Detection Dataset - EDA", fontsize=14, fontweight="bold")
 
counts = [class_counts[i] for i in range(8)]
bars = axes[0].bar(CLASS_NAMES, counts, color=COLORS, edgecolor="white", linewidth=0.8)
axes[0].set_title("Số lượng object theo class")
axes[0].set_xlabel("Class")
axes[0].set_ylabel("Số lượng")
axes[0].tick_params(axis="x", rotation=30)
for bar, count in zip(bars, counts):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                 str(count), ha="center", va="bottom", fontsize=9)
 
# BIỂU ĐỒ 2: Pie chart tỉ lệ %
axes[1].pie(counts, labels=CLASS_NAMES, colors=COLORS,
            autopct="%1.1f%%", startangle=140,
            wedgeprops={"edgecolor": "white", "linewidth": 0.8})
axes[1].set_title("Tỉ lệ phần trăm từng class")
 
plt.tight_layout()
plt.savefig("eda_class_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n[✓] Đã lưu: eda_class_distribution.png")
 
# ============================================================
# BIỂU ĐỒ 2: Số object trên mỗi ảnh
# ============================================================
objects_per_image = [len(label_array) for label_array in labels if label_array is not None]
 
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
fig.suptitle("Phân tích số object trên mỗi ảnh", fontsize=13, fontweight="bold")
 
axes[0].hist(objects_per_image, bins=30, color="#3498db", edgecolor="white")
axes[0].set_title("Histogram - Số object / ảnh")
axes[0].set_xlabel("Số object")
axes[0].set_ylabel("Số ảnh")
 
axes[1].boxplot(objects_per_image, vert=True, patch_artist=True,
                boxprops=dict(facecolor="#3498db", alpha=0.7))
axes[1].set_title("Boxplot - Số object / ảnh")
axes[1].set_ylabel("Số object")
 
print(f"\nThống kê số object / ảnh:")
print(f"  Min:    {min(objects_per_image)}")
print(f"  Max:    {max(objects_per_image)}")
print(f"  Trung bình: {np.mean(objects_per_image):.2f}")
print(f"  Median: {np.median(objects_per_image):.0f}")
 
plt.tight_layout()
plt.savefig("eda_objects_per_image.png", dpi=150, bbox_inches="tight")
plt.show()
print("[✓] Đã lưu: eda_objects_per_image.png")
 
# ============================================================
# BIỂU ĐỒ 3: Visualize 6 ảnh mẫu với bounding box
# ============================================================
def draw_boxes(ax, image_path, label_array):
    """Vẽ bounding box lên ảnh"""
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    ax.imshow(img)
    ax.axis("off")
 
    if label_array is None or len(label_array) == 0:
        return
 
    for box in label_array:
        class_id = int(box[0])
        x_c, y_c, w, h = box[1], box[2], box[3], box[4]
 
        # Chuyển từ YOLO format → pixel coordinates
        x1 = (x_c - w / 2) * W
        y1 = (y_c - h / 2) * H
        bw = w * W
        bh = h * H
 
        color = COLORS[class_id % len(COLORS)]
        rect = patches.Rectangle((x1, y1), bw, bh,
                                  linewidth=2, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        ax.text(x1, y1 - 4, CLASS_NAMES[class_id],
                color="white", fontsize=7, fontweight="bold",
                bbox=dict(facecolor=color, alpha=0.8, pad=1, edgecolor="none"))
 
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Ảnh mẫu với Bounding Box", fontsize=14, fontweight="bold")
axes = axes.flatten()
 
# Chọn 6 ảnh ngẫu nhiên
random.seed(42)
sample_indices = random.sample(range(len(image_files)), 6)
 
for i, idx in enumerate(sample_indices):
    img_path = os.path.join(IMAGE_DIR, image_files[idx])
    draw_boxes(axes[i], img_path, labels[idx])
    axes[i].set_title(f"Ảnh #{idx}", fontsize=9)
 
plt.tight_layout()
plt.savefig("eda_sample_images.png", dpi=150, bbox_inches="tight")
plt.show()
print("[✓] Đã lưu: eda_sample_images.png")
 
print("\n" + "=" * 50)
print("EDA hoàn thành! Kiểm tra 3 file PNG đã lưu.")
print("=" * 50)