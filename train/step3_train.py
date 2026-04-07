"""
BƯỚC 3: Train YOLOv8
- Dùng YOLOv8n (nano) - nhẹ, train nhanh, phù hợp báo cáo
- Có thể đổi sang yolov8s nếu muốn accuracy cao hơn
"""

from ultralytics import YOLO
import torch

# ============================================================
# KIỂM TRA GPU
# ============================================================
print("=" * 50)
print("TRAIN YOLOv8 - Vehicle Detection")
print("=" * 50)

if torch.cuda.is_available():
    print(f"[✓] GPU: {torch.cuda.get_device_name(0)}")
    DEVICE = 0
else:
    print("[!] Không tìm thấy GPU, dùng CPU (sẽ chậm hơn)")
    DEVICE = "cpu"

# ============================================================
# CẤU HÌNH TRAIN - chỉnh đường dẫn data.yaml
# ============================================================
DATA_YAML  = r"G:\all download\thầy thường\dataset_yolo\data.yaml"
EPOCHS     = 30
IMG_SIZE   = 640
BATCH_SIZE = 16
MODEL      = "yolov8n.pt"

print(f"\nModel:      {MODEL}")
print(f"Epochs:     {EPOCHS}")
print(f"Image size: {IMG_SIZE}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Device:     {'GPU' if DEVICE == 0 else 'CPU'}")
print("\nBắt đầu train...\n")

# ============================================================
# FIX LỖI WINDOWS - phải có if __name__ == '__main__'
# ============================================================
if __name__ == '__main__':
    model = YOLO(MODEL)

    results = model.train(
        data     = DATA_YAML,
        epochs   = EPOCHS,
        imgsz    = IMG_SIZE,
        batch    = BATCH_SIZE,
        device   = DEVICE,
        name     = "vehicle_detection",
        patience = 10,
        save     = True,
        plots    = True,
        verbose  = True,
    )

    print("\n" + "=" * 50)
    print("TRAIN XONG!")
    print(f"Kết quả lưu tại: runs/detect/vehicle_detection/")
    print("  ├── weights/best.pt     ← model tốt nhất")
    print("  ├── weights/last.pt     ← model cuối cùng")
    print("  └── results.png         ← biểu đồ loss & metrics")
    print("=" * 50)