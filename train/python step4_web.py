import gradio as gr
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import numpy as np
 
# ============================================================
# CẤU HÌNH
# ============================================================
MODEL_PATH = r"G:\all download\thầy thường\train\runs\detect\vehicle_detection\weights\best.pt"
 
CLASS_NAMES = [
    "auto", "bus", "car", "light_motor_vehicle",
    "motorcycle", "multi-axle", "tractor", "truck"
]
 
COLORS = [
    (231, 76,  60),   # auto       - đỏ
    (52,  152, 219),  # bus        - xanh dương
    (46,  204, 113),  # car        - xanh lá
    (243, 156, 18),   # light_motor- cam
    (155, 89,  182),  # motorcycle - tím
    (26,  188, 156),  # multi-axle - xanh ngọc
    (230, 126, 34),   # tractor    - cam đậm
    (52,  73,  94),   # truck      - xám
]
 
# Load model 1 lần duy nhất khi khởi động
print("Đang load model...")
model = YOLO(MODEL_PATH)
print("Load model xong! Đang khởi động giao diện...")
 
# ============================================================
# HÀM DETECT
# ============================================================
def detect_vehicles(image, confidence):
    """
    Nhận ảnh từ giao diện web → detect → trả về ảnh kết quả + text
    """
    if image is None:
        return None, "Chưa có ảnh!"
 
    # Chạy model
    results = model(image, conf=confidence / 100)
    result  = results[0]
    boxes   = result.boxes
 
    # Vẽ bounding box lên ảnh
    img_draw = image.copy()
    draw     = ImageDraw.Draw(img_draw)
 
    if len(boxes) == 0:
        text = "Không phát hiện phương tiện nào!\nThử giảm ngưỡng tin cậy xuống."
        return img_draw, text
 
    # Đếm từng loại xe
    counts = {}
    for box in boxes:
        class_id   = int(box.cls[0])
        confidence_score = float(box.conf[0])
        x1, y1, x2, y2  = box.xyxy[0].tolist()
 
        name  = CLASS_NAMES[class_id]
        color = COLORS[class_id]
 
        # Vẽ khung
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
 
        # Vẽ nhãn
        label = f"{name} {confidence_score:.0%}"
        draw.rectangle([x1, y1 - 22, x1 + len(label) * 8, y1], fill=color)
        draw.text((x1 + 3, y1 - 20), label, fill="white")
 
        counts[name] = counts.get(name, 0) + 1
 
    # Tạo text kết quả
    total = sum(counts.values())
    lines = [f"Tổng cộng: {total} phương tiện\n"]
    for name, count in sorted(counts.items(), key=lambda x: -x[1]):
        lines.append(f"  • {name}: {count} chiếc")
 
    return img_draw, "\n".join(lines)
 
# ============================================================
# GIAO DIỆN WEB
# ============================================================
with gr.Blocks(title="Vehicle Detection") as app:
 
    gr.Markdown("# 🚗 Vehicle Detection")
    gr.Markdown("Upload ảnh xe bất kỳ → model tự nhận diện loại xe")
 
    with gr.Row():
        # Cột trái - input
        with gr.Column():
            input_image = gr.Image(
                type="pil",
                label="Upload ảnh xe"
            )
            confidence_slider = gr.Slider(
                minimum=10,
                maximum=90,
                value=50,
                step=5,
                label="Ngưỡng tin cậy (%)"
            )
            detect_btn = gr.Button("🔍 Detect", variant="primary")
 
        # Cột phải - output
        with gr.Column():
            output_image = gr.Image(label="Kết quả detect")
            output_text  = gr.Textbox(label="Chi tiết", lines=8)
 
    # Kết nối nút với hàm detect
    detect_btn.click(
        fn=detect_vehicles,
        inputs=[input_image, confidence_slider],
        outputs=[output_image, output_text]
    )
 
    gr.Markdown("---")
    gr.Markdown("**8 loại xe:** auto | bus | car | light_motor_vehicle | motorcycle | multi-axle | tractor | truck")
 
# Chạy app
app.launch()