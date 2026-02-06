import cv2
import gradio as gr
from ultralytics import YOLO

# =====================================================
# LOAD TRAINED MODEL
# =====================================================
MODEL_PATH = "C:\\Users\\neera\\YOLO\\runs\\classify\\gesture_yolo_cls\\weights\\best.pt"
model = YOLO(MODEL_PATH)

print("✅ Model loaded successfully")

# =====================================================
# SUPPORTED GESTURES (LOCKED)
# =====================================================
SUPPORTED_GESTURES = [
    "fist",
    "call",
    "palm",
    "mute",
    "rock",
    "dislike",
    "peace",
    "ok",
    "like",
    "stop",
    "three"
]

# =====================================================
# PREDICTION FUNCTION
# =====================================================
def predict_gesture(frame):
    if frame is None:
        return "Waiting for camera..."

    # Convert RGB (Gradio) → BGR (OpenCV / YOLO)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    results = model(frame, verbose=False)
    probs = results[0].probs
    class_id = probs.top1
    label = model.names[class_id]

    return label

# =====================================================
# PROFESSIONAL GRADIO UI
# =====================================================
with gr.Blocks(theme=gr.themes.Soft()) as demo:

    # ---------------- HEADER ----------------
    gr.Markdown(
        """
        # 🖐️ Hand Gesture Recognition  
        **YOLOv8 Classification – Live Camera Demo**

        Show one supported hand gesture clearly inside the camera frame.
        """
    )

    # ---------------- CAMERA + GESTURES ----------------
    with gr.Row(equal_height=True):

        # CAMERA COLUMN
        with gr.Column(scale=2):
            gr.Markdown("### 📷 Live Camera")
            camera = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="Webcam Input"
            )

        # GESTURE LIST COLUMN
        with gr.Column(scale=1):
            gr.Markdown("### 👉 Supported Gestures")
            gr.Markdown(
                """
                • **fist**  
                • **call**  
                • **palm**  
                • **mute**  
                • **rock**  
                • **dislike**  
                • **peace**  
                • **ok**  
                • **like**  
                • **stop**  
                • **three**
                """
            )

    # ---------------- OUTPUT ----------------
    gr.Markdown("### ✅ Detected Gesture")
    output = gr.Textbox(
        placeholder="Waiting for gesture...",
        interactive=False
    )

    # ---------------- LIVE STREAM ----------------
    camera.stream(
        fn=predict_gesture,
        inputs=camera,
        outputs=output
    )

# =====================================================
# LAUNCH APP
# =====================================================
demo.launch()
