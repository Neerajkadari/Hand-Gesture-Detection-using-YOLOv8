🖐️ Hand Gesture Recognition using YOLOv8

A real-time hand gesture recognition system built using YOLOv8 classification, OpenCV, and Gradio, capable of detecting predefined hand gestures from a live webcam feed with a clean and professional web interface.

This project focuses on end-to-end deployment, combining deep learning inference with an interactive UI, making it suitable for demos, portfolios, and real-world applications.

🚀 Project Overview

The system captures live video from a webcam, processes each frame using a trained YOLOv8 classification model, and predicts the corresponding hand gesture in real time.

To improve usability and clarity:

The detected gesture is displayed directly on the camera feed using a decorative overlay.

The same prediction is also shown as text output.

Supported gestures are clearly listed beside the camera feed, guiding users to test the model correctly.

This project demonstrates how a computer vision model can be taken from training to deployment with a user-focused design.

✋ Supported Gestures

The model is trained to recognize the following hand gestures:

fist

call

palm

mute

rock

dislike

peace

ok

like

stop

three

🧠 Key Features

Real-time webcam-based gesture recognition

YOLOv8 classification model for fast inference

Decorative on-frame gesture overlay

Clean, professional Gradio web UI

Guided interface with supported gesture list

Version-safe deployment (works across Gradio versions)

🛠️ Tech Stack

Python

YOLOv8 (Ultralytics)

OpenCV

Gradio

PyTorch

🖥️ How It Works (High Level)

Webcam captures live frames

Frames are preprocessed using OpenCV

YOLOv8 model performs gesture classification

Top predicted gesture is selected

Gesture label is drawn on the camera feed

Prediction is displayed in the UI

🎯 Use Cases

Human–Computer Interaction (HCI)

Touchless control systems

Gesture-based automation

Computer vision demos

AI/ML portfolios and interviews

📌 Future Improvements

Prediction smoothing to reduce flickering

Gesture confidence thresholding

Gesture icons or visual indicators

Mobile-optimized UI
