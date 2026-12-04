# 🎯 AI Vision – Object Detection

![Python](https://img.shields.io/badge/Python-3.12+-blue)
![YOLO11](https://img.shields.io/badge/YOLO-11-green)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b)
![License](https://img.shields.io/badge/License-MIT-yellow)

An AI-powered computer vision application built with **YOLO11**, **OpenCV**, and **Streamlit** for detecting objects in images, camera snapshots, videos, and real-time webcam streams.

The project combines a modern web interface with a native OpenCV application, demonstrating practical computer vision workflows and real-time object detection.

---

## 🚀 Features

### 🖼 Image Detection

- Upload JPG, JPEG, or PNG images
- Detect multiple objects
- Display bounding boxes and confidence scores
- Download processed images

### 📷 Camera Snapshot

- Capture photos directly from the browser
- Natural mirrored camera preview
- Automatic object detection
- Download processed snapshots

### 🎥 Video Detection

- Upload MP4, MOV, or AVI videos
- Frame-by-frame object detection
- Processing progress indicator
- Download processed videos

### 🎥 Real-Time Webcam (OpenCV)

- Live object detection
- FPS counter
- Object counter
- Average confidence
- Screenshot capture
- Video recording
- Adjustable confidence threshold

---

# 🛠 Technologies

- Python
- YOLO11 (Ultralytics)
- OpenCV
- Streamlit
- NumPy
- Pillow
- FFmpeg

---

# 📂 Project Structure

```text
real-time-object-detection/
│
├── app.py                     # Streamlit application
├── opencv_app.py              # OpenCV desktop application
├── webcam.py
├── detector.py
├── video_processor.py
├── utils.py
├── config.py
├── requirements.txt
├── README.md
│
├── models/
│
├── images/
├── outputs/
├── videos/
└── .gitignore
```

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/todorgojkovic/real-time-object-detection.git

cd real-time-object-detection
```

Create a virtual environment

### macOS / Linux

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Windows

```bash
python -m venv .venv

.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Install FFmpeg

### macOS

```bash
brew install ffmpeg
```

### Ubuntu

```bash
sudo apt install ffmpeg
```

### Windows

Download FFmpeg from:

https://ffmpeg.org/download.html

and add it to your system PATH.

---

# ▶ Running the Application

## Streamlit Interface

```bash
streamlit run app.py
```

Open your browser:

```
http://localhost:8501
```

---

## OpenCV Webcam Version

```bash
python opencv_app.py
```

---

# ⌨ Webcam Controls

| Key   | Action                       |
| ----- | ---------------------------- |
| **Q** | Quit application             |
| **S** | Save screenshot              |
| **R** | Start / Stop video recording |

---

# 📋 Detection Modes

### Image Upload

Upload an image and instantly detect objects.

### Camera Snapshot

Capture an image directly from your browser and perform object detection.

### Video Upload

Upload a prerecorded video and process every frame using YOLO11.

### Real-Time Webcam

Native OpenCV implementation for real-time object detection.

---

# 📊 Detection Information

The application provides:

- Bounding boxes
- Class labels
- Confidence scores
- Object counter
- Unique class counter
- Average confidence
- Detection summary

---

# 🧠 Model

This project uses the lightweight **YOLO11n** model from Ultralytics.

### Advantages

- Fast inference
- Low memory usage
- Real-time performance
- Excellent for edge devices

### Limitations

- Lower accuracy than larger YOLO models
- Small or partially occluded objects may occasionally be missed

---

# 💡 Future Improvements

- YOLO11 model selection (Nano / Small / Medium)
- Live browser webcam streaming
- Object tracking
- Custom-trained models
- Docker support
- Cloud deployment
- REST API
- Batch image processing

---

# 📦 Requirements

Python packages

- ultralytics
- opencv-python
- streamlit
- numpy
- Pillow

System dependency

- FFmpeg

---

# 👨‍💻 Author

**Todor Gojkovic**

GitHub

https://github.com/todorgojkovic

---

# 📄 License

This project is licensed under the MIT License.
