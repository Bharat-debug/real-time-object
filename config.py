from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = "yolo11n.pt"
TEST_IMAGE_PATH = BASE_DIR / "images" / "test.jpg"

CONFIDENCE = 0.25
IMAGE_SIZE = 640

ALLOWED_CLASSES = [
    "person",
    "cell phone",
    "laptop",
    "bottle",
    "cup",
]

OUTPUTS_DIR = BASE_DIR / "outputs"
VIDEO_OUTPUTS_DIR = BASE_DIR / "videos"