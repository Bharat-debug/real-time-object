import time
import cv2

from collections import Counter
from pathlib import Path
from datetime import datetime

def create_video_writer(
        frame,
        output_directory: Path,
        fps: float = 20.0,
):
    output_directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_directory / f"detection_{timestamp}.mp4"

    height, width = frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError("Video writer could not be opened.")

    return writer, output_path

def save_frame(frame, output_directory: Path) -> Path:
    output_directory.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = output_directory / f"detection_{timestamp}.png"

    cv2.imwrite(str(filename), frame)

    return filename

def get_detected_class_names(result) -> list[str]:
    class_names = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        class_names.append(class_name)

    return class_names

def get_average_confidence(result) -> float:
    confidences = [
        float(box.conf[0])
        for box in result.boxes
    ]

    if not confidences:
        return 0.0

    return sum(confidences) / len(confidences)

def format_class_summary(class_names: list[str]) -> str:
    counts = Counter(class_names)

    return ", ".join(
        f"{name}: {count}"
        for name, count in counts.items()
    )

class FPSCounter:
    def __init__(self) -> None:
        self.previous_time = time.time()

    def calculate(self) -> float:
        current_time = time.time()
        elapsed_time = current_time - self.previous_time
        self.previous_time = current_time

        if elapsed_time == 0:
            return 0.0

        return 1 / elapsed_time