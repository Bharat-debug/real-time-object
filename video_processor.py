from pathlib import Path
from typing import Callable
import subprocess

import cv2

from detector import ObjectDetector


def process_video(
    input_path: Path,
    output_path: Path,
    detector: ObjectDetector,
    confidence: float,
    progress_callback: Callable[[float], None] | None = None,
) -> Path:
    capture = cv2.VideoCapture(str(input_path))

    if not capture.isOpened():
        raise RuntimeError("Could not open the input video.")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 20.0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_output_path = output_path.with_name(
        f"{output_path.stem}_temporary.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(temporary_output_path),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Could not create the output video.")

    processed_frames = 0

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            results = detector.detect(
                frame,
                confidence=confidence,
            )

            annotated_frame = results[0].plot()
            writer.write(annotated_frame)

            processed_frames += 1

            if progress_callback and total_frames > 0:
                progress_callback(
                    min(processed_frames / total_frames, 1.0)
                )

    finally:
        capture.release()
        writer.release()

    conversion_command = [
        "ffmpeg",
        "-y",
        "-i",
        str(temporary_output_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    try:
        subprocess.run(
            conversion_command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "FFmpeg is not installed or is not available in PATH."
        ) from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"FFmpeg conversion failed: {error.stderr}"
        ) from error
    finally:
        temporary_output_path.unlink(missing_ok=True)

    return output_path