import cv2

from detector import ObjectDetector
from utils import (
    FPSCounter,
    format_class_summary,
    get_average_confidence,
    get_detected_class_names,
    save_frame,
    create_video_writer,
)
from config import OUTPUTS_DIR, VIDEO_OUTPUTS_DIR


def run_webcam() -> None:
    detector = ObjectDetector()
    fps_counter = FPSCounter()

    camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    if not camera.isOpened():
        raise RuntimeError("Webcam could not be opened.")

    print("Webcam started successfully.")
    print("Press Q to quit.")
    print("Press S to save a screenshot.")
    print("Press R to start or stop recording.")

    video_writer = None
    video_path = None
    is_recording = False

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print("Could not read a frame from the webcam.")
                break

            frame = cv2.flip(frame, 1)

            results = detector.detect(frame)
            result = results[0]

            annotated_frame = result.plot()

            fps = fps_counter.calculate()
            object_count = len(result.boxes)

            class_names = get_detected_class_names(result)
            average_confidence = get_average_confidence(result)
            class_summary = format_class_summary(class_names)

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                annotated_frame,
                f"Objects: {object_count}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                annotated_frame,
                f"Avg confidence: {average_confidence:.0f}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            if class_summary:
                cv2.putText(
                    annotated_frame,
                    f"Detected: {class_summary}",
                    (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            if is_recording and video_writer is not None:
                video_writer.write(annotated_frame)

                cv2.putText(
                    annotated_frame,
                    "REC",
                    (annotated_frame.shape[1] - 100, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow(
                "YOLO Real-Time Object Detection",
                annotated_frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("r"):
                if not is_recording:
                    video_writer, video_path = create_video_writer(
                        annotated_frame,
                        VIDEO_OUTPUTS_DIR,
                    )

                    is_recording = True
                    print(f"Recording started: {video_path}")

                else:
                    is_recording = False

                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None

                    print(f"Recording saved to: {video_path}")

            if key == ord("q"):
                break

            if key == ord("s"):
                saved_path = save_frame(
                    annotated_frame,
                    OUTPUTS_DIR,
                )

                print(f"Screenshot saved to: {saved_path}")

    finally:
        if video_writer is not None:
            video_writer.release()

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()