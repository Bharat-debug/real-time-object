from ultralytics import YOLO

from config import (
    MODEL_PATH,
    IMAGE_SIZE,
    CONFIDENCE,
    ALLOWED_CLASSES,
)

class ObjectDetector:
    def __init__(self):
        self.model = YOLO(MODEL_PATH)
        self.class_ids = self._get_allowed_class_ids()

    def _get_allowed_class_ids(self) -> list[int] | None:
        if ALLOWED_CLASSES is None:
            return None
        
        return [
            class_id
            for class_id, class_name in self.model.names.items()
            if class_name in ALLOWED_CLASSES
        ]

    def detect(
            self,
            image,
            confidence: float = CONFIDENCE,
    ):
        return self.model.predict(
            source=image,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            classes=self.class_ids,
            verbose=False
        )