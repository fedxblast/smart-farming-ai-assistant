from pathlib import Path

from .common import read_json


class PestPredictor:
    def __init__(self, directory):
        from ultralytics import YOLO

        p = Path(directory)
        self.meta = read_json(p / "metadata.json")
        if not self.meta.get("training_completed"):
            raise ValueError("Pest model has not been fine-tuned.")
        self.model = YOLO(str(p / "best.pt"))

    def predict(self, image):
        from .vision import decode

        result = self.model.predict(
            decode(image), conf=self.meta["threshold"], verbose=False
        )[0]
        boxes = []
        for box in result.boxes:
            boxes.append(
                {
                    "label": result.names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "xyxy": box.xyxy[0].cpu().tolist(),
                }
            )
        return {
            "status": "ok",
            "detections": boxes,
            "model": self.meta["model"],
            "note": "No detection does not establish absence of pests. "
            + self.meta["scope"],
        }
