"""Implementation of the packaged single-class PersonDetector inference seam."""
import time

from experiment import load_package
from heridal_data import grid


def nms(detections, threshold, max_det):
    import numpy as np
    if not detections:
        return []
    ordered = sorted(detections,key=lambda x:-x["conf"])
    boxes = np.asarray([d["bbox"] for d in ordered],dtype=np.float64)
    areas = (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
    remaining = np.arange(len(ordered))
    result = []
    while len(remaining) and len(result) < max_det:
        selected = remaining[0]
        result.append(ordered[selected])
        remaining = remaining[1:]
        corners = np.maximum(0,np.minimum(boxes[selected,2:],boxes[remaining,2:])-
                             np.maximum(boxes[selected,:2],boxes[remaining,:2]))
        intersections = corners[:,0]*corners[:,1]
        unions = areas[selected]+areas[remaining]-intersections
        overlaps = np.divide(intersections,unions,out=np.zeros_like(unions),where=unions>0)
        remaining = remaining[overlaps <= threshold]
    return result


class PackageDetector:
    def __init__(self, package, device="cpu"):
        from ultralytics import YOLO
        self.package = load_package(package)
        self.settings = self.package["inference"]
        self.model = YOLO(self.package["weights_path"])
        if self.model.names != {0: "person"}:
            raise ValueError(f"Ожидался один класс person; получены {self.model.names}")
        self.device = device
        self.warmed = False

    def synchronize(self):
        if self.device != "cpu":
            import torch
            torch.cuda.synchronize()

    def __call__(self, image_bgr, confidence=None):
        import numpy as np
        s = self.settings
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Ожидалось изображение BGR")
        # Always collect and suppress at the same low threshold, then apply working confidence.
        # Thus evaluation's PR predictions filter to exactly the demo's detections.
        conf = self.package["confidence"] if confidence is None else confidence
        if conf < s["collect_conf"]:
            raise ValueError("Порог ниже зафиксированного collect_conf")
        args = dict(imgsz=s["imgsz"], conf=s["collect_conf"], iou=s["nms_iou"],
                    max_det=s["max_det"], classes=[0], agnostic_nms=True,
                    device=self.device, verbose=False)
        if not self.warmed:
            self.model.predict(np.full((s["tile"], s["tile"], 3), 114, dtype=np.uint8), **args)
            self.synchronize()
            self.warmed = True
        self.synchronize()
        start = time.perf_counter()
        h, w = image_bgr.shape[:2]
        detections = []
        for x, y, x2, y2 in grid(w, h, s["tile"], s["overlap"]):
            tile = np.full((s["tile"], s["tile"], 3), 114, dtype=np.uint8)
            tile[:y2-y, :x2-x] = image_bgr[y:y2, x:x2]
            r = self.model.predict(tile, **args)[0]
            for box, score in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                a, b, c, d = box
                a, b, c, d = max(0,a), max(0,b), min(x2-x,c), min(y2-y,d)
                if c > a and d > b:
                    detections.append(dict(bbox=[a+x,b+y,c+x,d+y], conf=float(score),
                                           class_id=0, class_name="person", **{"class": "person"}))
        result = nms(detections, s["nms_iou"], s["max_det"])
        self.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        return [d for d in result if d["conf"] >= conf], elapsed
