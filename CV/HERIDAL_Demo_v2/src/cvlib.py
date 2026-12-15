"""Общие функции CV: загрузка модели, детекция человека на снимке, рисование рамок.

PersonDetector(package=...) читает зафиксированный одноклассовый HERIDAL-эксперимент;
обработка и рабочий порог общие у оценки и demo_image.py.

Без package используется историческая YOLOv9t на VisDrone2019-DET (dronefreak/visdrone-yolov9t).
Из 11 классов VisDrone оставляем «человека»: pedestrian (идёт/стоит) и people (сидит, лежит,
в группе). Транспорт и прочее отбрасываем.

Два режима:
  full  — весь снимок целиком, ужатый до imgsz = 1280 (как при обучении модели);
  sahi  — снимок режется на перекрывающиеся тайлы (SAHI), каждый тайл ужимается до imgsz,
          результаты сшиваются. Тайл 1280 — сеть видит снимок в родном разрешении;
          тайл 2048 — с уменьшением 1,6 раза. Медленнее, чем full, но мелкие люди
          не теряются при уменьшении 4000 → 1280.
"""
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "weights" / "best.pt"

CONF_THRESHOLD = 0.4          # порог уверенности детектора
PERSON_CLASSES = {0: "pedestrian", 1: "people"}
IMGSZ = 1280                  # размер входа сети, как при обучении (args.yaml)
TILE = 2048                   # размер тайла SAHI, пикс
TILE_OVERLAP = 0.2            # перекрытие тайлов
NMS_IOU = 0.5                 # слияние рамок pedestrian/people и соседних тайлов


class PersonDetector:
    def __init__(self, mode="sahi", conf=CONF_THRESHOLD, tile=TILE, imgsz=IMGSZ,
                 weights=WEIGHTS, device="cpu", package=None):
        self.package_detector = None
        if package is not None:
            from person_detector import PackageDetector
            self.package_detector = PackageDetector(package, device=device)
            return
        assert mode in ("full", "sahi"), mode
        self.mode, self.conf, self.tile, self.imgsz = mode, conf, tile, imgsz
        if mode == "full":
            from ultralytics import YOLO
            self.model = YOLO(str(weights))
        else:
            from sahi import AutoDetectionModel
            self.model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics", model_path=str(weights),
                confidence_threshold=conf, device=device, image_size=imgsz,
            )
        self.device = device

    def __call__(self, image_bgr, confidence=None):
        """Возвращает (список обнаружений, время в мс).

        Обнаружение: bbox в исходных пикселях, conf, class; для пакета также class_id=0.
        """
        if self.package_detector is not None:
            return self.package_detector(image_bgr, confidence=confidence)
        t0 = time.perf_counter()
        dets = self._full(image_bgr) if self.mode == "full" else self._sahi(image_bgr)
        dt_ms = (time.perf_counter() - t0) * 1000
        dets.sort(key=lambda d: -d["conf"])
        return dets, dt_ms

    def _full(self, image_bgr):
        r = self.model.predict(
            image_bgr, imgsz=self.imgsz, conf=self.conf, iou=NMS_IOU, classes=list(PERSON_CLASSES),
            agnostic_nms=True, max_det=500, device=self.device, verbose=False,
        )[0]
        return [
            {"bbox": [round(float(v), 1) for v in xyxy], "conf": round(float(c), 4),
             "class": PERSON_CLASSES[int(k)]}
            for xyxy, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
        ]

    def _sahi(self, image_bgr):
        from sahi.predict import get_sliced_prediction
        # SAHI ждёт RGB
        res = get_sliced_prediction(
            image_bgr[:, :, ::-1], self.model,
            slice_height=self.tile, slice_width=self.tile,
            overlap_height_ratio=TILE_OVERLAP, overlap_width_ratio=TILE_OVERLAP,
            perform_standard_pred=False, postprocess_type="NMS",
            postprocess_match_metric="IOU", postprocess_match_threshold=NMS_IOU,
            postprocess_class_agnostic=True, verbose=0,
        )
        dets = []
        for p in res.object_prediction_list:
            if p.category.id not in PERSON_CLASSES:
                continue
            dets.append({"bbox": [round(float(v), 1) for v in p.bbox.to_xyxy()],
                         "conf": round(float(p.score.value), 4),
                         "class": PERSON_CLASSES[p.category.id]})
        return dets


def draw(image_bgr, dets, gt=None, color=(0, 0, 255), gt_color=(0, 255, 0)):
    """Рисует рамки обнаружений (красные) и, если передана, разметку (зелёные)."""
    img = image_bgr.copy()
    th = max(2, img.shape[1] // 1000)          # толщина линии под размер снимка
    fs = th * 0.5
    for x1, y1, x2, y2 in (gt or []):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), gt_color, th)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["bbox"])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, th)
        cv2.putText(img, f"person {d['conf']:.2f}", (x1, max(0, y1 - 4 * th)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, color, th)
    return img


def iou(a, b):
    """IoU двух рамок [x1, y1, x2, y2]."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def crop(image_bgr, bbox, scale=4.0, min_size=200):
    """Вырезка вокруг рамки (имитация снимка крупным планом)."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(min_size, scale * max(x2 - x1, y2 - y1)) / 2
    h, w = image_bgr.shape[:2]
    xa, ya = int(max(0, cx - half)), int(max(0, cy - half))
    xb, yb = int(min(w, cx + half)), int(min(h, cy + half))
    return image_bgr[ya:yb, xa:xb]


def list_images(source):
    source = Path(source)
    if source.is_file():
        return [source]
    return sorted(p for p in source.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def as_np(path):
    import numpy as np
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Некорректное изображение: {path}")
    return img
