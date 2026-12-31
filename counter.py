"""العدّ: يستقبل صورة ويرجع مربعًا حول رأس كل حيوان (الرأس فقط، لا الجسم)."""
import threading

# أرقام الفئات في النموذج. النسخة الأولى تعرف رؤوس الغنم فقط، والباقي يتعلمه من تصحيحاتك.
KINDS = {18: "غنم", 22: "ماعز", 20: "إبل", 19: "بقر", 17: "خيل"}

CONF = 0.15


def tiles(width, height, grid):
    """الصورة كاملة، ثم أجزاء متداخلة أصغر فأصغر لالتقاط الرؤوس البعيدة."""
    yield 0, 0, width, height
    for n in range(2, grid + 1):
        tw, th = int(width / n * 1.3), int(height / n * 1.3)
        for row in range(n):
            for col in range(n):
                x = round(col * (width - tw) / (n - 1))
                y = round(row * (height - th) / (n - 1))
                yield x, y, x + tw, y + th


def overlap(a, b):
    """يرجع (IoU، نسبة التداخل إلى المربع الأصغر)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0, 0.0
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter), inter / min(area_a, area_b)


class LivestockCounter:
    def __init__(self, weights, conf=CONF, grid=3, size=960):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.conf, self.grid, self.size = conf, grid, size
        self.lock = threading.Lock()

    def detect(self, image):
        """[(رقم النوع، x0، y0، x1، y1)] بنسب من 0 إلى 1."""
        width, height = image.size
        found = []
        for x0, y0, x1, y1 in tiles(width, height, self.grid):
            with self.lock:
                boxes = self.model.predict(
                    image.crop((x0, y0, x1, y1)), conf=self.conf, imgsz=self.size,
                    classes=list(KINDS), agnostic_nms=True, max_det=1000, verbose=False,
                )[0].boxes
            for b, score, kind in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
                # حيوان مقطوع عند حد الجزء: يُترك للجزء المجاور أو للصورة الكاملة
                cut = (
                    (x0 > 0 and b[0] < 3) or (y0 > 0 and b[1] < 3)
                    or (x1 < width and b[2] > x1 - x0 - 3)
                    or (y1 < height and b[3] > y1 - y0 - 3)
                )
                if not cut:
                    found.append((score, int(kind), [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]))
        kept = []
        for _, kind, box in sorted(found, key=lambda d: -d[0]):
            if not any(o[0] > 0.45 or o[1] > 0.75 for o in (overlap(box, k[1]) for k in kept)):
                kept.append((kind, box))
        return [
            [kind, b[0] / width, b[1] / height, b[2] / width, b[3] / height] for kind, b in kept
        ]
