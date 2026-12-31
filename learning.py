"""التعلّم: يحفظ تصحيحاتك، ويدرّب نموذجًا جديدًا، ويعتمده فقط إذا كان أفضل."""
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image

from counter import KINDS, LivestockCounter, overlap

MIN_FILES = 5
ENGLISH = {17: "horse", 18: "sheep", 19: "cow", 20: "camel", 22: "goat"}


class Dataset:
    def __init__(self, root):
        self.root = Path(root)
        for kind in ("images", "labels"):
            for split in ("train", "val"):
                (self.root / "dataset" / kind / split).mkdir(parents=True, exist_ok=True)
        (self.root / "models").mkdir(exist_ok=True)
        self.meta_path = self.root / "dataset" / "meta.json"
        self.meta = {"files": {}, "new": 0}
        if self.meta_path.exists():
            self.meta = json.loads(self.meta_path.read_text())

    @property
    def best(self):
        return self.root / "models" / "best.pt"

    def _save_meta(self):
        temp = self.meta_path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.meta))
        temp.replace(self.meta_path)

    def add(self, file_id, frame, image, boxes):
        """كل رابع ملف يُحجز للاختبار ولا يتدرب عليه النموذج أبدًا.

        لقطات الفيديو الواحد تبقى معًا، وإلا صار الاختبار غشًّا.
        """
        files = self.meta["files"]
        split = files.setdefault(file_id, "val" if len(files) % 4 == 3 else "train")
        name = f"{file_id}_{frame}"
        image.save(self.root / "dataset" / "images" / split / f"{name}.jpg", quality=95)
        lines = [
            f"{int(k)} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
            for k, x0, y0, x1, y1 in boxes
        ]
        (self.root / "dataset" / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
        self.meta["new"] += 1
        self._save_meta()

    def examples(self, split):
        for path in sorted((self.root / "dataset" / "images" / split).glob("*.jpg")):
            label = self.root / "dataset" / "labels" / split / f"{path.stem}.txt"
            boxes = []
            for line in label.read_text().splitlines():
                k, cx, cy, w, h = map(float, line.split())
                boxes.append([int(k), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            yield path, boxes

    def stats(self):
        files = self.meta["files"]
        return {
            "files": len(files), "new": self.meta["new"], "needed": max(0, MIN_FILES - len(files)),
            "custom": self.best.exists(),
        }


def evaluate(counter, dataset):
    """يقارن العد بتصحيحك على الصور المحجوزة. يرجع (الدقة F1، متوسط خطأ العدد)."""
    hits = predicted = actual = images = error = 0
    for path, truth in dataset.examples("val"):
        found = counter.detect(Image.open(path).convert("RGB"))
        left = list(truth)
        for box in found:
            match = max(
                (t for t in left if t[0] == box[0]), key=lambda t: overlap(box[1:], t[1:])[0],
                default=None,
            )
            if match and overlap(box[1:], match[1:])[0] >= 0.5:
                left.remove(match)
                hits += 1
        predicted += len(found)
        actual += len(truth)
        error += abs(len(found) - len(truth))
        images += 1
    f1 = 2 * hits / (predicted + actual) if predicted + actual else 1.0
    return f1, error / max(1, images)


def train(dataset, base, current, progress, epochs=40, size=960):
    """يدرّب من النموذج الأساسي على كل التصحيحات، حتى لا ينسى القديم مع الجديد."""
    import torch
    from ultralytics import YOLO

    if dataset.stats()["needed"]:
        raise ValueError(f"نحتاج {MIN_FILES} ملفات مصححة على الأقل")
    learned = dataset.meta["new"]
    model = YOLO(str(base))
    names = {i: ENGLISH.get(i, name) for i, name in model.names.items()}
    config = dataset.root / "dataset" / "data.yaml"
    config.write_text(json.dumps({
        "path": str((dataset.root / "dataset").resolve()),
        "train": "images/train", "val": "images/val", "names": names,
    }))
    model.add_callback("on_train_epoch_end", lambda t: progress(0.9 * (t.epoch + 1) / t.epochs))
    runs = Path.cwd() / "runs"
    model.train(
        data=str(config), epochs=epochs, imgsz=size, batch=2, workers=0, freeze=10,
        optimizer="AdamW", lr0=0.0005, warmup_epochs=1, close_mosaic=10, val=False, plots=False,
        project=str(runs), name="train", exist_ok=True, verbose=False,
        device=0 if torch.cuda.is_available() else "cpu",
    )
    candidate_path = Path(model.trainer.last)
    candidate = LivestockCounter(candidate_path, current.conf, current.grid, current.size)
    old_f1, old_error = evaluate(current, dataset)
    new_f1, new_error = evaluate(candidate, dataset)
    better = new_f1 > old_f1 and new_error <= old_error
    if better:
        temp = dataset.best.with_suffix(".tmp")
        shutil.copy(candidate_path, temp)
        temp.replace(dataset.best)
    shutil.rmtree(runs / "train", ignore_errors=True)
    dataset.meta["new"] -= learned
    dataset._save_meta()
    log = dataset.root / "models" / "history.csv"
    is_new = not log.exists()
    with log.open("a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["time", "files", "old_f1", "new_f1", "old_error", "new_error", "accepted"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), len(dataset.meta["files"]),
                         round(old_f1, 3), round(new_f1, 3), round(old_error, 2),
                         round(new_error, 2), better])
    progress(1.0)
    return {
        "better": better, "old": round(old_f1 * 100), "new": round(new_f1 * 100),
        "old_error": round(old_error, 1), "new_error": round(new_error, 1),
        "tests": sum(1 for _ in dataset.examples("val")),
    }, candidate if better else current
