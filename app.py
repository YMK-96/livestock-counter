#!/usr/bin/env python3
"""تطبيق عدّ المواشي.

على كمبيوترك:  python app.py            ثم افتح http://localhost:8080
من جوالك على نفس الواي فاي:  APP_PASSWORD=كلمة-سر python app.py --host 0.0.0.0
"""
import argparse
import base64
import csv
import hashlib
import hmac
import io
import json
import os
import sys
import threading
import traceback
import uuid
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

import learning
from counter import KINDS, LivestockCounter

HERE = Path(__file__).resolve().parent
MAX_FILE = 200 * 1024 * 1024
MAX_FRAMES = 10


class UserError(Exception):
    """خطأ يُعرض للمستخدم كما هو."""


def read_frames(path):
    """صورة واحدة، أو حتى 10 لقطات موزعة على الفيديو."""
    try:
        with Image.open(path) as image:
            return [ImageOps.exif_transpose(image).convert("RGB")]
    except Exception:
        pass
    import cv2

    video = cv2.VideoCapture(str(path))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video.get(cv2.CAP_PROP_FPS) or 25
    if total < 1:
        video.release()
        raise UserError("ما قدرت أفتح الملف. جرّب صورة JPG أو PNG، أو فيديو MP4.")
    wanted = max(1, min(MAX_FRAMES, round(total / fps)))
    picks = {int((i + 0.5) * total / wanted) for i in range(wanted)}
    frames, index = [], 0
    while index <= max(picks) and video.grab():
        if index in picks:
            ok, frame = video.retrieve()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        index += 1
    video.release()
    if not frames:
        raise UserError("الفيديو تالف أو صيغته غير مدعومة.")
    return frames


def best_frame(counts):
    """أعلى عدد تكرر في لقطتين. لقطة وحيدة شاذة لا يُعتمد عليها."""
    repeated = [n for n, times in Counter(counts).items() if times > 1]
    return counts.index(max(repeated or counts))


class App:
    def __init__(self, data, model=None, epochs=40, size=1280):
        self.dataset = learning.Dataset(data)
        if model is None:
            import torch

            model = "yolo11x.pt" if torch.cuda.is_available() else "yolo11m.pt"
        self.base, self.epochs, self.size = model, epochs, size
        best = self.dataset.best
        self.counter = LivestockCounter(best if best.exists() else model, size=size)
        self.uploads, self.jobs = {}, {}
        self.training = {"state": "idle"}
        self.lock = threading.Lock()
        self.tmp = Path(data) / "tmp"
        self.tmp.mkdir(exist_ok=True)
        for old in self.tmp.iterdir():
            old.unlink()

    def call(self, name, args):
        """نقطة الدخول الوحيدة للواجهة."""
        method = getattr(self, "do_" + str(name), None)
        if method is None:
            return {"error": "طلب غير معروف"}
        try:
            return method(**args)
        except UserError as error:
            return {"error": str(error)}
        except Exception:
            traceback.print_exc()
            return {"error": "صار خطأ غير متوقع. جرّب مرة ثانية."}

    def do_info(self):
        return {"kinds": [[k, n] for k, n in KINDS.items()], "stats": self.dataset.stats(),
                "training": self.training}

    # رفع الملف على أجزاء، لأن Colab لا يقبل رسالة كبيرة
    def do_upload(self, upload_id, data, last):
        if self.training["state"] == "running":
            raise UserError("البرنامج يتعلم الحين. انتظر حتى ينتهي.")
        if upload_id is None:
            upload_id = uuid.uuid4().hex
            self.uploads[upload_id] = self.tmp / upload_id
        path = self.uploads.get(upload_id)
        if path is None:
            raise UserError("انقطع الرفع. ارفع الملف مرة ثانية.")
        with path.open("ab") as f:
            f.write(base64.b64decode(data))
        if path.stat().st_size > MAX_FILE:
            del self.uploads[upload_id]
            path.unlink()
            raise UserError("الملف أكبر من 200 ميجا. قص الفيديو وجرّب مرة ثانية.")
        if not last:
            return {"upload_id": upload_id}
        del self.uploads[upload_id]
        job_id = uuid.uuid4().hex
        self.jobs = dict(list(self.jobs.items())[-4:])
        self.jobs[job_id] = {"state": "running", "frames": [], "images": [], "total": 0}
        threading.Thread(target=self._analyze, args=(self.jobs[job_id], path), daemon=True).start()
        return {"job_id": job_id}

    def _analyze(self, job, path):
        try:
            job["file_id"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            frames = read_frames(path)
            job["total"] = len(frames)
            for image in frames:
                boxes = self.counter.detect(image)
                view = image.copy()
                view.thumbnail((2560, 2560))
                buffer = io.BytesIO()
                view.save(buffer, "JPEG", quality=82)
                job["images"].append(image)
                job["frames"].append({
                    "src": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(),
                    "boxes": boxes,
                })
            counts = [len(f["boxes"]) for f in job["frames"]]
            job["best"] = best_frame(counts)
            self._log(job["frames"][job["best"]]["boxes"])
            job["state"] = "done"
        except UserError as error:
            job.update(state="error", error=str(error))
        except Exception:
            traceback.print_exc()
            job.update(state="error", error="صار خطأ أثناء التحليل. جرّب ملفًا ثانيًا.")
        finally:
            path.unlink(missing_ok=True)

    def _log(self, boxes):
        log = self.dataset.root / "counts.csv"
        new = not log.exists()
        kinds = Counter(b[0] for b in boxes)
        with self.lock, log.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["الوقت", "العدد", *KINDS.values()])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), len(boxes),
                             *(kinds[k] for k in KINDS)])

    def _job(self, job_id):
        if job_id not in self.jobs:
            raise UserError("انتهت الجلسة. ارفع الملف مرة ثانية.")
        return self.jobs[job_id]

    def do_status(self, job_id, seen):
        """يرجع اللقطات الجديدة فقط، فتظهر للمستخدم أولًا بأول."""
        job = self._job(job_id)
        state = job["state"]
        return {"state": state, "total": job["total"], "frames": job["frames"][seen:seen + 1],
                "ready": len(job["frames"]), "best": job.get("best"), "message": job.get("error")}

    def do_save(self, job_id, frame, boxes):
        job = self._job(job_id)
        if not 0 <= frame < len(job["images"]):
            raise UserError("اللقطة غير موجودة.")
        clean = []
        for kind, *xy in boxes:
            x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in xy)
            if int(kind) in KINDS and x1 > x0 and y1 > y0:
                clean.append([int(kind), x0, y0, x1, y1])
        with self.lock:
            if self.training["state"] == "running":
                raise UserError("البرنامج يتعلم الحين. انتظر حتى ينتهي.")
            self.dataset.add(job["file_id"], frame, job["images"][frame], clean)
        return {"stats": self.dataset.stats()}

    def do_train(self):
        with self.lock:
            if self.training["state"] == "running":
                return {"training": self.training}
            needed = self.dataset.stats()["needed"]
            if needed:
                raise UserError(f"باقي {needed} ملفات مصححة قبل ما يبدأ التعلم.")
            self.training = {"state": "running", "progress": 0}
        threading.Thread(target=self._train, daemon=True).start()
        return {"training": self.training}

    def _train(self):
        try:
            result, self.counter = learning.train(
                self.dataset, self.base, self.counter,
                lambda p: self.training.update(progress=round(p * 100)),
                epochs=self.epochs, size=min(self.size, 960),
            )
            self.training = {"state": "done", **result}
        except Exception:
            traceback.print_exc()
            self.training = {"state": "error"}

    def page(self):
        return (HERE / "ui.html").read_text(encoding="utf-8")


def show_in_colab(app):
    """يعرض الواجهة داخل خانة Colab."""
    from google.colab import output
    from IPython.display import HTML, JSON, display

    output.register_callback("livestock", lambda name, args: JSON(app.call(name, args)))
    display(HTML(app.page()))


def serve(app, host, port, password):
    page = app.page().encode()

    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def reply(self, status, body, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/":
                return self.reply(404, b"", "text/plain")
            self.reply(200, page, "text/html; charset=utf-8")

        def do_POST(self):
            self.close_connection = True
            given = self.headers.get("X-Password", "").encode("latin-1", "replace")
            length = self.headers.get("Content-Length", "")
            # نوع المحتوى JSON يمنع المواقع الأخرى من إرسال طلبات باسمك
            if self.headers.get("Content-Type") != "application/json" or not length.isdigit() \
                    or int(length) > 4 * 1024 * 1024:
                return self.reply(400, b"{}", "application/json")
            raw = self.rfile.read(int(length))
            if password and not hmac.compare_digest(
                given, base64.b64encode(password.encode())
            ):
                return self.reply(401, b"{}", "application/json")
            try:
                request = json.loads(raw)
                name, args = request["name"], dict(request["args"])
            except (ValueError, KeyError, TypeError):
                return self.reply(400, b"{}", "application/json")
            self.reply(200, json.dumps(app.call(name, args)).encode(), "application/json")

        def log_message(self, *args):
            pass

    print(f"جاهز: http://{'localhost' if host == '127.0.0.1' else host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main():
    p = argparse.ArgumentParser(description="تطبيق عدّ المواشي")
    p.add_argument("--data", default="data", help="مجلد الصور المصححة والنموذج")
    p.add_argument("--model", help="النموذج الأساسي، مثل yolo11n.pt للأجهزة الضعيفة")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--size", type=int, default=1280)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()
    password = os.environ.get("APP_PASSWORD", "")
    if args.host != "127.0.0.1" and len(password) < 8:
        sys.exit("حدد APP_PASSWORD بكلمة سر من 8 أحرف أو أكثر قبل فتح التطبيق على الشبكة.")
    serve(App(args.data, args.model, args.epochs, args.size), args.host, args.port, password)


if __name__ == "__main__":
    main()
