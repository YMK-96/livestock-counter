#!/usr/bin/env python3
"""يبني livestock_counter.ipynb من ملفات المشروع. شغّله بعد أي تعديل على الكود."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["counter.py", "learning.py", "app.py", "ui.html"]


def cell(source, hidden=True):
    return {"cell_type": "code", "execution_count": None, "outputs": [],
            "metadata": {"cellView": "form"} if hidden else {},
            "source": source.splitlines(True)}


def build():
    files = {name: (HERE / name).read_text(encoding="utf-8") for name in FILES}
    setup = f'''#@title 1. تجهيز البرنامج (دقيقة أو دقيقتان)
%pip install -q "ultralytics>=8.3" pillow
from google.colab import drive
drive.mount("/content/drive")
import json
from pathlib import Path
FILES = json.loads({json.dumps(json.dumps(files, ensure_ascii=False), ensure_ascii=False)})
for name, text in FILES.items():
    Path(name).write_text(text, encoding="utf-8")
Path("/content/drive/MyDrive/livestock").mkdir(exist_ok=True)
print("جاهز. شغّل الخانة 2.")
'''
    run = '''#@title 2. افتح البرنامج
from app import App, show_in_colab
if "livestock_app" not in globals():
    livestock_app = App("/content/drive/MyDrive/livestock")
show_in_colab(livestock_app)
'''
    intro = ("# عدّ المواشي\n"
             "1. اضغط ▶ على الخانة 1 ووافق على ربط Google Drive (نحفظ فيه صورك وما تعلمه البرنامج).\n"
             "2. اضغط ▶ على الخانة 2 ويطلع لك البرنامج.\n")
    return {"nbformat": 4, "nbformat_minor": 0, "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(True)},
        cell(setup), cell(run)],
        "metadata": {"accelerator": "GPU", "colab": {"name": "livestock_counter.ipynb"},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}}}


if __name__ == "__main__":
    (HERE / "livestock_counter.ipynb").write_text(
        json.dumps(build(), ensure_ascii=False, indent=1), encoding="utf-8")
