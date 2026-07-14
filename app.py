"""
Blur Detection (Image Quality Checker)
Single-file project for VS Code

Tech used:
- Python + Flask web app
- OpenCV for blur detection
- NumPy for numerical calculation
- Pandas for CSV/report data
- SQLite for database/history
- HTML + CSS + JavaScript embedded in this same file
- Matplotlib is optional and safely imported only when available
- Tkinter desktop mode is optional: python app.py --desktop

Important fix:
This file does NOT import matplotlib at startup. If matplotlib is broken on
Python 3.14, the Flask app still runs correctly.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import os
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from flask import Flask, Response, jsonify, redirect, render_template_string, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

try:
    import pandas as pd
except Exception:
    pd = None

APP_NAME = "Blur Detection - Image Quality Checker"
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
REPORT_DIR = BASE_DIR / "reports"
DB_PATH = BASE_DIR / "blur_history.db"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"}
DEFAULT_THRESHOLD = 100.0
UPLOAD_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)


@dataclass
class BlurResult:
    filename: str
    saved_name: str
    width: int
    height: int
    size_kb: float
    threshold: float
    laplacian_variance: float
    tenengrad_score: float
    brightness: float
    contrast: float
    sharpness_percent: float
    blur_percent: float
    quality_label: str
    is_blurry: bool
    created_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "saved_name": self.saved_name,
            "width": self.width,
            "height": self.height,
            "size_kb": round(self.size_kb, 2),
            "threshold": round(self.threshold, 2),
            "laplacian_variance": round(self.laplacian_variance, 2),
            "tenengrad_score": round(self.tenengrad_score, 2),
            "brightness": round(self.brightness, 2),
            "contrast": round(self.contrast, 2),
            "sharpness_percent": round(self.sharpness_percent, 2),
            "blur_percent": round(self.blur_percent, 2),
            "quality_label": self.quality_label,
            "is_blurry": self.is_blurry,
            "created_at": self.created_at,
            "image_url": f"/uploads/{self.saved_name}",
        }


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                saved_name TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                size_kb REAL NOT NULL,
                threshold REAL NOT NULL,
                laplacian_variance REAL NOT NULL,
                tenengrad_score REAL NOT NULL,
                brightness REAL NOT NULL,
                contrast REAL NOT NULL,
                sharpness_percent REAL NOT NULL,
                blur_percent REAL NOT NULL,
                quality_label TEXT NOT NULL,
                is_blurry INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        con.commit()


def allowed_file(filename: str) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def unique_name(original_name: str) -> str:
    clean = secure_filename(original_name)
    stem = Path(clean).stem or "image"
    ext = Path(clean).suffix.lower() or ".jpg"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{stem}_{stamp}{ext}"


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image could not be read. Please upload a valid image file.")
    return image


def resize_for_display(image: np.ndarray, max_width: int = 1000) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    ratio = max_width / float(width)
    new_size = (max_width, int(height * ratio))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def encode_preview(image: np.ndarray) -> str:
    small = resize_for_display(image)
    ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


def laplacian_variance(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def tenengrad(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return float(np.mean(mag))


def brightness_contrast(gray: np.ndarray) -> Tuple[float, float]:
    return float(np.mean(gray)), float(np.std(gray))


def quality_from_score(score: float, threshold: float) -> Tuple[str, bool, float, float]:
    threshold = max(threshold, 1.0)
    ratio = score / threshold
    sharpness = min(max(ratio * 50.0, 0.0), 100.0)
    blur = max(100.0 - sharpness, 0.0)
    if score < threshold * 0.55:
        return "Very Blurry", True, sharpness, blur
    if score < threshold:
        return "Blurry", True, sharpness, blur
    if score < threshold * 1.8:
        return "Good", False, sharpness, blur
    return "Very Sharp", False, sharpness, blur


def analyze_image(path: Path, original_filename: str, saved_name: str, threshold: float) -> BlurResult:
    image = read_image(path)
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    var_score = laplacian_variance(gray)
    teng_score = tenengrad(gray)
    bright, cont = brightness_contrast(gray)
    label, blurry, sharpness, blur = quality_from_score(var_score, threshold)
    size_kb = path.stat().st_size / 1024.0
    return BlurResult(
        filename=original_filename,
        saved_name=saved_name,
        width=width,
        height=height,
        size_kb=size_kb,
        threshold=threshold,
        laplacian_variance=var_score,
        tenengrad_score=teng_score,
        brightness=bright,
        contrast=cont,
        sharpness_percent=sharpness,
        blur_percent=blur,
        quality_label=label,
        is_blurry=blurry,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def save_result(result: BlurResult) -> None:
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """
            INSERT INTO checks (
                filename, saved_name, width, height, size_kb, threshold,
                laplacian_variance, tenengrad_score, brightness, contrast,
                sharpness_percent, blur_percent, quality_label, is_blurry, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.filename,
                result.saved_name,
                result.width,
                result.height,
                result.size_kb,
                result.threshold,
                result.laplacian_variance,
                result.tenengrad_score,
                result.brightness,
                result.contrast,
                result.sharpness_percent,
                result.blur_percent,
                result.quality_label,
                1 if result.is_blurry else 0,
                result.created_at,
            ),
        )
        con.commit()


def rows_to_results(rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for r in rows:
        items.append(
            {
                "id": r["id"],
                "filename": r["filename"],
                "saved_name": r["saved_name"],
                "width": r["width"],
                "height": r["height"],
                "size_kb": round(float(r["size_kb"]), 2),
                "threshold": round(float(r["threshold"]), 2),
                "laplacian_variance": round(float(r["laplacian_variance"]), 2),
                "tenengrad_score": round(float(r["tenengrad_score"]), 2),
                "brightness": round(float(r["brightness"]), 2),
                "contrast": round(float(r["contrast"]), 2),
                "sharpness_percent": round(float(r["sharpness_percent"]), 2),
                "blur_percent": round(float(r["blur_percent"]), 2),
                "quality_label": r["quality_label"],
                "is_blurry": bool(r["is_blurry"]),
                "created_at": r["created_at"],
                "image_url": f"/uploads/{r['saved_name']}",
            }
        )
    return items


def get_history(limit: int = 50) -> List[Dict[str, Any]]:
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT * FROM checks ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return rows_to_results(rows)


def clear_history() -> None:
    with sqlite3.connect(DB_PATH) as con:
        con.execute("DELETE FROM checks")
        con.commit()


def make_csv_response() -> Response:
    history = get_history(5000)
    buffer = io.StringIO()
    fieldnames = [
        "id",
        "filename",
        "width",
        "height",
        "size_kb",
        "threshold",
        "laplacian_variance",
        "tenengrad_score",
        "brightness",
        "contrast",
        "sharpness_percent",
        "blur_percent",
        "quality_label",
        "is_blurry",
        "created_at",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for item in history:
        writer.writerow({key: item.get(key, "") for key in fieldnames})
    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=blur_detection_report.csv"},
    )


def pandas_summary() -> Dict[str, Any]:
    history = get_history(5000)
    if not history:
        return {"total": 0, "blurry": 0, "sharp": 0, "average_score": 0.0, "pandas_used": pd is not None}
    if pd is None:
        scores = [float(x["laplacian_variance"]) for x in history]
        blurry = sum(1 for x in history if x["is_blurry"])
        return {
            "total": len(history),
            "blurry": blurry,
            "sharp": len(history) - blurry,
            "average_score": round(sum(scores) / len(scores), 2),
            "pandas_used": False,
        }
    df = pd.DataFrame(history)
    return {
        "total": int(len(df)),
        "blurry": int(df["is_blurry"].sum()),
        "sharp": int((~df["is_blurry"]).sum()),
        "average_score": round(float(df["laplacian_variance"].mean()), 2),
        "pandas_used": True,
    }


def make_matplotlib_chart() -> Optional[bytes]:
    # Matplotlib is imported only here. If the installed package is broken,
    # the app still works and frontend JS chart is used instead.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    history = list(reversed(get_history(20)))
    if not history:
        return None
    labels = [str(i + 1) for i in range(len(history))]
    scores = [float(x["laplacian_variance"]) for x in history]
    fig = plt.figure(figsize=(8, 3.5))
    ax = fig.add_subplot(111)
    ax.plot(labels, scores, marker="o")
    ax.set_title("Last 20 Blur Scores")
    ax.set_xlabel("Image Number")
    ax.set_ylabel("Laplacian Variance")
    ax.grid(True, alpha=0.3)
    out = io.BytesIO()
    fig.tight_layout()
    fig.savefig(out, format="png", dpi=120)
    plt.close(fig)
    out.seek(0)
    return out.read()


HTML_PAGE = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Blur Detection - Image Quality Checker</title>
  <style>
    *{box-sizing:border-box}body{margin:0;font-family:Arial,Helvetica,sans-serif;background:#0f172a;color:#e5e7eb}.wrap{width:min(1180px,94%);margin:auto}.hero{padding:34px 0 18px}.title{font-size:36px;margin:0 0 8px;font-weight:800}.sub{color:#cbd5e1;line-height:1.6}.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}.card{background:#111c33;border:1px solid #263650;border-radius:20px;padding:22px;box-shadow:0 18px 40px rgba(0,0,0,.25)}.upload{border:2px dashed #475569;border-radius:18px;padding:28px;text-align:center;background:#0b1223;transition:.2s}.upload.drag{border-color:#60a5fa;background:#102348}.btn{background:#2563eb;color:white;border:0;border-radius:12px;padding:12px 18px;font-weight:700;cursor:pointer;text-decoration:none;display:inline-block}.btn:hover{background:#1d4ed8}.btn.secondary{background:#334155}.btn.danger{background:#dc2626}.file{display:none}.range{width:100%}.small{font-size:13px;color:#94a3b8}.preview{max-width:100%;border-radius:14px;border:1px solid #334155;margin-top:14px}.result{display:none}.result.show{display:block}.badge{padding:8px 12px;border-radius:99px;font-weight:800;display:inline-block}.good{background:#064e3b;color:#a7f3d0}.bad{background:#7f1d1d;color:#fecaca}.metric{background:#0b1223;padding:14px;border-radius:14px;border:1px solid #24334c}.metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-top:18px}.metric b{display:block;font-size:24px;margin-top:5px}.progress{height:14px;background:#1e293b;border-radius:99px;overflow:hidden}.bar{height:100%;width:0;background:#38bdf8;transition:.4s}.history{margin-top:24px}.table{width:100%;border-collapse:collapse;overflow:hidden;border-radius:14px}.table th,.table td{padding:11px;border-bottom:1px solid #263650;text-align:left;font-size:14px}.table th{color:#bfdbfe;background:#17233c}.thumb{width:46px;height:34px;object-fit:cover;border-radius:8px}.actions{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}.canvasbox{height:260px;background:#0b1223;border:1px solid #24334c;border-radius:16px;padding:12px}.footer{padding:30px 0;color:#94a3b8;text-align:center}@media(max-width:850px){.grid{grid-template-columns:1fr}.title{font-size:28px}.metrics{grid-template-columns:1fr}}
  </style>
</head>
<body>
  <main class="wrap">
    <section class="hero">
      <h1 class="title">Blur Detection / Image Quality Checker</h1>
      <p class="sub">Upload image and check whether it is blurry or sharp using OpenCV Laplacian Variance. HTML, CSS, JavaScript, Python, SQLite, NumPy, Pandas and optional Matplotlib are included in one code file.</p>
    </section>
    <section class="grid">
      <div class="card">
        <h2>Upload Image</h2>
        <form id="form">
          <label id="drop" class="upload">
            <input id="file" class="file" type="file" name="image" accept="image/*" required>
            <h3>Click or Drag Image Here</h3>
            <p class="small">Supported: JPG, PNG, BMP, WEBP, TIFF</p>
          </label>
          <p><b>Blur Threshold:</b> <span id="thresholdValue">100</span></p>
          <input id="threshold" name="threshold" class="range" type="range" min="20" max="500" value="100">
          <p class="small">Low threshold = less strict, High threshold = more strict.</p>
          <button class="btn" type="submit">Check Image Quality</button>
        </form>
        <img id="preview" class="preview" alt="preview" style="display:none">
      </div>
      <div class="card result" id="resultBox">
        <h2>Result</h2>
        <span id="badge" class="badge">Waiting</span>
        <div class="metrics">
          <div class="metric">Laplacian Score <b id="score">0</b></div>
          <div class="metric">Tenengrad Score <b id="tenengrad">0</b></div>
          <div class="metric">Brightness <b id="brightness">0</b></div>
          <div class="metric">Contrast <b id="contrast">0</b></div>
        </div>
        <h3>Sharpness</h3><div class="progress"><div id="sharpBar" class="bar"></div></div><p id="sharpText" class="small"></p>
        <h3>Blur</h3><div class="progress"><div id="blurBar" class="bar"></div></div><p id="blurText" class="small"></p>
      </div>
    </section>
    <section class="history card">
      <h2>History & Reports</h2>
      <div class="actions">
        <button class="btn secondary" onclick="loadHistory()">Refresh History</button>
        <a class="btn secondary" href="/export.csv">Download CSV</a>
        <button class="btn danger" onclick="clearHistory()">Clear History</button>
      </div>
      <div class="canvasbox"><canvas id="chart"></canvas></div>
      <p id="summary" class="small"></p>
      <div style="overflow:auto"><table class="table"><thead><tr><th>Image</th><th>Name</th><th>Score</th><th>Quality</th><th>Time</th></tr></thead><tbody id="rows"></tbody></table></div>
    </section>
    <footer class="footer">VS Code Easy Project • Run: python app.py • Open: http://127.0.0.1:5000</footer>
  </main>
<script>
const form=document.getElementById('form'), file=document.getElementById('file'), drop=document.getElementById('drop');
const preview=document.getElementById('preview'), threshold=document.getElementById('threshold'), thresholdValue=document.getElementById('thresholdValue');
threshold.addEventListener('input',()=>thresholdValue.textContent=threshold.value);
['dragenter','dragover'].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.add('drag')}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.remove('drag')}));
drop.addEventListener('drop',e=>{file.files=e.dataTransfer.files;showPreview();});
file.addEventListener('change',showPreview);
function showPreview(){let f=file.files[0];if(!f)return;preview.src=URL.createObjectURL(f);preview.style.display='block';}
form.addEventListener('submit',async e=>{e.preventDefault();let fd=new FormData(form);let res=await fetch('/analyze',{method:'POST',body:fd});let data=await res.json();if(!data.ok){alert(data.error);return;}showResult(data.result);loadHistory();});
function showResult(r){document.getElementById('resultBox').classList.add('show');let badge=document.getElementById('badge');badge.textContent=r.quality_label+(r.is_blurry?' - BLURRY':' - SHARP');badge.className='badge '+(r.is_blurry?'bad':'good');document.getElementById('score').textContent=r.laplacian_variance;document.getElementById('tenengrad').textContent=r.tenengrad_score;document.getElementById('brightness').textContent=r.brightness;document.getElementById('contrast').textContent=r.contrast;document.getElementById('sharpBar').style.width=r.sharpness_percent+'%';document.getElementById('blurBar').style.width=r.blur_percent+'%';document.getElementById('sharpText').textContent=r.sharpness_percent+'% sharp';document.getElementById('blurText').textContent=r.blur_percent+'% blur';}
async function loadHistory(){let res=await fetch('/api/history');let data=await res.json();let rows=document.getElementById('rows');rows.innerHTML='';data.history.forEach(r=>{rows.innerHTML+=`<tr><td><img class="thumb" src="${r.image_url}"></td><td>${r.filename}</td><td>${r.laplacian_variance}</td><td>${r.quality_label}</td><td>${r.created_at}</td></tr>`});document.getElementById('summary').textContent=`Total: ${data.summary.total} | Blurry: ${data.summary.blurry} | Sharp: ${data.summary.sharp} | Avg Score: ${data.summary.average_score} | Pandas used: ${data.summary.pandas_used}`;drawChart(data.history.slice().reverse());}
function clearHistory(){if(!confirm('Clear all history?'))return;fetch('/clear',{method:'POST'}).then(()=>loadHistory());}
function drawChart(items){let canvas=document.getElementById('chart'), ctx=canvas.getContext('2d');let box=canvas.parentElement;canvas.width=box.clientWidth-24;canvas.height=230;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.strokeStyle='#334155';ctx.fillStyle='#e5e7eb';ctx.font='12px Arial';ctx.fillText('Last image blur scores',10,18);if(items.length===0){ctx.fillText('No data yet',10,50);return;}let values=items.map(x=>Number(x.laplacian_variance));let max=Math.max(...values,100);let min=0;let left=45, right=15, top=30, bottom=30;ctx.strokeStyle='#475569';ctx.beginPath();ctx.moveTo(left,top);ctx.lineTo(left,canvas.height-bottom);ctx.lineTo(canvas.width-right,canvas.height-bottom);ctx.stroke();ctx.strokeStyle='#38bdf8';ctx.beginPath();values.forEach((v,i)=>{let x=left+(i/(Math.max(values.length-1,1)))*(canvas.width-left-right);let y=(canvas.height-bottom)-((v-min)/(max-min))*(canvas.height-top-bottom);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();ctx.fillStyle='#bfdbfe';values.forEach((v,i)=>{let x=left+(i/(Math.max(values.length-1,1)))*(canvas.width-left-right);let y=(canvas.height-bottom)-((v-min)/(max-min))*(canvas.height-top-bottom);ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();});}
loadHistory();window.addEventListener('resize',loadHistory);
</script>
</body>
</html>
"""


@app.route("/")
def index() -> str:
    return render_template_string(HTML_PAGE)


@app.route("/uploads/<path:name>")
def uploaded_file(name: str):
    return send_from_directory(UPLOAD_DIR, name)


@app.route("/analyze", methods=["POST"])
def analyze_route():
    try:
        if "image" not in request.files:
            return jsonify({"ok": False, "error": "No image uploaded."}), 400
        image_file = request.files["image"]
        if not image_file.filename:
            return jsonify({"ok": False, "error": "Please select an image."}), 400
        if not allowed_file(image_file.filename):
            return jsonify({"ok": False, "error": "Unsupported image type."}), 400
        threshold_value = float(request.form.get("threshold", DEFAULT_THRESHOLD))
        saved_name = unique_name(image_file.filename)
        save_path = UPLOAD_DIR / saved_name
        image_file.save(save_path)
        result = analyze_image(save_path, image_file.filename, saved_name, threshold_value)
        save_result(result)
        return jsonify({"ok": True, "result": result.to_dict()})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/history")
def api_history():
    return jsonify({"history": get_history(50), "summary": pandas_summary()})


@app.route("/clear", methods=["POST"])
def clear_route():
    clear_history()
    return jsonify({"ok": True})


@app.route("/export.csv")
def export_csv():
    return make_csv_response()


@app.route("/chart.png")
def chart_png():
    png = make_matplotlib_chart()
    if not png:
        return Response("Matplotlib chart unavailable. JS chart is used on page.", mimetype="text/plain")
    return Response(png, mimetype="image/png")


def desktop_select_file(threshold: float = DEFAULT_THRESHOLD) -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except Exception as exc:
        print("Tkinter not available:", exc)
        return
    root = tk.Tk()
    root.title(APP_NAME)
    root.geometry("560x320")
    root.configure(bg="#0f172a")
    label = tk.Label(root, text="Blur Detection Image Quality Checker", fg="white", bg="#0f172a", font=("Arial", 16, "bold"))
    label.pack(pady=20)
    info = tk.Label(root, text="Select image and check blur score using OpenCV", fg="#cbd5e1", bg="#0f172a")
    info.pack(pady=5)

    def choose() -> None:
        path_text = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff")],
        )
        if not path_text:
            return
        path = Path(path_text)
        try:
            saved_name = unique_name(path.name)
            target = UPLOAD_DIR / saved_name
            target.write_bytes(path.read_bytes())
            result = analyze_image(target, path.name, saved_name, threshold)
            save_result(result)
            messagebox.showinfo(
                "Result",
                f"Quality: {result.quality_label}\n"
                f"Blurry: {result.is_blurry}\n"
                f"Laplacian Score: {result.laplacian_variance:.2f}\n"
                f"Sharpness: {result.sharpness_percent:.2f}%",
            )
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    button = tk.Button(root, text="Select Image", command=choose, bg="#2563eb", fg="white", font=("Arial", 12, "bold"), padx=18, pady=10)
    button.pack(pady=25)
    note = tk.Label(root, text="Web mode: python app.py  |  Desktop mode: python app.py --desktop", fg="#94a3b8", bg="#0f172a")
    note.pack(pady=10)
    root.mainloop()


def print_startup_message(host: str, port: int) -> None:
    print("=" * 70)
    print(APP_NAME)
    print("Open this URL in browser:")
    print(f"http://{host}:{port}")
    print("If matplotlib error appears in old project, use this FIXED ZIP.")
    print("This fixed app does not import matplotlib at startup.")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("--desktop", action="store_true", help="Open Tkinter desktop mode")
    parser.add_argument("--host", default="127.0.0.1", help="Flask host")
    parser.add_argument("--port", type=int, default=5000, help="Flask port")
    parser.add_argument("--debug", action="store_true", help="Run Flask debug mode")
    args = parser.parse_args()
    init_db()
    if args.desktop:
        desktop_select_file()
        return
    print_startup_message(args.host, args.port)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
