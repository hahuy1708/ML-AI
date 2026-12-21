"""Small local HTTP server for the waste classification ONNX demo."""
from __future__ import annotations

import argparse
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

DEMO_DIR = Path(__file__).resolve().parent
STATIC_DIR = DEMO_DIR / "static"
MODEL_PATH = DEMO_DIR / "model" / "model.onnx"
MAX_BYTES = 10 * 1024 * 1024
CLASSES = ("O", "R")
CLASS_NAMES = {"O": "Hữu cơ", "R": "Tái chế"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
STATIC_FILES = {
    "/": (STATIC_DIR / "index.html", "text/html; charset=utf-8"),
    "/index.html": (STATIC_DIR / "index.html", "text/html; charset=utf-8"),
    "/styles.css": (STATIC_DIR / "styles.css", "text/css; charset=utf-8"),
    "/app.js": (STATIC_DIR / "app.js", "text/javascript; charset=utf-8"),
    "/metrics.json": (STATIC_DIR / "metrics.json", "application/json; charset=utf-8"),
}


def preprocess(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None, ...])


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    shifted = logits - np.max(logits)
    values = np.exp(shifted)
    return values / values.sum()


def load_model():
    if not MODEL_PATH.is_file():
        return None, None
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    session.run(None, {input_name: np.zeros((1, 3, 224, 224), dtype=np.float32)})
    return session, input_name


SESSION, INPUT_NAME = load_model()


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "WasteDemo/1.0"

    def log_message(self, fmt, *args):
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))

    def send_json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/api/health":
            return self.send_json(200, {
                "model_ready": SESSION is not None,
                "model_path": "model/model.onnx",
                "classes": list(CLASSES),
            })
        item = STATIC_FILES.get(route)
        if item is None:
            return self.send_json(404, {"error": "Không tìm thấy đường dẫn."})
        file_path, content_type = item
        if not file_path.is_file():
            return self.send_json(404, {"error": "Thiếu tệp giao diện demo."})
        body = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            return self.send_json(404, {"error": "Không tìm thấy API."})
        if SESSION is None:
            return self.send_json(503, {
                "error": "Thiếu model. Đặt model.onnx vào demo/model/model.onnx rồi khởi động lại server."
            })
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.send_json(400, {"error": "Yêu cầu ảnh không hợp lệ."})
        if size < 0:
            return self.send_json(400, {"error": "Kích thước ảnh không hợp lệ."})
        if size > MAX_BYTES:
            return self.send_json(413, {"error": "Ảnh vượt quá giới hạn 10 MB."})
        if size == 0:
            return self.send_json(400, {"error": "Chưa nhận được ảnh."})
        raw = self.rfile.read(size)
        if len(raw) != size:
            return self.send_json(400, {"error": "Dữ liệu ảnh bị ngắt giữa chừng."})
        try:
            tensor = preprocess(raw)
        except (UnidentifiedImageError, OSError, ValueError):
            return self.send_json(400, {"error": "Không đọc được ảnh. Hãy chọn tệp ảnh hợp lệ."})
        try:
            started = time.perf_counter()
            logits = SESSION.run(None, {INPUT_NAME: tensor})[0][0]
            latency_ms = (time.perf_counter() - started) * 1000
            probs = softmax(logits)
        except Exception:
            return self.send_json(500, {"error": "Model không thể xử lý ảnh này."})
        index = int(np.argmax(probs))
        label = CLASSES[index]
        return self.send_json(200, {
            "label": label,
            "class_name": CLASS_NAMES[label],
            "confidence": float(probs[index]),
            "probs": {name: float(probs[i]) for i, name in enumerate(CLASSES)},
            "latency_ms": round(latency_ms, 1),
            "low_confidence": float(probs[index]) < 0.70,
        })


def main():
    parser = argparse.ArgumentParser(description="Local waste classifier demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"Model ready: {SESSION is not None} ({MODEL_PATH})")
    print(f"Open http://{args.host}:{args.port}")
    ThreadingHTTPServer((args.host, args.port), DemoHandler).serve_forever()


if __name__ == "__main__":
    main()
