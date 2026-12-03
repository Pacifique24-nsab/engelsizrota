#!/usr/bin/env python3
"""
EngelsizRota · Legion YOLOv8 sunucusu
=====================================

Lenovo Legion (NVIDIA GPU), MacBook (Apple GPU) veya herhangi bir bilgisayarda
YOLOv8 çalıştırır ve sonuçları EngelsizRota web sayfasına WebSocket ile gönderir.

İki çalışma şekli:
  1) Tarayıcıdan kare (varsayılan): Sayfa kendi kamerasını (ör. Legion webcam) açar,
     kareleri ws://.../ws adresine JPEG olarak yollar; sunucu YOLOv8 sonucunu döner.
     Böylece kamerayı tek program (tarayıcı) kullanır — Windows'ta çakışma olmaz.
  2) Sunucu kamerası (--source): Sunucu kamerayı / Deneyap akışını kendisi okur,
     tüm bağlı sayfalara sonucu yayınlar ve görüntüyü /stream adresinden verir.

Çalıştırma:
    python server.py                       # yolov8n.pt (ilk açılışta otomatik iner)
    python server.py --model best.pt       # kendi eğittiğiniz model
    python server.py --source "http://deneyap.local:81/stream"   # Deneyap kamerası
    python server.py --source 0            # sunucunun kendi kamerası (tarayıcı kullanmıyorsa)

Sonra tarayıcıda:  http://localhost:8000   (aynı ağdaki cihazlar: http://<bu-bilgisayarın-IP>:8000)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Sınıf adları → Türkçe etiket + haritadaki engel türü (sayfadaki HAZARDS ile aynı anahtarlar)
# ---------------------------------------------------------------------------
LABELS = {
    # COCO (hazır YOLOv8 modeli)
    "person": ("İnsan", "kalabalik"),
    "bicycle": ("Bisiklet", "arac_gecisi"),
    "car": ("Araç", "arac_gecisi"),
    "motorcycle": ("Motosiklet", "arac_gecisi"),
    "bus": ("Otobüs", "arac_gecisi"),
    "truck": ("Kamyon", "arac_gecisi"),
    "dog": ("Köpek", "direk"),
    "chair": ("Sandalye", "direk"),
    "bench": ("Bank", "direk"),
    "suitcase": ("Valiz / Kutu", "direk"),
    "backpack": ("Çanta", "direk"),
    "potted plant": ("Saksı / Engel", "direk"),
    "stop sign": ("Dur Levhası", "direk"),
    "fire hydrant": ("Yangın Musluğu", "direk"),
    "traffic light": ("Trafik Işığı", "direk"),
    # Kendi eğitilen modeller için yaygın sınıf adları (İngilizce / Türkçe)
    "stairs": ("Merdiven", "basamak"), "stair": ("Merdiven", "basamak"),
    "step": ("Basamak", "basamak"), "steps": ("Basamak", "basamak"),
    "curb": ("Yüksek Bordür", "basamak"), "kerb": ("Yüksek Bordür", "basamak"),
    "basamak": ("Basamak", "basamak"), "merdiven": ("Merdiven", "basamak"), "bordur": ("Bordür", "basamak"),
    "pothole": ("Çukur", "cukur"), "hole": ("Çukur", "cukur"), "crack": ("Bozuk Zemin", "cukur"),
    "cukur": ("Çukur", "cukur"),
    "cone": ("Trafik Konisi", "yol_calismasi"), "traffic cone": ("Trafik Konisi", "yol_calismasi"),
    "barrier": ("Bariyer", "yol_calismasi"), "construction": ("Yol Çalışması", "yol_calismasi"),
    "yol_calismasi": ("Yol Çalışması", "yol_calismasi"),
    "pole": ("Direk", "direk"), "bollard": ("Bariyer Direği", "direk"), "direk": ("Direk", "direk"),
}


def label_for(cls_name: str) -> tuple[str, str]:
    key = cls_name.strip().lower()
    return LABELS.get(key, (cls_name, "direk"))


# ---------------------------------------------------------------------------
# Cihaz seçimi: NVIDIA (CUDA) → Apple (MPS) → CPU
# ---------------------------------------------------------------------------
def pick_device(requested: str) -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def device_label(device: str) -> str:
    import torch
    if device.startswith("cuda"):
        return "GPU (CUDA): " + torch.cuda.get_device_name(0)
    if device == "mps":
        return "GPU (Apple MPS)"
    return "CPU"


class Detector:
    """YOLOv8 modelini bir kez yükler; aynı anda tek çıkarım yapar (GPU için güvenli)."""

    def __init__(self, model_path: str, device: str, conf: float, imgsz: int):
        self.model = YOLO(model_path)
        self.device, self.conf, self.imgsz = device, conf, imgsz
        self.lock = threading.Lock()
        self.model.predict(np.zeros((480, 640, 3), np.uint8), device=device, imgsz=imgsz, verbose=False)  # ısınma

    def __call__(self, img: np.ndarray) -> tuple[list[dict], float]:
        with self.lock:
            t0 = time.perf_counter()
            res = self.model.predict(img, device=self.device, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
            ms = (time.perf_counter() - t0) * 1000
        h, w = img.shape[:2]
        dets = []
        if res.boxes is not None:
            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_name = res.names[int(box.cls[0])]
                tr, haz = label_for(cls_name)
                nx, ny, nw, nh = x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h
                cx = nx + nw / 2
                clock = "Saat 11" if cx < 0.38 else ("Saat 1" if cx > 0.62 else "Saat 12")
                dets.append({
                    "cls": cls_name, "label": tr, "type": haz, "conf": round(float(box.conf[0]), 3),
                    "bbox": [round(nx, 4), round(ny, 4), round(nw, 4), round(nh, 4)],
                    "clock": clock, "level": "crit" if nh > 0.48 else "warn",
                })
        # Önce yakın (kritik), sonra büyük kutular
        dets.sort(key=lambda d: (d["level"] != "crit", -(d["bbox"][2] * d["bbox"][3])))
        return dets, ms


class AlertState:
    """Haritaya işlemeden önce aynı engelin art arda en az 3 karede görülmesini bekler."""

    def __init__(self):
        self.type, self.n = None, 0

    def payload(self, dets: list[dict], ms: float) -> dict:
        alert = None
        if dets:
            top = dets[0]
            persons = sum(1 for d in dets if d["cls"] == "person")
            text = f'{top["clock"]} yönünde {top["label"]} algılandı' + (", çok yakın!" if top["level"] == "crit" else "")
            cand = top["type"]
            if top["cls"] == "person":
                cand = "kalabalik" if persons >= 3 else None
                if persons >= 3:
                    text = f'{top["clock"]} yönünde kalabalık, {persons} kişi'
            if cand and (top["level"] == "crit" or cand == "kalabalik"):
                self.n = self.n + 1 if self.type == cand else 1
                self.type = cand
            else:
                self.type, self.n = None, 0
            alert = {"level": top["level"], "text": text,
                     "autoHazard": cand if self.n >= 3 else None, "conf": top["conf"]}
        else:
            self.type, self.n = None, 0
        return {"type": "detections", "detections": dets, "alert": alert, "infer_ms": round(ms, 1)}


# ---------------------------------------------------------------------------
# İsteğe bağlı sunucu kamerası (--source): okuma + yayın
# ---------------------------------------------------------------------------
class CameraSource:
    def __init__(self, source: str, detector: Detector, loop: asyncio.AbstractEventLoop):
        self.source = int(source) if source.isdigit() else source
        self.detector, self.loop = detector, loop
        self.frame = None
        self.jpeg = None
        self.lock = threading.Lock()
        self.subscribers: set[asyncio.Queue] = set()
        self.state = AlertState()
        self.running = True
        threading.Thread(target=self._read_loop, daemon=True).start()
        threading.Thread(target=self._detect_loop, daemon=True).start()

    def _read_loop(self):
        while self.running:
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                print(f"[kamera] {self.source} açılamadı, 3 sn sonra tekrar denenecek…")
                time.sleep(3)
                continue
            print(f"[kamera] {self.source} açıldı")
            while self.running:
                ok, img = cap.read()
                if not ok:
                    print("[kamera] görüntü kesildi, yeniden bağlanılıyor…")
                    break
                ok2, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                with self.lock:
                    self.frame = img
                    if ok2:
                        self.jpeg = buf.tobytes()
            cap.release()
            time.sleep(1)

    def _detect_loop(self):
        last = None
        while self.running:
            with self.lock:
                img = self.frame
            if img is None or img is last:
                time.sleep(0.01)
                continue
            last = img
            dets, ms = self.detector(img)
            msg = json.dumps(self.state.payload(dets, ms), ensure_ascii=False)
            for q in list(self.subscribers):
                self.loop.call_soon_threadsafe(_put_latest, q, msg)

    def latest_jpeg(self):
        with self.lock:
            return self.jpeg


def _put_latest(q: asyncio.Queue, item):
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    q.put_nowait(item)


# ---------------------------------------------------------------------------
# Web uygulaması
# ---------------------------------------------------------------------------
def create_app(args) -> FastAPI:
    page = Path(__file__).resolve().parent.parent / "index.html"
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_app):
        device = pick_device(args.device)
        state["device"] = device
        state["device_label"] = device_label(device)
        print(f"Model yükleniyor: {args.model} → {state['device_label']}")
        state["detector"] = Detector(args.model, device, args.conf, args.imgsz)
        state["camera"] = CameraSource(args.source, state["detector"], asyncio.get_running_loop()) if args.source else None
        print_banner(args, state["device_label"])
        yield
        if state.get("camera"):
            state["camera"].running = False

    app = FastAPI(title="EngelsizRota Legion YOLOv8", lifespan=lifespan)

    @app.get("/")
    async def index():
        if page.exists():
            return FileResponse(page, headers={"Cache-Control": "no-store"})
        return JSONResponse({"error": "index.html bulunamadı (server.py, index.html'in yanındaki legion-server klasöründe olmalı)"}, 404)

    @app.get("/health")
    async def health():
        return {"ok": True, "model": args.model, "device": state.get("device_label"), "source": args.source or "tarayıcı kareleri"}

    @app.get("/capture")
    async def capture():
        cam = state.get("camera")
        jpg = cam.latest_jpeg() if cam else None
        if not jpg:
            return Response(status_code=404, content=b"kamera yok", headers={"Access-Control-Allow-Origin": "*"})
        return Response(jpg, media_type="image/jpeg", headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"})

    @app.get("/stream")
    async def stream():
        cam = state.get("camera")
        if not cam:
            return Response(status_code=404, content=b"--source verilmedi", headers={"Access-Control-Allow-Origin": "*"})

        async def gen():
            last = None
            while True:
                jpg = cam.latest_jpeg()
                if jpg is not None and jpg is not last:
                    last = jpg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
                await asyncio.sleep(1 / 20)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        detector: Detector = state["detector"]
        cam: CameraSource | None = state.get("camera")
        loop = asyncio.get_running_loop()
        alert_state = AlertState()
        latest = {"frame": None, "t": 0.0}
        new_frame = asyncio.Event()
        cam_q: asyncio.Queue = asyncio.Queue(maxsize=1)
        if cam:
            cam.subscribers.add(cam_q)
        await ws.send_text(json.dumps({"type": "hello", "model": Path(args.model).name, "device": state["device_label"],
                                       "source": args.source or "browser"}, ensure_ascii=False))

        async def reader():
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect()
                data = msg.get("bytes")
                if data:  # tarayıcıdan JPEG kare
                    latest["frame"], latest["t"] = data, time.time()
                    new_frame.set()

        async def worker():
            while True:
                await new_frame.wait()
                new_frame.clear()
                data, latest["frame"] = latest["frame"], None
                if not data:
                    continue
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                dets, ms = await loop.run_in_executor(None, detector, img)
                await ws.send_text(json.dumps(alert_state.payload(dets, ms), ensure_ascii=False))

        async def forward_camera():
            while True:
                msg = await cam_q.get()
                if time.time() - latest["t"] > 2:  # tarayıcı kare göndermiyorsa sunucu kamerasını yayınla
                    await ws.send_text(msg)

        tasks = [asyncio.create_task(reader()), asyncio.create_task(worker())]
        if cam:
            tasks.append(asyncio.create_task(forward_camera()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                t.result()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for t in tasks:
                t.cancel()
            if cam:
                cam.subscribers.discard(cam_q)

    return app


def lan_ip() -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # paket gönderilmez; yalnızca yerel IP'yi öğrenmek için
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


def print_banner(args, dev_label: str):
    ip = lan_ip()
    print("\n" + "=" * 64)
    print(" EngelsizRota · Legion YOLOv8 sunucusu hazır")
    print(f"  Model : {args.model}")
    print(f"  Donanım: {dev_label}")
    print(f"  Kaynak: {args.source or 'tarayıcıdan gelen kareler'}")
    print(f"  Bu bilgisayarda : http://localhost:{args.port}   (WebSocket: ws://localhost:{args.port}/ws)")
    if ip:
        print(f"  Aynı ağdaki cihazlar: http://{ip}:{args.port}   (WebSocket: ws://{ip}:{args.port}/ws)")
    if args.source:
        print(f"  Kamera akışı : http://localhost:{args.port}/stream")
    print("=" * 64 + "\n")


def main():
    ap = argparse.ArgumentParser(description="EngelsizRota Legion YOLOv8 sunucusu")
    ap.add_argument("--model", default="yolov8n.pt", help="YOLOv8 ağırlıkları (ör. yolov8n.pt, yolov8s.pt, best.pt)")
    ap.add_argument("--device", default="auto", help="auto | cuda:0 | mps | cpu")
    ap.add_argument("--conf", type=float, default=0.5, help="en düşük güven eşiği (0-1)")
    ap.add_argument("--imgsz", type=int, default=640, help="model giriş boyutu")
    ap.add_argument("--source", default=None, help="isteğe bağlı: 0 (webcam) veya Deneyap URL'si")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(create_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
