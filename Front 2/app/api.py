# app/api.py
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
import io, json, os, time, multiprocessing as mp
import cv2
from typing import Any

from app.worker import worker_main

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(os.path.dirname(APP_DIR), "config.json")

app = FastAPI(title="Lanes Backend", version="0.1")

# ---- Estado en memoria ----
MANAGER = mp.Manager()
SHARED_FRAMES = MANAGER.dict()      # stream_id -> bytes JPEG
STATE = {
    "streams": {},                  # id -> cfg
    "workers": {}                   # id -> {"p": Process, "q": Queue}
}

# ---- Modelos ----
class Lane(BaseModel):
    id: str = Field(..., examples=["L1"])
    polygon: list[tuple[int,int]] = Field(..., min_items=4, max_items=4)

class StreamCreate(BaseModel):
    name: str
    rtsp_url: str

class StreamUpdate(BaseModel):
    name: str | None = None
    rtsp_url: str | None = None
    lanes: list[Lane] | None = None
    imgsz: int | None = None
    vid_stride: int | None = None
    stream_buffer: bool | None = None
    tracker: str | None = None
    stream_fps: int | None = None

# ---- Persistencia ----
def load_state():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as fh:
            data = json.load(fh)
            STATE["streams"] = data.get("streams", {})
    else:
        save_state()

def save_state():
    data = {"streams": STATE["streams"]}
    tmp = DATA_FILE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, DATA_FILE)

load_state()

# ---- Helpers ----
def normalize_lanes(lanes_any: list[Any]):
    """
    Acepta lanes como lista de dicts o modelos. Devuelve
    [{"id": str, "polygon": [[x,y],... 4 pts int]]]
    """
    if not isinstance(lanes_any, list):
        raise HTTPException(422, "lanes must be a list")
    norm = []
    for ln in lanes_any:
        # soporta dict o BaseModel
        if hasattr(ln, "model_dump"):
            ln = ln.model_dump()
        if not isinstance(ln, dict):
            raise HTTPException(422, f"invalid lane payload: {ln}")
        lid = (ln.get("id") or "").strip()
        poly = ln.get("polygon")
        if not lid or not isinstance(poly, (list, tuple)) or len(poly) != 4:
            raise HTTPException(422, f"invalid lane: {ln}")
        pts = []
        for p in poly:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise HTTPException(422, f"invalid point in {lid}: {p}")
            try:
                x = int(round(float(p[0]))); y = int(round(float(p[1])))
            except Exception:
                raise HTTPException(422, f"non-numeric point in {lid}: {p}")
            pts.append([x, y])
        norm.append({"id": lid, "polygon": pts})
    return norm

def next_id():
    i = 1
    used = set(STATE["streams"].keys())
    while str(i) in used: i += 1
    return str(i)

def ensure_worker(sid: str):
    if sid in STATE["workers"]:
        return STATE["workers"][sid]["q"]
    cfg = STATE["streams"].get(sid)
    if not cfg:
        raise HTTPException(404, "stream not found")
    q = mp.Queue()
    p = mp.Process(target=worker_main, args=(sid, cfg, q, SHARED_FRAMES), daemon=True)
    p.start()
    STATE["workers"][sid] = {"p": p, "q": q}
    return q

# ---- Endpoints ----
@app.post("/streams")
def create_stream(s: StreamCreate):
    sid = next_id()
    STATE["streams"][sid] = {
        "id": sid,
        "name": s.name,
        "rtsp_url": s.rtsp_url,
        "lanes": [],
        "imgsz": 640,
        "vid_stride": 5,
        "stream_buffer": False,
        "tracker": "bytetrack.yaml",
        "stream_fps": 20
    }
    save_state()
    return STATE["streams"][sid]

@app.get("/streams")
def list_streams():
    return list(STATE["streams"].values())

@app.get("/streams/{sid}")
def get_stream(sid: str):
    cfg = STATE["streams"].get(sid)
    if not cfg: raise HTTPException(404)
    return cfg

@app.post("/streams/{sid}/stop")
def stop_stream(sid: str):
    w = STATE["workers"].pop(sid, None)
    if not w:
        raise HTTPException(404, "worker not running")
    w["q"].put({"cmd": "stop"})
    w["p"].join(timeout=3)
    SHARED_FRAMES.pop(sid, None)
    return {"ok": True}

@app.put("/streams/{sid}")
def update_stream(sid: str, upd: StreamUpdate):
    cfg = STATE["streams"].get(sid)
    if not cfg:
        raise HTTPException(404)
    data = upd.model_dump(exclude_unset=True)
    if "lanes" in data:
        data["lanes"] = normalize_lanes(data["lanes"])
    cfg.update(data)
    save_state()
    return cfg

@app.put("/streams/{sid}/lanes")
def set_lanes_simple(sid: str, payload: dict[str, Any]):
    cfg = STATE["streams"].get(sid)
    if not cfg:
        raise HTTPException(404)
    lanes_in = payload.get("lanes", [])
    cfg["lanes"] = normalize_lanes(lanes_in)
    save_state()
    return {"ok": True, "lanes": cfg["lanes"]}

@app.delete("/streams/{sid}")
def delete_stream(sid: str):
    if sid not in STATE["streams"]: raise HTTPException(404)
    # parar worker si existe
    w = STATE["workers"].pop(sid, None)
    if w:
        w["q"].put({"cmd": "stop"})
        w["p"].join(timeout=3)
    STATE["streams"].pop(sid)
    SHARED_FRAMES.pop(sid, None)
    save_state()
    return {"ok": True}

@app.post("/streams/{sid}/apply")
def apply_stream(sid: str):
    cfg = STATE["streams"].get(sid)
    if not cfg: raise HTTPException(404)
    q = ensure_worker(sid)
    q.put({"cmd": "apply", "cfg": cfg})
    return {"ok": True}

@app.get("/streams/{sid}/snapshot")
def snapshot(sid: str):
    cfg = STATE["streams"].get(sid)
    if not cfg:
        raise HTTPException(404, "stream not found")

    import subprocess, tempfile, io, os

    tmpfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    tmpfile.close()

    cmd = [
        "ffmpeg",
        "-rtsp_transport", "tcp",       # fuerza TCP
        "-i", cfg["rtsp_url"],          # tu stream
        "-frames:v", "1",               # solo un frame
        "-q:v", "2",
        "-y", tmpfile.name
    ]

    try:
        subprocess.run(cmd, capture_output=True, timeout=10, check=True)
    except subprocess.CalledProcessError as e:
        raise HTTPException(503, f"ffmpeg error: {e.stderr.decode(errors='ignore')}")
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "ffmpeg timeout")

    with open(tmpfile.name, "rb") as fh:
        data = fh.read()
    os.remove(tmpfile.name)

    return StreamingResponse(io.BytesIO(data), media_type="image/jpeg")

@app.get("/streams/{sid}/mjpeg")
def mjpeg(sid: str):
    if sid not in STATE["streams"]: raise HTTPException(404)

    def gen():
        boundary = b"--frame"
        last = 0
        while True:
            frame = SHARED_FRAMES.get(sid, None)
            if frame is None:
                time.sleep(0.05)
                continue
            if frame != last:
                yield boundary + b"\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n"
                last = frame
            else:
                time.sleep(0.02)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

# --- servir la UI estática bajo /ui ---
from fastapi.staticfiles import StaticFiles
import os as _os
STATIC_DIR = _os.path.join(_os.path.dirname(__file__), "static")
if not _os.path.isdir(STATIC_DIR):
    _os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
    