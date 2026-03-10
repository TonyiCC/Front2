# app/worker.py
import os, time, threading, queue
from datetime import datetime
from collections import defaultdict

import numpy as np
import cv2
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "0"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# --------- Utilidades compartidas ----------
def now_iso():
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")

def shrink_rect_polygon(poly_pts, inset):
    (x1,y1),(x2,y2),(x3,y3),(x4,y4) = poly_pts
    xmin = min(x1,x2,x3,x4); xmax = max(x1,x2,x3,x4)
    ymin = min(y1,y2,y3,y4); ymax = max(y1,y2,y3,y4)
    xmin += inset; ymin += inset
    xmax -= inset; ymax -= inset
    if xmin >= xmax or ymin >= ymax:
        xmin = min(x1,x2,x3,x4); xmax = max(x1,x2,x3,x4)
        ymin = min(y1,y2,y3,y4); ymax = max(y1,y2,y3,y4)
    return [(xmin,ymin),(xmax,ymin),(xmax,ymax),(xmin,ymax)]

def box_center(xyxy):
    x1, y1, x2, y2 = map(float, xyxy)
    return (0.5*(x1+x2), 0.5*(y1+y2))

def draw_lanes(frame, lanes):
    for lane in lanes:
        appr = np.array(lane.approach_poly.exterior.coords, dtype=np.int32)
        svc = np.array(lane.service_pts, dtype=np.int32)
        cv2.polylines(frame, [appr], True, (0,255,255), 3)
        cv2.polylines(frame, [svc], True, (0,255,0), 1, lineType=cv2.LINE_AA)
        x, y = svc[0]
        cv2.putText(frame, lane.lane_id, (x+5, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv2.LINE_AA)

# --------- Lógica simple de carril (ENTER/EXIT base) ----------
ENTER_HITS       = 3
PREPARE_SEC      = 1.5
EXIT_GRACE_SEC   = 6.0
SERVICE_INSET_PX = 30

CLASSES = [2,3,5,7]  # car, motorbike, bus, truck

class LaneState:
    def __init__(self, lane_id, approach_pts):
        self.lane_id = lane_id
        self.approach_poly = Polygon(approach_pts)
        self.service_pts = shrink_rect_polygon(approach_pts, SERVICE_INSET_PX)
        self.service_poly = Polygon(self.service_pts)

        self.occupied = False
        self.enter_hits = 0
        self.entered_at = None
        self.last_service_seen = 0.0
        self.occupant_id = None

        self.track_state = defaultdict(lambda: {"in_approach": False, "since": None, "in_service": False})

    def update(self, now_t, tracks_xyxy, tracks_id):
        inside_service_ids = set()
        if tracks_id:
            for tid, bb in zip(tracks_id, tracks_xyxy):
                cx, cy = box_center(bb)
                p = Point(cx, cy)

                st = self.track_state[tid]
                in_approach = self.approach_poly.contains(p)
                if in_approach:
                    if not st["in_approach"]:
                        st["in_approach"] = True
                        st["since"] = now_t if st["since"] is None else st["since"]
                else:
                    st["in_approach"] = False
                    st["since"] = None if not st["in_service"] else st["since"]

                in_service = self.service_poly.contains(p)
                st["in_service"] = in_service
                if in_service:
                    inside_service_ids.add(tid)

        if inside_service_ids:
            self.last_service_seen = now_t

        if not self.occupied and inside_service_ids:
            # prioriza el que lleva tiempo en approach
            candidate_tid = None
            for tid in inside_service_ids:
                st = self.track_state[tid]
                if st["since"] is not None and (now_t - st["since"]) >= PREPARE_SEC:
                    candidate_tid = tid; break
            if candidate_tid is None:
                self.enter_hits = 0
            else:
                self.enter_hits += 1
                if self.enter_hits >= ENTER_HITS:
                    self.occupied = True
                    self.entered_at = now_t
                    self.occupant_id = candidate_tid
                    print(f"[{now_iso()}] ➜ ENTER {self.lane_id} (track={candidate_tid})")
        else:
            self.enter_hits = 0

        if self.occupied and (now_t - self.last_service_seen) >= EXIT_GRACE_SEC:
            dur = (now_t - self.entered_at) if self.entered_at else 0.0
            print(f"[{now_iso()}] ◀ EXIT  {self.lane_id} (track={self.occupant_id}, {dur:.1f}s)")
            self.occupied = False
            self.enter_hits = 0
            self.occupant_id = None
            self.entered_at = None

# --------- Proceso worker ----------
def worker_main(stream_id: str, cfg: dict, cmd_q, shared_frames, log_dir="/opt/lanes-app/log"):
    """
    cmd_q: multiprocessing.Queue con dicts {"cmd": "apply", "cfg": {...}} o {"cmd":"stop"}
    shared_frames: multiprocessing.Manager().dict(); escribimos bytes JPEG en shared_frames[stream_id]
    """
    os.makedirs(log_dir, exist_ok=True)
    lanes_cfg = cfg.get("lanes", [])
    rtsp = cfg["rtsp_url"]
    imgsz = int(cfg.get("imgsz", 640))
    vid_stride = int(cfg.get("vid_stride", 5))
    stream_buffer = bool(cfg.get("stream_buffer", False))
    tracker = cfg.get("tracker", "bytetrack.yaml")
    stream_fps = int(cfg.get("stream_fps", 20))
    min_period = 1.0/float(max(1,stream_fps))

    model = YOLO("yolov8n.pt")
    print(f"[{now_iso()}] Worker {stream_id} iniciando: {rtsp}")

    def make_lanes(lcfg):
        return [LaneState(x["id"], x["polygon"]) for x in lcfg]

    lanes = make_lanes(lanes_cfg)

    def apply_new(new_cfg):
        nonlocal lanes_cfg, rtsp, imgsz, vid_stride, stream_buffer, tracker, stream_fps, min_period, lanes
        lanes_cfg = new_cfg.get("lanes", lanes_cfg)
        lanes = make_lanes(lanes_cfg)
        # Si cambia RTSP u otros parámetros, reiniciamos el stream (se detecta al recrear generator)
        rtsp = new_cfg.get("rtsp_url", rtsp)
        imgsz = int(new_cfg.get("imgsz", imgsz))
        vid_stride = int(new_cfg.get("vid_stride", vid_stride))
        stream_buffer = bool(new_cfg.get("stream_buffer", stream_buffer))
        tracker = new_cfg.get("tracker", tracker)
        stream_fps = int(new_cfg.get("stream_fps", stream_fps))
        min_period = 1.0/float(max(1,stream_fps))
        print(f"[{now_iso()}] Worker {stream_id} APPLY lanes={len(lanes_cfg)} rtsp={rtsp}")

    while True:
        try:
            stream = model.track(
                source=rtsp,
                tracker=tracker,
                classes=CLASSES,
                imgsz=imgsz,
                vid_stride=vid_stride,
                stream=True,
                stream_buffer=stream_buffer,
                persist=True,
                conf=0.25,
                iou=0.5,
                verbose=False
            )
            last_push = 0.0

            for res in stream:
                # mensajes de control no bloqueantes
                try:
                    while True:
                        msg = cmd_q.get_nowait()
                        if msg.get("cmd") == "apply":
                            apply_new(msg["cfg"])
                            # Para aplicar a un stream de ultralytics, rompemos el for y recreamos
                            raise StopIteration
                        elif msg.get("cmd") == "stop":
                            print(f"[{now_iso()}] Worker {stream_id} STOP")
                            return
                except queue.Empty:
                    pass

                now_t = time.time()
                boxes = res.boxes
                if boxes is None or boxes.id is None:
                    ids = []
                    xyxy = np.zeros((0,4))
                else:
                    ids = boxes.id.int().tolist()
                    xyxy = boxes.xyxy.cpu().numpy()

                for lane in lanes:
                    lane.update(now_t, xyxy, ids)

                frame = res.plot()
                draw_lanes(frame, lanes)

                # ritmo de salida + JPEG
                if now_t - last_push < min_period:
                    time.sleep(max(0.0, min_period - (now_t - last_push)))
                last_push = time.time()
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    shared_frames[stream_id] = buf.tobytes()

        except StopIteration:
            # re-crear stream con nueva config
            continue
        except Exception as e:
            print(f"[{now_iso()}] Worker {stream_id} ERROR: {e}")
            time.sleep(2)  # backoff y reintentar
            