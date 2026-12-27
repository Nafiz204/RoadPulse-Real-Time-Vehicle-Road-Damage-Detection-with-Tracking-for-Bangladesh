"""FastAPI web UI backend for OpenVINO Vehicle + Road-Damage detection & dual ByteTrack."""

import shutil
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR = BASE_DIR / "uploads"
for d in (STATIC_DIR, OUTPUT_DIR, UPLOAD_DIR):
    d.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}

WEIGHTS_MAP = {
    "vehicles": {
        "int8": BASE_DIR / "models" / "vehicle_bd_yolo26n" / "weights" / "best_int8_openvino_model",
        "fp32": BASE_DIR / "models" / "vehicle_bd_yolo26n" / "weights" / "best_openvino_model",
        "pt": BASE_DIR / "models" / "vehicle_bd_yolo26n" / "weights" / "best.pt",
    },
    "unified_rdd_kaggle": {
        "int8": BASE_DIR / "models" / "road_damage_unified_yolo26n" / "best_int8_openvino_model",
        "fp32": BASE_DIR / "models" / "road_damage_unified_yolo26n" / "best_openvino_model",
        "pt": BASE_DIR / "models" / "road_damage_unified_yolo26n" / "best.pt",
    },
}

SAMPLE_DIRS = {
    "sample_damage": BASE_DIR / "Bangladesh Road Damage Detection Dataset" / "Bangladesh-Road-Damage-Dataset" / "test" / "images",
    "sample_vehicles": BASE_DIR / "ODS_New" / "test" / "images",
}

app = FastAPI(title="Bangladesh Road Vehicle & Road-Damage Detection")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_model_cache: dict[tuple[str, str], YOLO] = {}
_state_lock = threading.Lock()
_state = {
    "running": False,
    "stop_requested": False,
    "pipeline_mode": "damage",
    "vehicle_source_model": "vehicles",
    "damage_source_model": "unified_rdd_kaggle",
    "precision": "int8",
    "source_type": "sample_damage",
    "source_path": "",
    "veh_conf": 0.35,
    "dmg_conf": 0.25,
    "track": True,
    "dmg_roi": False,
    "fps": 0.0,
    "infer_ms": 0.0,
    "frame_idx": 0,
    "total_frames": 0,
    "class_counts": {},
    "vehicle_counts": {},
    "damage_counts": {},
    "total_unique": 0,
    "output_file": None,
    "error": None,
}


def get_model(domain: str, precision: str) -> YOLO:
    """Load and cache OpenVINO or PyTorch YOLO model for 'vehicles' or 'damage'."""
    key = (domain, precision)
    if key not in _model_cache:
        path = WEIGHTS_MAP[domain][precision]
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")
        _model_cache[key] = YOLO(str(path), task="detect")
    return _model_cache[key]


def reset_tracker(model: YOLO) -> None:
    """Clear Ultralytics ByteTrack state between runs."""
    if hasattr(model, "predictor") and model.predictor is not None:
        if hasattr(model.predictor, "trackers"):
            delattr(model.predictor, "trackers")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.post("/api/upload")
def upload_video(file: UploadFile = File(...)) -> dict:
    """Save a user-selected video file to uploads/ and return its local path."""
    filename = Path(file.filename or "video.mp4").name
    dest = UPLOAD_DIR / filename
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return {"path": str(dest.resolve()), "filename": filename}


@app.post("/api/start")
def start_stream(
    pipeline_mode: str = Form("damage"),
    vehicle_source_model: str = Form("vehicles"),
    damage_source_model: str = Form("unified_rdd_kaggle"),
    precision: str = Form("int8"),
    source_type: str = Form("sample_damage"),
    local_path: str = Form(""),
    veh_conf: float = Form(0.35),
    dmg_conf: float = Form(0.25),
    track: bool = Form(True),
    dmg_roi: bool = Form(False),
) -> dict:
    if source_type == "local":
        cleaned = local_path.strip().strip('"').strip("'")
        if not cleaned or not Path(cleaned).is_file():
            raise HTTPException(status_code=404, detail=f"Video file not found: {cleaned or '(empty)'}")
        src_path = cleaned
    elif source_type == "webcam":
        src_path = "0"
    else:
        sample_dir = SAMPLE_DIRS.get(source_type, SAMPLE_DIRS["sample_damage"])
        if not sample_dir.exists():
            raise HTTPException(status_code=404, detail=f"Sample folder not found: {sample_dir}")
        src_path = str(sample_dir)

    with _state_lock:
        _state.update({
            "running": True,
            "stop_requested": False,
            "pipeline_mode": pipeline_mode,
            "vehicle_source_model": vehicle_source_model if vehicle_source_model in ("vehicles",) else "vehicles",
            "damage_source_model": damage_source_model if damage_source_model in ("unified_rdd_kaggle",) else "unified_rdd_kaggle",
            "precision": precision,
            "source_type": source_type,
            "source_path": src_path,
            "veh_conf": float(veh_conf),
            "dmg_conf": float(dmg_conf),
            "track": bool(track),
            "dmg_roi": bool(dmg_roi),
            "fps": 0.0,
            "infer_ms": 0.0,
            "frame_idx": 0,
            "total_frames": 0,
            "class_counts": {},
            "vehicle_counts": {},
            "damage_counts": {},
            "total_unique": 0,
            "output_file": None,
            "error": None,
        })
    return {"status": "started"}


@app.post("/api/stop")
def stop_stream() -> dict:
    with _state_lock:
        _state["stop_requested"] = True
        _state["running"] = False
    return {"status": "stopped"}


@app.get("/api/stats")
def get_stats() -> dict:
    with _state_lock:
        return dict(_state)


@app.get("/api/download")
def download_output() -> FileResponse:
    with _state_lock:
        out = _state.get("output_file")
    if not out or not Path(out).exists():
        raise HTTPException(status_code=404, detail="No processed video available yet.")
    return FileResponse(out, media_type="video/mp4", filename=Path(out).name)


def _iter_frames(source_type: str, source_path: str):
    """Yield (frame, total_frames, fps_hint) from sample images, local video, or webcam."""
    if source_type.startswith("sample_"):
        imgs = sorted(Path(source_path).glob("*"))[:140]
        total = len(imgs)
        for p in imgs:
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            frame = cv2.imread(str(p))
            if frame is not None:
                yield frame, total, 10.0
                time.sleep(0.08)
        return

    cap_src = 0 if source_type == "webcam" else source_path
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if source_type == "local" else 0
    fps_hint = cap.get(cv2.CAP_PROP_FPS) or 25.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, total, fps_hint
    finally:
        cap.release()


def _run_branch(
    model: YOLO,
    img,
    conf: float,
    use_track: bool,
    y_offset: int,
    color_bgr: tuple[int, int, int],
    canvas,
    seen_ids: dict[str, set[int]],
    frame_counts: Counter,
    label_prefix: str = "",
) -> None:
    """Run one detection/tracking branch and draw boxes onto canvas."""
    if use_track:
        res = model.track(img, imgsz=640, conf=conf, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
    else:
        res = model.predict(img, imgsz=640, conf=conf, verbose=False)[0]

    if res.boxes is None or len(res.boxes) == 0:
        return

    cls_ids = res.boxes.cls.int().tolist()
    confs = res.boxes.conf.tolist()
    xyxys = res.boxes.xyxy.int().tolist()
    track_ids = res.boxes.id.int().tolist() if res.boxes.id is not None else [None] * len(cls_ids)

    for cid, score, (x1, y1, x2, y2), tid in zip(cls_ids, confs, xyxys, track_ids):
        y1 += y_offset
        y2 += y_offset
        cname = f"{label_prefix}{model.names.get(cid, str(cid))}"
        frame_counts[cname] += 1
        if tid is not None:
            seen_ids[cname].add(tid)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, 2)
        tag = f"#{tid} {cname} {score:.2f}" if tid is not None else f"{cname} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), color_bgr, -1)
        cv2.putText(canvas, tag, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def _generate_mjpeg():
    with _state_lock:
        mode = _state["pipeline_mode"]
        veh_key = _state["vehicle_source_model"]
        dmg_key = _state["damage_source_model"]
        precision = _state["precision"]
        source_type = _state["source_type"]
        source_path = _state["source_path"]
        veh_conf = _state["veh_conf"]
        dmg_conf = _state["dmg_conf"]
        use_track = _state["track"] and not source_type.startswith("sample_")
        dmg_roi = _state["dmg_roi"]

    veh_model = get_model(veh_key, precision) if mode in ("vehicles", "both") else None
    dmg_model = get_model(dmg_key, precision) if mode in ("damage", "both") else None
    if veh_model:
        reset_tracker(veh_model)
    if dmg_model:
        reset_tracker(dmg_model)

    veh_seen_ids: dict[str, set[int]] = defaultdict(set)
    dmg_seen_ids: dict[str, set[int]] = defaultdict(set)
    veh_frame_counts: Counter = Counter()
    dmg_frame_counts: Counter = Counter()
    writer = None
    out_path = None

    try:
        for idx, (frame, total_frames, fps_hint) in enumerate(_iter_frames(source_type, source_path), start=1):
            with _state_lock:
                if _state["stop_requested"]:
                    break

            canvas = frame.copy()
            veh_frame_counts.clear()
            dmg_frame_counts.clear()
            h, w = frame.shape[:2]

            t0 = time.perf_counter()
            if veh_model is not None:
                _run_branch(
                    veh_model, frame, veh_conf, use_track, 0,
                    (246, 130, 59), canvas, veh_seen_ids, veh_frame_counts,
                )
            if dmg_model is not None:
                y_off = int(h * 0.45) if dmg_roi else 0
                dmg_crop = frame[y_off:, :] if dmg_roi else frame
                if dmg_roi:
                    cv2.line(canvas, (0, y_off), (w, y_off), (0, 165, 255), 1, cv2.LINE_AA)
                _run_branch(
                    dmg_model, dmg_crop, dmg_conf, use_track, y_off,
                    (40, 70, 255), canvas, dmg_seen_ids, dmg_frame_counts,
                )
            infer_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(infer_ms, 1e-6)

            if source_type == "local" and writer is None:
                out_path = OUTPUT_DIR / f"tracked_{Path(source_path).stem}_{mode}_{precision}.mp4"
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_hint, (w, h))

            if writer is not None:
                writer.write(canvas)

            veh_out = {k: len(v) for k, v in veh_seen_ids.items()} if veh_seen_ids else dict(veh_frame_counts)
            dmg_out = {k: len(v) for k, v in dmg_seen_ids.items()} if dmg_seen_ids else dict(dmg_frame_counts)
            counts_out = {**veh_out, **dmg_out}
            total_unique = (
                sum(len(v) for v in veh_seen_ids.values()) + sum(len(v) for v in dmg_seen_ids.values())
                if (veh_seen_ids or dmg_seen_ids)
                else (sum(veh_frame_counts.values()) + sum(dmg_frame_counts.values()))
            )
            with _state_lock:
                _state["fps"] = round(fps, 1)
                _state["infer_ms"] = round(infer_ms, 1)
                _state["frame_idx"] = idx
                _state["total_frames"] = total_frames
                _state["class_counts"] = dict(sorted(counts_out.items(), key=lambda x: -x[1]))
                _state["vehicle_counts"] = dict(sorted(veh_out.items(), key=lambda x: -x[1]))
                _state["damage_counts"] = dict(sorted(dmg_out.items(), key=lambda x: -x[1]))
                _state["total_unique"] = total_unique
                if out_path is not None:
                    _state["output_file"] = str(out_path)

            ok, jpg = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok:
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
    except Exception as exc:
        with _state_lock:
            _state["error"] = str(exc)
    finally:
        if writer is not None:
            writer.release()
        with _state_lock:
            _state["running"] = False


@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    return StreamingResponse(_generate_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
