"""Real-time vehicle detection & ByteTrack tracking using exported OpenVINO YOLO26n."""

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "yolo_runs" / "ods_new_yolo26n_640" / "weights"

MODEL_PATHS = {
    "fp32": WEIGHTS_DIR / "best_openvino_model",
    "int8": WEIGHTS_DIR / "best_int8_openvino_model",
    "pt": WEIGHTS_DIR / "best.pt",
}


def resolve_model(model_arg: str) -> Path:
    """Resolve a model shorthand ('fp32', 'int8', 'pt') or explicit path."""
    if model_arg in MODEL_PATHS:
        p = MODEL_PATHS[model_arg]
    else:
        p = Path(model_arg)
    if not p.exists():
        raise FileNotFoundError(f"Model not found: {p}")
    return p


def run_benchmark_images(model: YOLO, image_dir: Path, imgsz: int, conf: float, limit: int) -> None:
    """Benchmark OpenVINO inference latency on a folder of test images."""
    images = sorted(image_dir.glob("*.jpg"))[:limit]
    if not images:
        raise FileNotFoundError(f"No .jpg images found in {image_dir}")

    # Warmup pass so OpenVINO compilation is excluded from FPS
    warmup_img = cv2.imread(str(images[0]))
    model.predict(warmup_img, imgsz=imgsz, conf=conf, verbose=False)

    t0 = time.perf_counter()
    total_boxes = 0
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        res = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
        total_boxes += len(res.boxes)
    elapsed = time.perf_counter() - t0
    fps = len(images) / max(elapsed, 1e-9)
    print(f"Image benchmark: {len(images)} frames in {elapsed:.2f}s -> {fps:.2f} FPS ({1000 / fps:.1f} ms/frame), {total_boxes} detections")


def run_video_tracking(
    model: YOLO,
    source: str,
    imgsz: int,
    conf: float,
    show: bool,
    save_path: str | None,
    max_frames: int,
) -> None:
    """Run OpenCV video loop with YOLO + ByteTrack and live FPS overlay."""
    cap_src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    if save_path:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps_out, (w, h))

    seen_ids: dict[str, set[int]] = defaultdict(set)
    frame_count = 0
    t_start = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            results = model.track(
                frame,
                imgsz=imgsz,
                conf=conf,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0

            # Start overall timer after first frame warmup
            if t_start is None:
                t_start = time.perf_counter()
            else:
                frame_count += 1

            res = results[0]
            annotated = res.plot()

            if res.boxes is not None and res.boxes.id is not None:
                cls_ids = res.boxes.cls.int().tolist()
                track_ids = res.boxes.id.int().tolist()
                for cid, tid in zip(cls_ids, track_ids):
                    cname = model.names.get(cid, str(cid))
                    seen_ids[cname].add(tid)

            inst_fps = 1000.0 / max(infer_ms, 1e-6)
            total_unique = sum(len(v) for v in seen_ids.values())
            cv2.putText(
                annotated,
                f"FPS: {inst_fps:.1f} ({infer_ms:.1f} ms) | Unique Tracks: {total_unique}",
                (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(annotated)

            if show:
                cv2.imshow("Vehicle Detection + ByteTrack", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if max_frames > 0 and (frame_count + 1) >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    if t_start is not None and frame_count > 0:
        elapsed = time.perf_counter() - t_start
        avg_fps = frame_count / max(elapsed, 1e-9)
        print(f"Average FPS (excluding warmup): {avg_fps:.2f} FPS ({frame_count} frames in {elapsed:.2f}s)")
    if seen_ids:
        summary = Counter({k: len(v) for k, v in seen_ids.items()})
        print("Unique tracked objects by class:", dict(summary.most_common()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenVINO vehicle detection & ByteTrack.")
    parser.add_argument("--model", default="fp32", help="Model key (fp32, int8, pt) or path")
    parser.add_argument("--source", default="benchmark", help="Video path, webcam index ('0'), or 'benchmark'")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--save", default=None, help="Optional output .mp4 path")
    parser.add_argument("--no-show", action="store_true", help="Disable OpenCV preview window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = all)")
    parser.add_argument("--bench-limit", type=int, default=30, help="Images to use in 'benchmark' mode")
    args = parser.parse_args()

    model_path = resolve_model(args.model)
    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path), task="detect")

    if args.source == "benchmark":
        test_dir = BASE_DIR / "ODS_New" / "test" / "images"
        run_benchmark_images(model, test_dir, args.imgsz, args.conf, args.bench_limit)
    else:
        run_video_tracking(
            model=model,
            source=args.source,
            imgsz=args.imgsz,
            conf=args.conf,
            show=not args.no_show,
            save_path=args.save,
            max_frames=args.max_frames,
        )


if __name__ == "__main__":
    main()
