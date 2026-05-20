import argparse
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import mlflow
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

# >>> EDIT THIS to switch models between runs <<<
MODEL_PATH = ROOT / "downloaded_weights" / "model_1.pt"

DEFAULT_WEIGHTS = MODEL_PATH
DEFAULT_SOURCE  = ROOT / "unseen_test_set" / "main2_1.mp4"


def parse_args():
    p = argparse.ArgumentParser(description="Track cricket balls in a video file or RTSP stream")
    p.add_argument("--source", default=str(DEFAULT_SOURCE),
                   help=f"video file path or rtsp://... URL (default: {DEFAULT_SOURCE.relative_to(ROOT)})")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0", help="'0', '0,1', or 'cpu'")
    p.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    p.add_argument("--max-frames", type=int, default=None, help="stop after N frames (useful for live RTSP)")
    p.add_argument("--save", action="store_true", help="save annotated video to --output")
    p.add_argument("--output", default=None, help="output mp4 path (default: <source-stem>_tracked.mp4)")
    p.add_argument("--show", action="store_true", help="display live window (X11 only)")
    p.add_argument("--mlflow", action="store_true", help="log this run to MLflow")
    p.add_argument("--mlflow-uri", default=str(ROOT / "mlruns"))
    p.add_argument("--mlflow-experiment", default="cricket_ball_tracking")
    p.add_argument("--mlflow-run-name", default=None)
    return p.parse_args()

def is_stream(src: str) -> bool:
    return src.startswith(("rtsp://", "rtmp://", "http://", "https://"))


def open_capture(source: str) -> cv2.VideoCapture:
    if is_stream(source):
        # FFMPEG backend handles RTSP best on Linux
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")
    return cap


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found at {weights}. Train first or pass --weights.")

    cap = open_capture(args.source)
    src_fps    = cap.get(cv2.CAP_PROP_FPS) or 0.0
    src_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    is_rtsp    = is_stream(args.source)

    print(f"\n=== source ===")
    print(f"  path         : {args.source}")
    print(f"  type         : {'stream' if is_rtsp else 'file'}")
    print(f"  resolution   : {src_w}x{src_h}")
    print(f"  reported fps : {src_fps:.2f}")
    print(f"  total frames : {'unknown (stream)' if is_rtsp else src_frames}")

    out_path = None
    writer = None
    if args.save:
        stem = "stream" if is_rtsp else Path(args.source).stem
        out_path = Path(args.output) if args.output else ROOT / "runs" / f"{stem}_tracked.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_fps = src_fps if src_fps > 0 else 30.0
        writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (src_w, src_h))

    model = YOLO(str(weights))

    if args.mlflow:
        uri = args.mlflow_uri if "://" in args.mlflow_uri else Path(args.mlflow_uri).resolve().as_uri()
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(args.mlflow_experiment)
        mlflow.start_run(run_name=args.mlflow_run_name)
        mlflow.log_params({
            "weights":  str(weights),
            "source":   args.source,
            "tracker":  args.tracker,
            "conf":     args.conf,
            "iou":      args.iou,
            "imgsz":    args.imgsz,
            "device":   args.device,
            "src_fps":  src_fps,
            "src_w":    src_w,
            "src_h":    src_h,
        })

    # Counters
    n_frames        = 0
    n_detections    = 0
    sum_conf        = 0.0
    inference_ms    = []        # per-frame inference latency
    frames_with_ball = 0
    track_lengths   = defaultdict(int)   # track_id -> frame count
    max_concurrent  = 0

    wall_start = time.perf_counter()

    try:
        # model.track is a generator when stream=True; persist=True keeps the tracker state across frames
        results = model.track(
            source=args.source,
            stream=True,
            persist=True,
            tracker=args.tracker,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )

        for r in results:
            n_frames += 1
            speeds = r.speed or {}   # {'preprocess': ms, 'inference': ms, 'postprocess': ms}
            inference_ms.append(float(speeds.get("inference", 0.0)))

            n_boxes = 0 if r.boxes is None else len(r.boxes)
            n_detections += n_boxes
            if n_boxes > 0:
                frames_with_ball += 1
                sum_conf += float(r.boxes.conf.sum().item())
                max_concurrent = max(max_concurrent, n_boxes)

                if r.boxes.id is not None:
                    for tid in r.boxes.id.int().tolist():
                        track_lengths[tid] += 1

            if writer is not None or args.show:
                annotated = r.plot()
                if writer is not None:
                    writer.write(annotated)
                if args.show:
                    cv2.imshow("track", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("user-quit")
                        break

            if args.max_frames and n_frames >= args.max_frames:
                break

            if n_frames % 100 == 0:
                inst_fps = 100.0 / (time.perf_counter() - wall_start - sum(inference_ms[:-100]) * 0)  # noqa
                avg_inf = sum(inference_ms[-100:]) / 100.0
                print(f"  frame {n_frames:>6d}  avg inference: {avg_inf:5.1f} ms  "
                      f"detections so far: {n_detections}")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    wall_secs = time.perf_counter() - wall_start

    # ----- stats -----
    proc_fps    = n_frames / wall_secs if wall_secs > 0 else 0.0
    avg_inf_ms  = sum(inference_ms) / len(inference_ms) if inference_ms else 0.0
    realtime    = proc_fps / src_fps if src_fps > 0 else float("nan")
    detect_rate = frames_with_ball / n_frames if n_frames > 0 else 0.0
    avg_conf    = sum_conf / n_detections if n_detections > 0 else 0.0
    unique_tracks = len(track_lengths)
    avg_track_len = (sum(track_lengths.values()) / unique_tracks) if unique_tracks else 0.0

    summary = {
        "frames_processed":   n_frames,
        "wall_seconds":       round(wall_secs, 2),
        "processing_fps":     round(proc_fps, 2),
        "avg_inference_ms":   round(avg_inf_ms, 2),
        "realtime_factor":    round(realtime, 2),
        "total_detections":   n_detections,
        "frames_with_ball":   frames_with_ball,
        "detection_rate":     round(detect_rate, 4),
        "avg_confidence":     round(avg_conf, 4),
        "max_concurrent":     max_concurrent,
        "unique_track_ids":   unique_tracks,
        "avg_track_length":   round(avg_track_len, 2),
    }

    print(f"\n=== performance ===")
    for k, v in summary.items():
        print(f"  {k:<20s} {v}")
    if out_path:
        print(f"\n  annotated video    {out_path}")

    if args.mlflow:
        mlflow.log_metrics({k: float(v) for k, v in summary.items() if isinstance(v, (int, float))})
        if out_path and out_path.exists():
            mlflow.log_artifact(str(out_path))
        run = mlflow.active_run()
        if run:
            print(f"  mlflow_run_id     {run.info.run_id}")
        mlflow.end_run()


if __name__ == "__main__":
    main()
