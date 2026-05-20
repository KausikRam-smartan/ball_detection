import argparse
from pathlib import Path

import mlflow
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(
        description="Download the trained weights from an MLflow run and (optionally) run them on a source."
    )
    p.add_argument("run_id", help="MLflow run id (e.g. 4c2d33165e2240339cdb2ec94f45acac)")
    p.add_argument("--mlflow-uri", default=str(ROOT / "mlruns"),
                   help="MLflow tracking URI (file path or http://...)")
    p.add_argument("--artifact", default="weights/best.pt",
                   help="artifact path within the run (default: weights/best.pt)")
    p.add_argument("--out", default=None,
                   help="local path to save weights (default: ./downloaded_weights/<run_id>_best.pt)")

    # Optional: run the downloaded model right away
    p.add_argument("--source", default=None,
                   help="if set, run prediction/tracking on this source after download")
    p.add_argument("--mode", default="predict", choices=["predict", "track"],
                   help="how to use the model when --source is given")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou",  type=float, default=0.6)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--tracker", default="bytetrack.yaml",
                   choices=["bytetrack.yaml", "botsort.yaml"])
    p.add_argument("--save", action="store_true", help="save annotated outputs")
    return p.parse_args()


def resolve_uri(uri: str) -> str:
    if "://" in uri:
        return uri
    return Path(uri).resolve().as_uri()


def main():
    args = parse_args()
    uri = resolve_uri(args.mlflow_uri)
    mlflow.set_tracking_uri(uri)

    client = MlflowClient(tracking_uri=uri)
    try:
        run = client.get_run(args.run_id)
    except Exception as e:
        raise SystemExit(f"Could not load run {args.run_id} from {uri}: {e}")

    print(f"\n=== MLflow run ===")
    print(f"  tracking_uri : {uri}")
    print(f"  run_id       : {args.run_id}")
    print(f"  experiment   : {run.info.experiment_id}")
    print(f"  status       : {run.info.status}")
    print(f"  start_time   : {run.info.start_time}")

    # Helpful: surface a few key params if present
    for k in ("model", "base_model", "epochs", "imgsz", "name"):
        if k in run.data.params:
            print(f"  param {k:<10s}: {run.data.params[k]}")
    for k in ("test/mAP50", "test/mAP50-95", "test/precision", "test/recall",
              "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
        if k in run.data.metrics:
            print(f"  metric {k:<18s}: {run.data.metrics[k]:.4f}")

    # Download the artifact
    out_path = Path(args.out) if args.out else ROOT / "downloaded_weights" / f"{args.run_id}_best.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n=== downloading ===")
    print(f"  artifact : {args.artifact}")
    print(f"  dest     : {out_path}")

    local = download_artifacts(
        run_id=args.run_id,
        artifact_path=args.artifact,
        tracking_uri=uri,
    )
    local = Path(local)
    # download_artifacts returns a path inside the mlflow cache; copy to our stable dest
    out_path.write_bytes(local.read_bytes())
    print(f"  saved    : {out_path}  ({out_path.stat().st_size / 1e6:.2f} MB)")

    if not args.source:
        print("\nDone. Use these weights with any of your scripts, e.g.:")
        print(f"  python test.py  --weights {out_path}")
        print(f"  python track.py --weights {out_path} --source <video-or-rtsp>")
        return

    # Optional: use the model right away
    from ultralytics import YOLO
    model = YOLO(str(out_path))

    if args.mode == "predict":
        print(f"\n=== predicting on {args.source} ===")
        results = model.predict(
            source=args.source,
            conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device,
            save=args.save, project=str(ROOT / "runs"), name=f"use_{args.run_id[:8]}_predict",
        )
        total = sum(len(r.boxes) for r in results)
        print(f"  processed {len(results)} item(s); {total} detection(s).")
        if args.save and results:
            print(f"  saved to: {results[0].save_dir}")

    else:  # track
        print(f"\n=== tracking on {args.source} ===")
        results = model.track(
            source=args.source, stream=True, persist=True, tracker=args.tracker,
            conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device,
            save=args.save, project=str(ROOT / "runs"), name=f"use_{args.run_id[:8]}_track",
            verbose=False,
        )
        n_frames = n_dets = 0
        unique_ids = set()
        for r in results:
            n_frames += 1
            if r.boxes is not None:
                n_dets += len(r.boxes)
                if r.boxes.id is not None:
                    unique_ids.update(r.boxes.id.int().tolist())
        print(f"  frames: {n_frames}  detections: {n_dets}  unique tracks: {len(unique_ids)}")


if __name__ == "__main__":
    main()
