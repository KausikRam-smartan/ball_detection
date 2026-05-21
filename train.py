import argparse
import os
from pathlib import Path

# Cap thread parallelism in BLAS/MKL/OpenMP to reduce sustained CPU load
# (helps prevent thermal trip during long training runs). Must be set BEFORE
# importing torch/ultralytics.
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import mlflow
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "dataset" / "merged_ball_dataset" / "data.yaml"


def _available_ram_bytes() -> int:
    """Return MemAvailable from /proc/meminfo (Linux), or 0 if unknown."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (FileNotFoundError, PermissionError, ValueError):
        pass
    return 0


def _maybe_demote_cache(cache_val, data_yaml: Path, imgsz: int):
    """If 'ram' caching would likely OOM/swap-thrash, fall back to 'disk'."""
    if cache_val != "ram":
        return cache_val
    train_imgs = data_yaml.parent / "train" / "images"
    if not train_imgs.is_dir():
        return cache_val
    n = sum(1 for p in train_imgs.iterdir() if p.is_file())
    # ultralytics stores cached images as uint8 H*W*3
    est_bytes = n * imgsz * imgsz * 3
    avail = _available_ram_bytes()
    if avail and est_bytes > avail * 0.7:
        gb = lambda b: b / (1024 ** 3)
        print(f"[cache] estimated ~{gb(est_bytes):.1f}GB > 70% of {gb(avail):.1f}GB "
              f"available RAM — falling back to 'disk' to prevent OOM/swap thrashing")
        return "disk"
    return cache_val


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO on cricket-ball dataset")
    p.add_argument("--model", default="yolov8n.pt", help="base weights (e.g. yolov8n.pt, yolov8s.pt, yolo11n.pt)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0", help="'0', '0,1', or 'cpu'")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--project", default=str(ROOT / "runs"))
    p.add_argument("--name", default="cricket_ball")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--patience", type=int, default=30, help="early-stopping patience (0 to disable)")
    p.add_argument("--seed", type=int, default=0, help="random seed (same value -> reproducible training)")
    p.add_argument("--cache", default="ram",
                   help="ultralytics cache mode: 'ram' (default), 'disk', or 'false' to disable")
    p.add_argument("--mlflow-uri", default=str(ROOT / "mlruns"), help="MLflow tracking URI (file path or http://...)")
    p.add_argument("--mlflow-experiment", default="cricket_ball_detection")
    p.add_argument("--mlflow-run-name", default=None, help="optional MLflow run name")
    return p.parse_args()


def setup_mlflow(args):
    # Ultralytics has a built-in MLflow callback; these env vars + an active run
    # let it stream per-epoch metrics and final artifacts into the same run we control.
    uri = args.mlflow_uri
    if "://" not in uri:
        uri = Path(uri).resolve().as_uri()
    os.environ["MLFLOW_TRACKING_URI"] = uri
    os.environ["MLFLOW_EXPERIMENT_NAME"] = args.mlflow_experiment   # Ultralytics reads this exact name
    if args.mlflow_run_name:
        os.environ["MLFLOW_RUN"] = args.mlflow_run_name

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(args.mlflow_experiment)


def log_run_artifacts(save_dir: Path):
    # Logs Ultralytics' generated curves/matrices and the best weights.
    if not save_dir.exists():
        return
    for name in (
        "results.png", "results.csv",
        "confusion_matrix.png", "confusion_matrix_normalized.png",
        "PR_curve.png", "P_curve.png", "R_curve.png", "F1_curve.png",
        "labels.jpg", "labels_correlogram.jpg",
        "args.yaml",
    ):
        f = save_dir / name
        if f.exists():
            mlflow.log_artifact(str(f))

    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"
    if best.exists():
        mlflow.log_artifact(str(best), artifact_path="weights")
    if last.exists():
        mlflow.log_artifact(str(last), artifact_path="weights")


def main():
    args = parse_args()
    setup_mlflow(args)

    # Normalize --cache to ultralytics' accepted values
    cache_val = args.cache
    if isinstance(cache_val, str) and cache_val.lower() in ("false", "no", "0", "none"):
        cache_val = False
    # Auto-demote 'ram' -> 'disk' if dataset is too big to fit in RAM.
    # Prevents OOM kills and swap thrashing (the usual cause of thermal trips
    # mid-training on this box).
    cache_val = _maybe_demote_cache(cache_val, DATA_YAML, args.imgsz)

    train_kwargs = dict(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        resume=args.resume,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        cos_lr=True,
        # Cache dataset in RAM — decode images once, not every epoch.
        # Biggest single CPU-thermal saver for our box.
        cache=cache_val,
        # cricket balls are small + uniformly red — keep flips, ease colour jitter.
        # HSV/mosaic/mixup are CPU-heavy; keep them low.
        hsv_h=0.5,
        hsv_s=0.3,
        hsv_v=0.5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.0,
        close_mosaic=0,
        mixup=0.0,
        copy_paste=0.0,
        shear=2.0,    # ±2° — subtle, mimics mild perspective + slight motion blur

    )

    with mlflow.start_run(run_name=args.mlflow_run_name) as run:
        run_id = run.info.run_id
        print(f"\n=== MLflow run started ===")
        print(f"tracking_uri: {mlflow.get_tracking_uri()}")
        print(f"experiment:   {args.mlflow_experiment}")
        print(f"run_id:       {run_id}\n")

        mlflow.log_params({"base_model": args.model, **train_kwargs})

        model = YOLO(args.model)
        save_dir = None
        try:
            results = model.train(**train_kwargs)
            save_dir = Path(getattr(results, "save_dir", None) or model.trainer.save_dir)
        except BaseException as e:
            # Crash / Ctrl+C / OOM / power loss recovery — try to recover save_dir
            # from the trainer so we can still log partial artifacts.
            print(f"\n[train] training interrupted: {type(e).__name__}: {e}")
            trainer = getattr(model, "trainer", None)
            if trainer is not None:
                save_dir = Path(getattr(trainer, "save_dir", "")) or None
            if save_dir is None:
                raise
        finally:
            # Always log whatever we have, even if training was interrupted.
            if save_dir and save_dir.exists():
                mlflow.log_param("save_dir", str(save_dir))
                log_run_artifacts(save_dir)
                print(f"[train] logged artifacts from {save_dir}")

        # Only run validation if training actually completed
        if save_dir is not None and (save_dir / "weights" / "best.pt").exists():
            try:
                metrics = model.val(data=str(DATA_YAML), split="test")
                test_metrics = {
                    "test/mAP50":     float(metrics.box.map50),
                    "test/mAP50-95":  float(metrics.box.map),
                    "test/precision": float(metrics.box.mp),
                    "test/recall":    float(metrics.box.mr),
                }
                mlflow.log_metrics(test_metrics)
            except BaseException as e:
                print(f"[train] post-train val skipped: {type(e).__name__}: {e}")

        print("\n=== Test metrics ===")
        for k, v in test_metrics.items():
            print(f"{k}: {v:.4f}")
        print(f"\nMLflow run_id: {run_id}")
        print(f"Best weights:  {save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
