import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data.yaml"
DEFAULT_WEIGHTS = ROOT / "runs" / "cricket_ball" / "weights" / "best.pt"


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate or run inference with a trained YOLO cricket-ball model")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="path to trained .pt weights")
    p.add_argument("--split", default="test", choices=["train", "val", "test"], help="dataset split to evaluate")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="'0', '0,1', or 'cpu'")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold for prediction")
    p.add_argument("--iou", type=float, default=0.6, help="IoU threshold for NMS")
    p.add_argument("--source", default=None, help="optional image/dir/video to run prediction on (skips val if set)")
    p.add_argument("--save", action="store_true", help="save annotated predictions when --source is given")
    p.add_argument("--project", default=str(ROOT / "runs"))
    p.add_argument("--name", default="cricket_ball_eval")
    return p.parse_args()


def evaluate(model, args):
    metrics = model.val(
        data=str(DATA_YAML),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        project=args.project,
        name=args.name,
    )
    print(f"\n=== {args.split} metrics ===")
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")
    return metrics


def predict(model, args):
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        save=args.save,
        project=args.project,
        name=args.name,
    )
    total = sum(len(r.boxes) for r in results)
    print(f"\nProcessed {len(results)} item(s); detected {total} cricket ball(s).")
    if args.save and results:
        print(f"Annotated outputs saved under: {results[0].save_dir}")
    return results


def main():
    args = parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(
            f"Weights not found at {weights}. Train a model first or pass --weights <path>."
        )

    model = YOLO(str(weights))

    if args.source:
        predict(model, args)
    else:
        evaluate(model, args)


if __name__ == "__main__":
    main()
