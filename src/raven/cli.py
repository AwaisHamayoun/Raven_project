"""`raven <command>`: data, train, export, evaluate, benchmark, demo, all."""
import argparse
import json
from pathlib import Path

import yaml

from raven.degrade import CONDITIONS
from raven.detector import BACKENDS


def load_cfg(path):
    return yaml.safe_load(Path(path).read_text())


def model_paths(arm="robust"):
    w = Path("weights")
    return {"pytorch": w / f"{arm}.pt", "onnx": w / f"{arm}.onnx",
            "openvino": w / f"{arm}_fp32_openvino_model", "openvino_int8": w / f"{arm}_int8_openvino_model"}


def cmd_data(cfg, args):
    from raven.data import download

    print(download(Path(cfg["data"]).parent))


def cmd_train(cfg, args):
    from raven.train import train

    for arm in ([args.arm] if args.arm != "both" else ["baseline", "robust"]):
        print(train(cfg, arm, device=args.device, epochs=args.epochs))


def cmd_export(cfg, args):
    from raven.export import export_all

    print(export_all("weights/robust.pt", cfg["data"], cfg["imgsz"]))


def cmd_evaluate(cfg, args):
    from raven.evaluate import evaluate

    evaluate(cfg)


def cmd_benchmark(cfg, args):
    from raven.benchmark import benchmark
    from raven.evaluate import val_map

    models = model_paths()
    speed = benchmark(models, Path(cfg["data"]).parent / "images" / "test", cfg["imgsz"], cfg["threads"])
    # accuracy of each exported model on the clean test split (OpenCV DNN runs the same ONNX file)
    accuracy = {key: val_map(path, cfg["data"], cfg["imgsz"], "results") for key, path in models.items()}
    Path("results").mkdir(exist_ok=True)
    result = {"speed": speed, "clean_accuracy": accuracy, "threads": cfg["threads"], "imgsz": cfg["imgsz"]}
    Path("results/benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def cmd_demo(cfg, args):
    from raven.demo import run

    model = args.model or model_paths()["onnx"]
    print(run(args.source, model, args.backend, args.condition, args.output, args.show,
              args.enhance, cfg["imgsz"], cfg["threads"]))


def cmd_all(cfg, args):
    for step in (cmd_data, cmd_train, cmd_export, cmd_evaluate, cmd_benchmark):
        step(cfg, args)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="raven", description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in [("data", cmd_data), ("train", cmd_train), ("export", cmd_export),
                     ("evaluate", cmd_evaluate), ("benchmark", cmd_benchmark), ("demo", cmd_demo),
                     ("all", cmd_all)]:
        p = sub.add_parser(name)
        p.set_defaults(fn=fn, arm="both", device="cpu", epochs=None)
        if name in ("train", "all"):
            p.add_argument("--device", default="cpu", help="cpu, 0, mps ...")
            p.add_argument("--epochs", type=int)
        if name == "train":
            p.add_argument("--arm", choices=["baseline", "robust", "both"], default="both")
        if name == "demo":
            p.add_argument("source", help="image, video file, or webcam index such as 0")
            p.add_argument("--model")
            p.add_argument("--backend", choices=BACKENDS, default="onnxruntime")
            p.add_argument("--condition", choices=list(CONDITIONS), default="clean")
            p.add_argument("--enhance", action="store_true")
            p.add_argument("--show", action="store_true")
            p.add_argument("--output")
    args = parser.parse_args(argv)
    args.fn(load_cfg(args.config), args)


if __name__ == "__main__":
    main()
