from __future__ import annotations

import argparse
import json

from .common import error_result, read_json
from .prediction import predict
from .training import train


def main(argv=None):
    parser = argparse.ArgumentParser(description="Part D classification tools (no model selection)")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--request", required=True)
    prediction = commands.add_parser("predict")
    prediction.add_argument("--artifact", required=True)
    prediction.add_argument("--input", help="numeric or raw text-pair CSV input; omit for Part B artifacts")
    prediction.add_argument("--data-root", help="Part B raw prediction data root")
    prediction.add_argument("--config", help="optional Part B config override (otherwise use saved config)")
    prediction.add_argument("--split", default="test", help="Part B prediction split; default test")
    prediction.add_argument("--partb-root", help="Part B package or repository root if not installed")
    prediction.add_argument("--output", required=True)
    prediction.add_argument("--include-probabilities", action="store_true")
    for command in ("vision-extract", "vision-fit"):
        commands.add_parser(command).add_argument("--request", required=True)
    image_prediction = commands.add_parser("vision-predict")
    image_prediction.add_argument("--artifact", required=True)
    image_prediction.add_argument("--data-root", required=True)
    image_prediction.add_argument("--output", required=True)
    image_prediction.add_argument("--split", default="test")
    image_prediction.add_argument("--partb-root")
    image_prediction.add_argument("--batch-size", type=int, default=16)
    image_prediction.add_argument("--include-probabilities", action="store_true")
    commands.add_parser("vision-capabilities")
    discovery = commands.add_parser("capabilities")
    discovery.add_argument("--modality", choices=["tabular", "text", "image"])
    commands.add_parser("vision-suggest").add_argument("--request", required=True)
    weights = commands.add_parser("text-pair-fetch", help="provision pinned weights before autonomous execution")
    weights.add_argument("--size", choices=["small", "base"], required=True)
    weights.add_argument("--weights-root", required=True)
    weights.add_argument("--endpoint", help="optional download endpoint; official checksums remain mandatory")
    args = parser.parse_args(argv)
    try:
        if args.command == "text-pair-fetch":
            from .text_pair.provision import fetch
            result = {"event": "partd.result", "schema_version": 1, "command": args.command,
                      "status": "success", **fetch(args.size, args.weights_root, args.endpoint)}
        elif args.command == "capabilities":
            from .capabilities import capabilities
            result = {"event": "partd.result", "schema_version": 1, "command": args.command,
                      "status": "success", "capabilities": capabilities(args.modality)}
        elif args.command == "train":
            result = train(args.request)
        elif args.command in {"vision-capabilities", "vision-suggest"}:
            from .vision_policy import capabilities, suggest
            value = capabilities() if args.command == "vision-capabilities" else suggest(read_json(args.request))
            result = {"event": "partd.result", "schema_version": 1, "command": args.command,
                      "status": "success", "capabilities" if args.command == "vision-capabilities" else "suggestion": value}
        elif args.command in {"vision-extract", "vision-fit"}:
            from .vision import extract_features, fit_head
            result = (extract_features if args.command == "vision-extract" else fit_head)(args.request)
        elif args.command == "vision-predict":
            from .vision import predict_images
            result = predict_images(args.artifact, args.data_root, args.output, split=args.split,
                                    partb_root=args.partb_root, batch_size=args.batch_size,
                                    include_probabilities=args.include_probabilities)
        else:
            result = predict(args.artifact, args.input, args.output, include_probabilities=args.include_probabilities,
                             data_root=args.data_root, config_path=args.config, split=args.split, partb_root=args.partb_root)
    except Exception as exc:
        result = error_result(args.command, exc)
    # ASCII JSON survives Windows redirected streams; JSON readers restore Unicode.
    print(json.dumps(result, ensure_ascii=True, allow_nan=False), flush=True)
    return 0 if result["status"] == "success" else 2
