"""Train/load/predict binary text pairs with offline Transformers checkpoints."""
from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from .core import ROOT, audit, digest, load_config, now, read_json, read_pairs, resolve, source_hash, write_json
from .tokenization import load_tokenizer


class EncodedPairs(Dataset):
    def __init__(self, tokenizer, pairs, max_length, labels=None):
        self.encoding = tokenizer([p[0] for p in pairs], [p[1] for p in pairs], truncation="longest_first", max_length=max_length, padding=False)
        self.labels = labels

    def __len__(self):
        return len(self.encoding["input_ids"])

    def __getitem__(self, i):
        value = {k: v[i] for k, v in self.encoding.items()}
        if self.labels is not None:
            value["labels"] = self.labels[i]
        return value


class PadPairs:
    def __init__(self, tokenizer, multiple=None):
        self.tokenizer, self.multiple = tokenizer, multiple

    def __call__(self, examples):
        rows = [{k: v for k, v in example.items() if k != "labels"} for example in examples]
        batch = self.tokenizer.pad(rows, padding=True, pad_to_multiple_of=self.multiple, return_tensors="pt")
        if "labels" in examples[0]:
            batch["labels"] = torch.tensor([example["labels"] for example in examples], dtype=torch.long)
        return batch


def seed_all(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    # CUDA kernels can still differ across driver/hardware versions; record the environment.


def get_device(require_cuda):
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this request; select a working GPU image")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def choose_precision(option, device):
    if option == "auto":
        return "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else ("fp16" if device.type == "cuda" else "fp32")
    if option != "fp32" and device.type != "cuda":
        raise ValueError("mixed precision in this tool requires CUDA")
    if option == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("this CUDA GPU does not support bf16")
    return option


def amp_context(device, precision):
    return nullcontext() if precision == "fp32" else torch.autocast(device_type=device.type, dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def environment():
    import importlib.metadata as metadata
    return {"python": __import__("sys").version, "versions": {n: metadata.version(n) for n in ("torch", "transformers", "tokenizers", "numpy", "safetensors", "sentencepiece")},
            "cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}


def predict_probabilities(model, tokenizer, pairs, *, max_length, batch_size, device, precision, symmetric, deadline=None):
    def one_direction(values):
        loader = DataLoader(EncodedPairs(tokenizer, values, max_length), batch_size=batch_size,
                            shuffle=False, collate_fn=PadPairs(tokenizer, 8 if device.type == "cuda" else None))
        probabilities = []
        model.eval()
        with torch.inference_mode():
            for batch in loader:
                if deadline is not None and time.perf_counter() >= deadline:
                    raise TimeoutError("validation exceeded the configured wall-time limit")
                batch = {k: v.to(device) for k, v in batch.items()}
                with amp_context(device, precision):
                    logits = model(**batch).logits
                probabilities.extend(logits.float().softmax(dim=-1)[:, 1].cpu().numpy().tolist())
        return np.asarray(probabilities, dtype=np.float64)

    forward = one_direction(pairs)
    if symmetric:
        reverse = one_direction([(b, a) for a, b in pairs])
        forward = (forward + (1 - reverse)) / 2
    if not np.isfinite(forward).all() or (forward < 0).any() or (forward > 1).any():
        raise ValueError("model returned invalid probabilities")
    return forward


def scores(labels, probabilities):
    target = np.asarray(labels, dtype=int)
    predictions = (probabilities >= .5).astype(int)
    correct = int((predictions == target).sum())
    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    return {"accuracy": correct / len(target), "correct": correct, "total": len(target),
            "log_loss": float(-(target * np.log(clipped) + (1-target) * np.log1p(-clipped)).mean())}


def write_predictions(path, ids, probabilities):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "prediction", "probability_0", "probability_1"])
        for sample_id, probability in zip(ids, probabilities):
            writer.writerow([sample_id, int(probability >= .5), 1-probability, probability])


def verify_initial_source(path, model_spec):
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"download pinned model first: {path}")
    if model_spec.get("fixture"):
        if not (path / "LOCAL_FIXTURE_ONLY.json").is_file():
            raise ValueError("fixture mode requires an explicitly marked local fixture")
        return {"fixture": True, "pretrained": False}
    manifest = read_json(path / "source.json")
    for key in ("repo_id", "revision"):
        if manifest[key] != model_spec[key]:
            raise ValueError("model source differs from the frozen request")
    from .provision import verify_official_files
    verified = verify_official_files(path, model_spec)
    if manifest["files"] != verified:
        raise ValueError("model source checksum manifest differs from official files")
    # Official initial weights use .bin; require weights-only loading on torch >= 2.6.
    major, minor = map(int, torch.__version__.split("+")[0].split(".")[:2])
    if (major, minor) < (2, 6):
        raise RuntimeError("official .bin initialization requires torch >= 2.6 and weights_only=True")
    return manifest


def train(request_path):
    started = time.perf_counter()
    config = load_config(request_path)
    options = config["training"]
    data_audit = audit(config)
    device = get_device(options["require_cuda"])
    precision = choose_precision(options["precision"], device)
    seed_all(options["seed"], options["threads"])
    initial = resolve(config["model"]["local_path"])
    initial_source = verify_initial_source(initial, config["model"])
    output = resolve(config["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "request.json", config)
    write_json(output / "environment.json", environment())
    write_json(output / "data-audit.json", data_audit)
    deadline = started + options["max_wall_minutes"] * 60
    tokenizer = load_tokenizer(initial)
    model, loading = AutoModelForSequenceClassification.from_pretrained(str(initial), local_files_only=True,
        trust_remote_code=False, num_labels=2, output_loading_info=True, weights_only=True,
        id2label={0: "B_HIGHER", 1: "A_HIGHER"}, label2id={"B_HIGHER": 0, "A_HIGHER": 1})
    if loading.get("mismatched_keys") or loading.get("error_msgs") or any(not key.startswith(("classifier.", "pooler.")) for key in loading.get("missing_keys", [])):
        raise ValueError(f"unexpected missing/mismatched backbone weights: {loading}")
    write_json(output / "initialization.json", {"source": initial_source, "loading": loading})
    model.to(device)
    if options["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    train_data = read_pairs(resolve(config["train_csv"]), config["columns"], config["label_column"], config.get("id_column"))
    val_data = read_pairs(resolve(config["val_csv"]), config["columns"], config["label_column"], config.get("id_column"))
    pairs, labels = list(train_data["pairs"]), list(train_data["labels"])
    if options["swap_augmentation"]:
        pairs += [(b, a) for a, b in train_data["pairs"]]
        labels += [1 - label for label in train_data["labels"]]
    dataset = EncodedPairs(tokenizer, pairs, options["max_length"], labels)
    generator = torch.Generator().manual_seed(options["seed"])
    loader = DataLoader(dataset, batch_size=options["batch_size"], shuffle=True, generator=generator,
                        num_workers=0, collate_fn=PadPairs(tokenizer, 8 if device.type == "cuda" else None))
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(x in n for x in no_decay)], "weight_decay": options["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(x in n for x in no_decay)], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=options["learning_rate"])
    steps_per_epoch = math.ceil(len(loader) / options["gradient_accumulation"])
    total_steps = steps_per_epoch * options["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * options["warmup_ratio"]), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    best, stale, optimizer_steps = None, 0, 0
    stop_reason = "epochs_complete"
    for epoch in range(1, options["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses, seen, stop = 0.0, 0, False
        epoch_started = time.perf_counter()
        for i, batch in enumerate(loader):
            if time.perf_counter() >= deadline:
                stop = True
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            # The final accumulation window may contain fewer microbatches.
            window_start = (i // options["gradient_accumulation"]) * options["gradient_accumulation"]
            window_count = min(options["gradient_accumulation"], len(loader) - window_start)
            with amp_context(device, precision):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            scaler.scale(loss / window_count).backward()
            count = len(batch["labels"])
            losses += float(loss.detach()) * count
            seen += count
            if (i+1) % options["gradient_accumulation"] == 0 or i+1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                    optimizer_steps += 1
                optimizer.zero_grad(set_to_none=True)
        if stop:
            stop_reason = "wall_time_limit"
            break
        try:
            probabilities = predict_probabilities(model, tokenizer, val_data["pairs"], max_length=options["max_length"], batch_size=options["eval_batch_size"],
                device=device, precision=precision, symmetric=options["symmetric_prediction"], deadline=deadline)
        except TimeoutError:
            stop_reason = "wall_time_limit"
            break
        metrics = scores(val_data["labels"], probabilities)
        record = {"event": "epoch", "epoch": epoch, "train_loss": losses/seen, "validation": metrics,
                  "optimizer_steps": optimizer_steps, "epoch_seconds": time.perf_counter()-epoch_started, "elapsed_seconds": time.perf_counter()-started}
        with (output / "epochs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if best is None or (metrics["accuracy"], -metrics["log_loss"]) > (best["metrics"]["accuracy"], -best["metrics"]["log_loss"]):
            checkpoint = output / "checkpoints" / f"epoch-{epoch:03d}"
            model.save_pretrained(str(checkpoint), safe_serialization=True)
            tokenizer.save_pretrained(str(checkpoint))
            best = {"epoch": epoch, "checkpoint": str(checkpoint.relative_to(output).as_posix()), "metrics": metrics}
            write_json(output / "best.json", best)
            write_predictions(output / "validation-predictions.csv", val_data["ids"], probabilities)
            stale = 0
        else:
            stale += 1
        if stale >= options["patience"]:
            stop_reason = "early_stopping"
            break
    if best is None:
        raise RuntimeError("no fully validated checkpoint; increase wall-time limit and start a new run")
    checkpoint = output / best["checkpoint"]
    manifest = {"schema_version": 1, "artifact_type": "binary_text_pair", "created_at": now(),
        "columns": config["columns"], "target_mapping": {"0": "second_text_higher", "1": "first_text_higher"},
        "best": best, "max_length": options["max_length"], "symmetric_prediction": options["symmetric_prediction"],
        "decision_threshold": .5, "source_sha256": source_hash(), "model_source": config["model"],
        "inference_batch_size": options["eval_batch_size"], "inference_precision": precision,
        "files": {str(p.relative_to(output).as_posix()): digest(p) for p in sorted(checkpoint.rglob("*")) if p.is_file()},
        "fixture_only": bool(config["model"].get("fixture", False)), "validation_only_selection": True, "test_data_used": False}
    write_json(output / "artifact.json", manifest)
    result = {"event": "partd.result", "schema_version": 1, "command": "text-pair-train", "status": "success",
        "artifact": str(output), "validation": best["metrics"], "best_epoch": best["epoch"], "stop_reason": stop_reason,
        "optimizer_steps": optimizer_steps, "train_rows": len(train_data["pairs"]), "augmented_rows": len(pairs),
        "precision": precision, "elapsed_seconds": time.perf_counter()-started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "official_autonomous_result": False, "test_data_used": False, "llm_api_calls": 0}
    write_json(output / "result.json", result)
    return result


def load_artifact(path):
    path = Path(path).resolve()
    manifest = read_json(path / "artifact.json")
    if manifest.get("schema_version") != 1 or manifest.get("artifact_type") != "binary_text_pair":
        raise ValueError("unsupported artifact format")
    if manifest["source_sha256"] != source_hash():
        raise ValueError("saved model requires its matching partd.text_pair source version")
    checkpoint = (path / manifest["best"]["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(path):
        raise ValueError("checkpoint path escapes artifact")
    required = {str((checkpoint / name).relative_to(path).as_posix()) for name in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")}
    if not required <= set(manifest["files"]):
        raise ValueError("artifact checksum manifest is incomplete")
    for name, expected in manifest["files"].items():
        file = (path / name).resolve()
        if not file.is_relative_to(checkpoint) or digest(file) != expected:
            raise ValueError("artifact file path/checksum differs")
    tokenizer = load_tokenizer(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False, use_safetensors=True)
    return manifest, model, tokenizer


def predict(artifact, input_csv, output, *, id_column=None, batch_size=None, require_cuda=False, precision="auto", label_column=None):
    started = time.perf_counter()
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be positive")
    output = Path(output).resolve()
    if output == Path(input_csv).resolve() or output.exists() or Path(str(output) + ".metadata.json").exists():
        raise FileExistsError("prediction must use a new output path, distinct from its input")
    seed_all(42)
    device = get_device(require_cuda)
    manifest, model, tokenizer = load_artifact(artifact)
    # Match validation by default. In particular an explicitly fp32-trained GPU
    # candidate must not silently switch to bf16 when it is exported/reloaded.
    batch_size = batch_size if batch_size is not None else manifest.get("inference_batch_size", 16)
    if precision == "auto" and device.type == "cuda":
        precision = manifest.get("inference_precision", "auto")
    precision = choose_precision(precision, device)
    data = read_pairs(input_csv, manifest["columns"], label_column=label_column, id_column=id_column)
    model.to(device)
    probabilities = predict_probabilities(model, tokenizer, data["pairs"], max_length=manifest["max_length"], batch_size=batch_size,
        device=device, precision=precision, symmetric=manifest["symmetric_prediction"])
    write_predictions(output, data["ids"], probabilities)
    result = {"event": "partd.result", "schema_version": 1, "command": "text-pair-validate" if label_column else "text-pair-predict",
        "status": "success", "rows": len(data["pairs"]), "output": str(Path(output).resolve()), "output_sha256": digest(output),
        "input_sha256": digest(input_csv), "artifact_manifest_sha256": digest(Path(artifact) / "artifact.json"),
        "label_mapping": manifest["target_mapping"], "symmetric_prediction": manifest["symmetric_prediction"],
        "elapsed_seconds": time.perf_counter()-started, "precision": precision, "fit_calls": 0}
    if label_column:
        result["validation"] = scores(data["labels"], probabilities)
    write_json(str(output) + ".metadata.json", result)
    return result
