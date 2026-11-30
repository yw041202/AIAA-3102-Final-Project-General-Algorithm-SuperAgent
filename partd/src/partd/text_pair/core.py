"""Data contracts and audit utilities; these do not load model frameworks."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "small": {"repo_id": "microsoft/deberta-v3-small", "revision": "a36c739020e01763fe789b4b85e2df55d6180012"},
    "base": {"repo_id": "microsoft/deberta-v3-base", "revision": "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"},
}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resolve(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def source_hash():
    files = sorted(Path(__file__).parent.glob("*.py")) + [Path(__file__).with_name("official_sources.json")]
    return hashlib.sha256("\n".join(f"{p.name}:{digest(p)}" for p in files).encode()).hexdigest()


def read_pairs(path, columns, label_column=None, id_column=None):
    if not isinstance(columns, list) or len(columns) != 2 or not all(isinstance(c, str) and c for c in columns) or len(set(columns)) != 2:
        raise ValueError("exactly two distinct ordered text columns are required")
    if id_column and (id_column in columns or id_column == label_column):
        raise ValueError("ID must be separate from text features and target")
    pairs, labels, ids = [], [], []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = list(columns) + ([label_column] if label_column else []) + ([id_column] if id_column else [])
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)) or not set(required) <= set(reader.fieldnames):
            raise ValueError("CSV header has missing or duplicate columns")
        if label_column and label_column in columns:
            raise ValueError("a target cannot be a text feature")
        for i, row in enumerate(reader):
            a, b = row[columns[0]], row[columns[1]]
            if a is None or b is None or not a.strip() or not b.strip():
                raise ValueError(f"empty/malformed text at row {i}")
            pairs.append((a, b))
            ids.append(row[id_column] if id_column else str(i))
            if label_column:
                if row[label_column] not in {"0", "1"}:
                    raise ValueError(f"target must be binary 0/1 at row {i}")
                labels.append(int(row[label_column]))
    if not pairs or len(set(ids)) != len(ids) or any(not x for x in ids):
        raise ValueError("CSV must contain rows with unique nonempty IDs")
    return {"pairs": pairs, "labels": labels if label_column else None, "ids": ids}


def load_config(path):
    config = read_json(resolve(path))
    required = {"schema_version", "model", "columns", "label_column", "train_csv", "val_csv", "output_dir", "training"}
    if set(config) - {"id_column"} != required or config["schema_version"] != 1:
        raise ValueError("unexpected request fields/schema")
    if config["label_column"] in config["columns"]:
        raise ValueError("target column cannot be an input")
    model = config["model"]
    if set(model) - {"local_path", "repo_id", "revision", "fixture"} or "local_path" not in model:
        raise ValueError("invalid local model source")
    if not model.get("fixture", False):
        if not any(model.get("repo_id") == s["repo_id"] and model.get("revision") == s["revision"] for s in SOURCES.values()):
            raise ValueError("use a pinned official general-purpose model source")
    options = config["training"]
    allowed = {"seed", "epochs", "batch_size", "eval_batch_size", "gradient_accumulation", "learning_rate", "weight_decay", "warmup_ratio", "max_length", "patience", "swap_augmentation", "symmetric_prediction", "precision", "require_cuda", "max_wall_minutes", "gradient_checkpointing", "threads"}
    if set(options) != allowed:
        raise ValueError(f"invalid training fields: missing={allowed-set(options)}, extra={set(options)-allowed}")
    for name in ("seed", "epochs", "batch_size", "eval_batch_size", "gradient_accumulation", "max_length", "patience", "threads"):
        if type(options[name]) is not int or options[name] < (0 if name == "seed" else 1):
            raise ValueError(f"invalid integer {name}")
    for name in ("learning_rate", "weight_decay", "warmup_ratio", "max_wall_minutes"):
        value = options[name]
        if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid numeric {name}")
    if options["learning_rate"] == 0 or options["max_wall_minutes"] == 0 or options["warmup_ratio"] > 1 or options["max_length"] > 512:
        raise ValueError("invalid learning rate, wall time, warmup or sequence length")
    for name in ("swap_augmentation", "symmetric_prediction", "require_cuda", "gradient_checkpointing"):
        if type(options[name]) is not bool:
            raise ValueError(f"{name} must be boolean")
    if options["precision"] not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError("unsupported precision")
    return config


def audit(config):
    train_path, val_path = resolve(config["train_csv"]), resolve(config["val_csv"])
    if train_path == val_path or digest(train_path) == digest(val_path):
        raise ValueError("training and validation must be separate files")
    train = read_pairs(train_path, config["columns"], config["label_column"], config.get("id_column"))
    val = read_pairs(val_path, config["columns"], config["label_column"], config.get("id_column"))
    if config.get("id_column") and set(train["ids"]) & set(val["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    if set(train["labels"]) != {0, 1} or set(val["labels"]) != {0, 1}:
        raise ValueError("both splits must contain both target classes")
    canonical = lambda pair: tuple(sorted(pair))
    train_pairs = {canonical(p) for p in train["pairs"]}
    overlap = sum(canonical(p) in train_pairs for p in val["pairs"])
    if overlap:
        raise ValueError(f"train/validation share {overlap} exact unordered pairs")
    seen = {text for pair in train["pairs"] for text in pair}
    return {"train_rows": len(train["pairs"]), "validation_rows": len(val["pairs"]),
            "train_sha256": digest(train_path), "validation_sha256": digest(val_path),
            "validation_pairs_overlapping_train": overlap,
            "validation_rows_with_seen_text": sum(any(x in seen for x in pair) for pair in val["pairs"]),
            "target_1_meaning": "first text has the higher target preference",
            "test_data_used": False}
