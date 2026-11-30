"""Explicit numeric overrides: diagnostic only, never silently coerce input."""
import json
import numpy as np
import pandas as pd


def column_profile(series, include_examples=True):
    from .data import is_missing
    missing = series.map(is_missing)
    values = series[~missing]
    parsed = pd.to_numeric(values, errors="coerce")
    valid = parsed.notna() & np.isfinite(parsed.astype(float))
    examples = list(dict.fromkeys(str(v)[:80] for v in values[~valid]))[:3] if include_examples else []
    return {"dtype": str(series.dtype), "nonmissing_count": int(len(values)),
            "numeric_convertible_ratio": float(valid.mean()) if len(values) else None,
            "invalid_numeric_count": int((~valid).sum()), "invalid_numeric_examples": examples,
            "numeric_candidate": bool(len(values) and valid.all()),
            "note": "Convertible values do not imply numeric semantics; identifiers may remain categorical."}


class NumericColumnsError(ValueError):
    def __init__(self, invalid, stage):
        self.feedback = {"code": "invalid_numeric_columns", "stage": stage,
                         "invalid_columns": invalid,
                         "suggestion": "During training, remove incompatible columns from numeric_columns and treat them as categorical. At transform, keep the fitted schema and investigate input drift; do not refit or silently coerce."}
        super().__init__(json.dumps(self.feedback, ensure_ascii=False))


def validate_numeric_columns(frame, columns, stage="fit"):
    if (not isinstance(columns, list) or not all(isinstance(c, str) for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("numeric_columns must be a list of unique column names")
    invalid = []
    for column in columns:
        if column not in frame:
            invalid.append({"column": column, "reason": "unknown_column"})
            continue
        profile = column_profile(frame[column], include_examples=stage == "fit")
        if profile["invalid_numeric_count"]:
            invalid.append({"column": column, "reason": "non_numeric_or_nonfinite",
                            "invalid_count": profile["invalid_numeric_count"],
                            "examples": profile["invalid_numeric_examples"]})
    if invalid:
        raise NumericColumnsError(invalid, stage)
