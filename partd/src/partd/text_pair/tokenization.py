"""Handle SentencePiece 0.2.0's Windows Unicode filename limitation at startup."""
from pathlib import Path
import os

from transformers import AutoTokenizer


def load_tokenizer(path):
    path = Path(path).resolve()
    options = {"local_files_only": True, "trust_remote_code": False, "use_fast": True}
    if os.name == "nt" and not str(path).isascii() and (path / "spm.model").is_file() and not (path / "tokenizer.json").is_file():
        # Loading './spm.model' avoids the native library's ANSI filename conversion.
        # Called before any data-loader threads; restore cwd even on failure.
        previous = Path.cwd()
        try:
            os.chdir(path)
            tokenizer = AutoTokenizer.from_pretrained(".", **options)
        finally:
            os.chdir(previous)
        if not tokenizer.is_fast:
            raise ValueError("a converted fast tokenizer is required for portable loading")
        tokenizer.vocab_file = str(path / "spm.model")
        tokenizer.name_or_path = str(path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(path), **options)
    return tokenizer
