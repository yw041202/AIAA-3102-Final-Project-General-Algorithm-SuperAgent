"""Self-contained fitted preprocessing/model bundles, with code and dependency checks."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform

import joblib


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def code_hashes():
    root = Path(__file__).parent
    return {p.name: sha256(p) for p in sorted(root.glob('*.py'))}


def save_bundle(directory, model, columns, *, algorithms, training=None):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    packages = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib']
    packages.extend(sorted(set(algorithms) - {'extra_trees'}))
    versions = {name: importlib.metadata.version(name) for name in packages}
    joblib.dump(model, directory/'model.joblib', compress=3)
    manifest = dict(schema_version=1, feature_columns=list(columns), classes=[0,1],
                    threshold=float(getattr(model,'threshold',.5)), model_sha256=sha256(directory/'model.joblib'),
                    source=code_hashes(), versions=versions, training_python=platform.python_version(),
                    training=training or {}, algorithm_dependencies=sorted(set(algorithms)))
    write_json(directory/'artifact.json', manifest)
    return manifest


def load_bundle(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory/'artifact.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or manifest.get('classes') != [0,1]:
        raise ValueError('unsupported tabular artifact schema/classes')
    if sha256(directory/'model.joblib') != manifest['model_sha256']:
        raise ValueError('saved model checksum differs')
    if code_hashes() != manifest['source']:
        raise ValueError('tabular module source differs; use the recorded revision')
    for name, version in manifest['versions'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError('saved dependency version differs: '+name)
    return joblib.load(directory/'model.joblib'), manifest
