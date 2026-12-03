"""Run-scoped CPU fit accounting, aligned OOF and content-validated local caches."""
from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, log_loss
from .artifacts import code_hashes, sha256
from ..common import write_json, read_json, source_fingerprint

ACTIVE_METER = ContextVar('tabular_fit_meter', default=None)


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix('.lock')
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.close(fd)
        yield
    finally:
        lock.unlink()


class FitMeter:
    """Reserve before fitting. Killed/failed fits remain charged, never reset silently."""
    def __init__(self, path, limit, experiment_limit, experiment_id):
        self.path, self.limit = Path(path), limit
        self.experiment_limit, self.experiment_id = experiment_limit, experiment_id
        self.count = 0
        with locked(self.path):
            state = read_json(self.path) if self.path.exists() else dict(limit=limit, entries=[])
            if state['limit'] != limit:
                raise ValueError('existing training budget differs')
            self.count = sum(e['experiment_id']==experiment_id for e in state['entries'])
            write_json(self.path, state)

    def reserve(self, algorithm):
        with locked(self.path):
            state = read_json(self.path)
            if len(state['entries']) >= self.limit or self.count >= self.experiment_limit:
                raise ValueError('CPU classifier-fit budget exhausted')
            index = len(state['entries'])
            state['entries'].append(dict(experiment_id=self.experiment_id, algorithm=algorithm,
                                         status='reserved', started=time.time()))
            write_json(self.path, state)
            self.count += 1
        return index

    def finish(self, index):
        with locked(self.path):
            state = read_json(self.path)
            entry = state['entries'][index]
            entry.update(status='completed', seconds=time.time()-entry['started'])
            write_json(self.path, state)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def dataset_identity(X, y, ids, val, labels, val_ids, provenance):
    def frame_hash(frame):
        return hashlib.sha256(frame.to_json(orient='split', date_format='iso').encode()).hexdigest()
    return dict(train=frame_hash(X), labels=digest(np.asarray(y).tolist()), ids=digest(ids),
                validation=frame_hash(val), validation_labels=digest(np.asarray(labels).tolist()),
                validation_ids=digest(val_ids), columns=list(X), dtypes=[str(x) for x in X.dtypes],
                provenance=provenance, python=platform.python_version(), source=code_hashes(), adapter_source=source_fingerprint(),
                versions={n: importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','joblib']})


class Cache:
    def __init__(self, root, identity):
        self.root, self.identity = Path(root), identity
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits, self.misses = 0, 0

    def get(self, kind, member, compute, extra=None):
        algorithm = member['candidate']['algorithm']
        version = importlib.metadata.version('scikit-learn' if algorithm == 'extra_trees' else algorithm)
        key = digest([self.identity, kind, member['candidate'], member['seed'], version, extra])
        blob, meta = self.root/(key+'.joblib'), self.root/(key+'.json')
        if blob.exists() or meta.exists():
            if not blob.exists() or not meta.exists() or read_json(meta).get('key') != key or read_json(meta).get('sha256') != sha256(blob):
                raise ValueError('cache checksum/incomplete entry; refusing to load')
            self.hits += 1
            return joblib.load(blob)
        self.misses += 1
        value = compute()
        temporary = blob.with_suffix('.tmp')
        joblib.dump(value, temporary, compress=3)
        temporary.replace(blob)
        write_json(meta, dict(key=key, sha256=sha256(blob), kind=kind))
        return value


def common_folds(X, y, n_splits, split_seed):
    groups = pd.util.hash_pandas_object(X.astype(str), index=False).to_numpy()
    if any(len(np.unique(groups[np.asarray(y) == label])) < n_splits for label in (0,1)):
        raise ValueError('too few distinct per-class groups for requested OOF folds')
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    folds = list(splitter.split(X, y, groups))
    assignments = np.full(len(y), -1, dtype=int)
    for index, (train, held) in enumerate(folds):
        if set(np.unique(np.asarray(y)[train])) != {0,1} or set(np.unique(np.asarray(y)[held])) != {0,1}:
            raise ValueError('each OOF train/held fold must contain both classes')
        if set(groups[train]) & set(groups[held]) or (assignments[held] != -1).any():
            raise ValueError('OOF split overlap')
        assignments[held] = index
    if (assignments < 0).any():
        raise ValueError('OOF does not cover all rows')
    return folds, assignments


def execute_plan(X, y, ids, val, labels, val_ids, provenance, plan, deployment, output):
    from .models import fit_candidate, fit_blend, ProbabilityEnsemble
    from .artifacts import save_bundle
    started = time.monotonic()
    limits = deployment['limits']
    meter = FitMeter(deployment['ledger_path'], limits['max_fit_calls'],
                     limits['max_experiment_fit_calls'], deployment['experiment_id'])
    cache = Cache(deployment['cache_dir'], dataset_identity(X,y,ids,val,labels,val_ids,provenance))
    members = [m for m in plan['members'] if m['weight'] > 0]
    fusion = plan.get('fusion')
    token = ACTIVE_METER.set(meter)
    details = dict(test_data_used=False, selection_owner='A', members=members,
                   mode='oof' if fusion else 'fixed', threshold=.5)
    oof = None
    try:
        if fusion:
            folds, assignments = common_folds(X, y, fusion['folds'], deployment['split_seed'])
            columns = []
            for member in members:
                def compute(member=member):
                    result = np.full(len(y), np.nan)
                    for train, held in folds:
                        model = fit_candidate(X.iloc[train], y[train], member['candidate'], member['seed'])
                        result[held] = model.predict_proba(X.iloc[held])[:,1]
                    if not np.isfinite(result).all():
                        raise ValueError('incomplete OOF probabilities')
                    return result
                columns.append(cache.get('oof', member, compute, extra=assignments.tolist()))
            oof = np.column_stack(columns)
            fitted = fit_blend(oof, y, fusion['method'], fusion['strength'])
            p = fitted['fitted_probabilities']
            corr = np.corrcoef(oof.T) if oof.shape[1] > 1 else np.ones((1,1))
            details.update(fusion=fusion, oof_alignment_sha256=digest([ids, assignments.tolist()]),
                           oof_member_accuracy=[float(accuracy_score(y, col>=.5)) for col in columns],
                           oof_probability_correlation=np.nan_to_num(corr, nan=0.).tolist(),
                           meta_training_fit=dict(accuracy=float(accuracy_score(y,p>=.5)),
                               log_loss=float(log_loss(y,p)), unbiased_cv_estimate=False),
                           learned_weights=fitted['weights'].tolist(), meta_fit_calls=int(fusion['method']!='equal'))
        models = [cache.get('full', m, lambda m=m: fit_candidate(X,y,m['candidate'],m['seed'])) for m in members]
        model = ProbabilityEnsemble(models, fitted['weights'] if fusion else [m['weight'] for m in members],
                                    .5, fitted['meta'] if fusion else None)
        probabilities = model.predict_proba(val)[:,1]
        details.update(classifier_fit_calls=meter.count, cache_hits=cache.hits, cache_misses=cache.misses,
                       elapsed_seconds=time.monotonic()-started, provenance=provenance)
        manifest = save_bundle(output, model, list(X), algorithms=[m['candidate']['algorithm'] for m in members], training=details)
        pd.DataFrame(dict(sample_id=val_ids, prediction=(probabilities>=.5).astype(int),
                          probability_0=1-probabilities, probability_1=probabilities)).to_csv(output/'validation_predictions.csv',index=False)
        if fusion:
            np.save(output/'training_oof.npy', oof, allow_pickle=False)
            write_json(output/'oof_alignment.json', dict(sample_ids=ids, folds=assignments.tolist(),
                columns=[dict(candidate_sha256=digest(m['candidate']),seed=m['seed']) for m in members],
                oof_sha256=sha256(output/'training_oof.npy'), labels_used='training only'))
        return dict(status='success', training=details, elapsed_seconds=time.monotonic()-started,
                    model_sha256=manifest['model_sha256'], cache=dict(hit=cache.hits>0,hits=cache.hits,misses=cache.misses))
    finally:
        ACTIVE_METER.reset(token)
