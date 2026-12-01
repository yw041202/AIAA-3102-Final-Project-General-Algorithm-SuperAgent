"""Bridge raw tabular ensembles to the unified D/C train and predict contracts."""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from .common import read_json, write_json, identifier, source_fingerprint
from .metrics import calculate_metrics, DIRECTIONS


def validate_plan(plan, resource=None):
    from .tabular.planning import normalize_plan
    return normalize_plan(plan, resource)


def train_tabular(request_path):
    from .tabular.__main__ import load_development
    from .tabular.planning import normalize_plan, limits
    from .tabular.execution import execute_plan
    path = Path(request_path).resolve()
    request = read_json(path)
    context = {k: identifier(request[k], k) for k in ('task_id', 'run_id', 'experiment_id')}
    settings = request.get('tabular', {})
    if not isinstance(settings, dict) or set(settings) - {'limits', 'cache_dir', 'ledger_path', 'split_seed'}:
        raise ValueError('invalid tabular deployment')
    resource = limits(settings.get('limits'), request['seed'])
    plan = normalize_plan(request['model']['params'], resource, enforce_seeds=True)
    out = (path.parent / request['output_dir']).resolve().joinpath(*context.values())
    if out.exists():
        raise FileExistsError('choose a new experiment output')
    out.parent.mkdir(parents=True, exist_ok=True)
    X, y, ids, val, labels, val_ids, provenance = load_development(request['data'], path.parent)
    if len(set(ids)) != len(ids) or len(set(val_ids)) != len(val_ids) or set(ids) & set(val_ids) or '' in ids or '' in val_ids:
        raise ValueError('train/validation IDs must be unique, nonempty and disjoint')
    if set(np.unique(y)) != {0,1} or set(np.unique(labels)) - {0,1}:
        raise ValueError('binary 0/1 development labels required')
    from .tabular.features import FeatureRules
    for m in plan['members']:
        spec = m['candidate']
        transformed = FeatureRules(spec['rules']).fit_transform(X)
        if not set(spec.get('target_columns', [])) <= set(transformed.columns):
            raise ValueError('target_columns reference missing transformed features')
        if spec.get('specialist') and spec['specialist']['group_column'] not in X:
            raise ValueError('specialist references absent raw feature')
    deployment = dict(limits=resource, cache_dir=str((path.parent/settings.get('cache_dir', str(out.parent/'tabular-cache'))).resolve()),
                      ledger_path=str((path.parent/settings.get('ledger_path', str(out.parent/'training-budget.json'))).resolve()),
                      split_seed=settings.get('split_seed', request['seed']), experiment_id=context['experiment_id'])
    if type(deployment['split_seed']) is not int or not 0 <= deployment['split_seed'] < 2**32:
        raise ValueError('invalid split seed')
    result = execute_plan(X,y,ids,val,labels,val_ids,provenance,plan,deployment,out)
    predictions = pd.read_csv(out / 'validation_predictions.csv')
    names = list(dict.fromkeys([request['metrics']['primary'], *request['metrics'].get('additional', [])]))
    values = calculate_metrics(labels, predictions.prediction.to_numpy(),
        predictions[['probability_0', 'probability_1']].to_numpy(), np.array([0, 1]), names)
    from .partb_adapter import import_partb, code_fingerprint
    module = import_partb(request['data'].get('partb_root'))
    cfg = read_json(request['data']['config_path'])
    write_json(out / 'tabular_adapter.json', {**context, 'task_config': cfg,
        'source_sha256': source_fingerprint(), 'partb_sha256': code_fingerprint(module)})
    primary = request['metrics']['primary']
    result.update(**context, event='partd.result', schema_version=1,
        metrics=values, primary_metric={'name': primary, 'direction': DIRECTIONS[primary], 'value': values[primary]},
        artifact={'directory': str(out)})
    write_json(out / 'result.json', result)
    return result


def predict_tabular(artifact, input_csv, output, *, data_root=None, config_path=None, split='test', partb_root=None):
    from .tabular.__main__ import predict
    from .partb_adapter import import_partb, code_fingerprint
    meta = read_json(artifact / 'tabular_adapter.json')
    if meta['source_sha256'] != source_fingerprint():
        raise ValueError('D source differs from saved model')
    if input_csv is not None or data_root is None or config_path is not None:
        raise ValueError('tabular adapter requires data_root and saved config')
    module = import_partb(partb_root)
    if code_fingerprint(module) != meta['partb_sha256']:
        raise ValueError('B source differs from saved model')
    output.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.TemporaryDirectory(prefix='tabular-predict-') as folder:
        folder = Path(folder)
        write_json(folder / 'config.json', meta['task_config'])
        inputs = module.DataModule(folder / 'config.json', data_root).load_prediction(split)
        frame = inputs.x.copy()
        frame.insert(0, 'sample_id', inputs.sample_ids)
        frame.to_csv(folder / 'input.csv', index=False)
        result = predict(artifact, folder / 'input.csv', output)
    result.update(event='partd.result', schema_version=1, n_predictions=result['rows'],
                  source_experiment_id=meta['experiment_id'], output_path=str(output))
    write_json(str(output) + '.metadata.json', result)
    return result
