"""Bridge raw tabular ensembles to the unified D/C train and predict contracts."""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from .common import read_json, write_json, identifier, source_fingerprint
from .metrics import calculate_metrics, DIRECTIONS


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) - {'members', 'threshold'}:
        raise ValueError('plan accepts members and threshold only')
    if plan.get('threshold', .5) != .5:
        raise ValueError('classification threshold is fixed at 0.5')
    members = plan.get('members')
    if not isinstance(members, list) or not 1 <= len(members) <= 4:
        raise ValueError('use 1-4 ensemble members')
    for member in members:
        if not isinstance(member, dict) or set(member) != {'candidate', 'seed', 'weight'}:
            raise ValueError('members require candidate/seed/weight')
        if type(member['seed']) is not int or not 0 <= member['seed'] < 2**32:
            raise ValueError('seed must be uint32')
        if type(member['weight']) not in (int, float) or not math.isfinite(member['weight']) or member['weight'] < 0:
            raise ValueError('weight must be finite and nonnegative')
        candidate = member['candidate']
        if not isinstance(candidate, dict) or candidate.get('algorithm') not in ('catboost', 'lightgbm', 'xgboost', 'extra_trees'):
            raise ValueError('unsupported algorithm')
        if set(candidate) - {'algorithm', 'encoding', 'params', 'rules', 'target_columns', 'smooth', 'specialist'}:
            raise ValueError('unknown candidate fields')
        if not isinstance(candidate.get('rules'), dict) or not isinstance(candidate['rules'].get('numeric_columns'), list):
            raise ValueError('declare rules.numeric_columns explicitly')
        params = candidate.get('params', {})
        if not isinstance(params, dict):
            raise ValueError('params must be an object')
        for name in ('n_jobs', 'thread_count'):
            if name in params and (type(params[name]) is not int or not 1 <= params[name] <= 4):
                raise ValueError('use 1-4 CPU threads')
    if sum(m['weight'] for m in members) <= 0:
        raise ValueError('at least one weight must be positive')


def train_tabular(request_path):
    from .tabular.__main__ import train, load_development
    path = Path(request_path).resolve()
    request = read_json(path)
    plan = request['model']['params']
    validate_plan(plan)
    if any(m['seed'] != request['seed'] for m in plan['members']):
        raise ValueError('member seeds must match the task seed')
    context = {k: identifier(request[k], k) for k in ('task_id', 'run_id', 'experiment_id')}
    out = (path.parent / request['output_dir']).resolve().joinpath(*context.values())
    out.parent.mkdir(parents=True, exist_ok=True)
    adapted = {'schema_version': 1, 'data': request['data'], 'plan': plan, 'output_dir': str(out)}
    adapter_request = path.with_name(path.stem + '.tabular.json')
    write_json(adapter_request, adapted)
    result = train(adapter_request)
    _, _, _, _, labels, _, _ = load_development(request['data'], path.parent)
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
    return {**result, **context, 'event': 'partd.result', 'schema_version': 1,
        'metrics': values, 'primary_metric': {'name': primary, 'direction': DIRECTIONS[primary], 'value': values[primary]},
        'artifact': {'directory': str(out)}}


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
