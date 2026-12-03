"""Adapt an offline DeBERTa candidate to the existing D train/predict contract."""
from pathlib import Path
import csv
import math
import time

import numpy as np

from .common import error_result, identifier, read_json, resolve_path, sha256, source_fingerprint, write_json
from .metrics import DIRECTIONS, calculate_metrics
from .text_pair.core import SOURCES, load_config, read_pairs

DEFAULTS = dict(epochs=4, batch_size=8, eval_batch_size=16, gradient_accumulation=4,
    learning_rate=2e-5, weight_decay=.01, warmup_ratio=.1, max_length=128, patience=2,
    swap_augmentation=True, symmetric_prediction=True, precision='auto', gradient_checkpointing=False)
PARAMETERS = ['size', *DEFAULTS]


def deployment_options(value, base):
    allowed = {'weights_root', 'require_cuda', 'threads', 'max_wall_minutes', 'fixture_only', 'pairwise_preference'}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError('invalid deberta deployment fields')
    options = {'require_cuda': True, 'threads': 4, 'max_wall_minutes': 180, 'fixture_only': False, **value}
    if options.get('pairwise_preference') is not True:
        raise ValueError('explicit pairwise_preference=true is required: label 1 means first text wins')
    options['weights_root'] = str(resolve_path(options['weights_root'], base))
    for key in ('require_cuda', 'fixture_only'):
        if type(options[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    if type(options['threads']) is not int or options['threads'] < 1:
        raise ValueError('threads must be positive')
    if type(options['max_wall_minutes']) not in (int, float) or not math.isfinite(options['max_wall_minutes']) or options['max_wall_minutes'] <= 0:
        raise ValueError('max_wall_minutes must be finite and positive')
    return options


def validate_candidate(params):
    if not isinstance(params, dict) or set(params) - set(PARAMETERS):
        raise ValueError('invalid deberta_pair model parameters')
    if params.get('size', 'small') not in SOURCES:
        raise ValueError('DeBERTa size must be small or base')
    return {'size': 'small', **DEFAULTS, **params}


def _write_split(path, split, columns, target=None):
    if '__partd_id__' in columns or target == '__partd_id__':
        raise ValueError('reserved internal ID column')
    frame = split.x.loc[:, columns].copy()
    if target is not None:
        if any(str(label) not in {'0', '1'} for label in split.y):
            raise ValueError('DeBERTa preference labels must be binary 0/1')
        frame[target] = split.y
    frame['__partd_id__'] = split.sample_ids.astype(str)
    frame.to_csv(path, index=False, encoding='utf-8')


def _prepare(data, base, directory):
    source = data.get('source')
    if source == 'partb':
        if set(data) - {'source', 'config_path', 'data_root', 'partb_root', 'preprocess_options'}:
            raise ValueError('unexpected Part B data fields')
        if data.get('preprocess_options', {}):
            raise ValueError('DeBERTa requires raw ordered text; preprocess_options must be empty')
        from .partb_adapter import import_partb, code_fingerprint
        root = str(resolve_path(data['partb_root'], base)) if data.get('partb_root') else None
        module = import_partb(root)
        loader = module.DataModule(resolve_path(data['config_path'], base), resolve_path(data['data_root'], base))
        columns = loader.features
        if loader.modality != 'text' or len(columns) != 2:
            raise ValueError('deberta_pair requires exactly two ordered raw text columns')
        if '__partd_id__' in columns:
            raise ValueError('reserved internal ID column')
        train, val = loader.load_development()  # Never load a test split in training.
        paths = [directory / name for name in ('train-raw.csv', 'validation-raw.csv')]
        target = loader.config['label_column']
        _write_split(paths[0], train, columns, target)
        _write_split(paths[1], val, columns, target)
        write_json(directory / 'data_audit.json', loader.audit())
        return dict(train_csv=str(paths[0]), val_csv=str(paths[1]), columns=columns,
            label_column=target, id_column='__partd_id__'), dict(source='partb',
            config=loader.config, source_sha256=code_fingerprint(module), id_column=loader.config.get('id_column'))
    if source != 'text_pair_csv' or set(data) - {'source', 'train_csv', 'validation_csv', 'text_columns', 'target_column', 'id_column'}:
        raise ValueError('data.source must be partb or text_pair_csv with explicit train/validation paths')
    return dict(train_csv=str(resolve_path(data['train_csv'], base)), val_csv=str(resolve_path(data['validation_csv'], base)),
        columns=data['text_columns'], label_column=data['target_column'], id_column=data.get('id_column')), dict(source=source, id_column=data.get('id_column'))


def train_pair(request_path):
    started = time.monotonic()
    context, directory, stage = {}, None, 'request'
    try:
        path = Path(request_path).resolve()
        request = read_json(path)
        context = {key: identifier(request[key], key) for key in ('task_id', 'run_id', 'experiment_id')}
        if request.get('schema_version') != 1 or set(request) - {'schema_version', *context, 'data', 'model', 'metrics', 'seed', 'preprocessing', 'output_dir', 'deberta'}:
            raise ValueError('invalid DeBERTa request fields/schema')
        if set(request['model']) - {'name', 'params'} or request['model']['name'] != 'deberta_pair':
            raise ValueError('expected model.name=deberta_pair')
        candidate = validate_candidate(request['model'].get('params', {}))
        deployment = deployment_options(request['deberta'], path.parent)
        metric_spec = request.get('metrics', {'primary': 'accuracy', 'additional': ['log_loss']})
        if (not isinstance(metric_spec, dict) or set(metric_spec) - {'primary', 'additional'}
                or metric_spec.get('primary') != 'accuracy' or not isinstance(metric_spec.get('additional', []), list)):
            raise ValueError('DeBERTa currently selects checkpoints by primary accuracy; additional metrics are optional')
        names = list(dict.fromkeys(['accuracy', *metric_spec.get('additional', [])]))
        if any(name not in DIRECTIONS for name in names):
            raise ValueError('unsupported additional metric')
        seed = request.get('seed', 42)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('invalid seed')
        expected_preprocessing = 'partb' if request['data'].get('source') == 'partb' else 'text_pair'
        if request.get('preprocessing', expected_preprocessing) != expected_preprocessing:
            raise ValueError('DeBERTa preprocessing is raw text plus its saved tokenizer')
        destination = resolve_path(request['output_dir'], path.parent).joinpath(*context.values())
        destination.mkdir(parents=True, exist_ok=False)
        directory = destination
        write_json(directory / 'request.json', request)
        stage = 'data_preparation'
        data, provenance = _prepare(request['data'], path.parent, directory)
        spec = SOURCES[candidate['size']]
        model_path = Path(deployment['weights_root']) / spec['repo_id'].split('/')[-1]
        model = {'local_path': str(model_path), **spec}
        if deployment['fixture_only']:
            model = {'local_path': str(model_path), 'fixture': True}
        engine_request = dict(schema_version=1, **data, model=model, output_dir=str(directory / 'model'),
            training={**{key: candidate[key] for key in DEFAULTS}, 'seed': seed,
                **{key: deployment[key] for key in ('require_cuda', 'threads', 'max_wall_minutes')}})
        engine_path = directory / 'engine-request.json'
        write_json(engine_path, engine_request)
        stage = 'model_configuration'
        load_config(engine_path)  # Validate numeric and boolean fields before framework import.
        from .text_pair.runtime import train
        stage = 'training'
        trained = train(engine_path)
        artifact = Path(trained['artifact'])
        stage = 'validation'
        with (artifact / 'validation-predictions.csv').open(encoding='utf-8', newline='') as stream:
            predictions = list(csv.DictReader(stream))
        truth = read_pairs(data['val_csv'], data['columns'], data['label_column'], data['id_column'])
        assert [row['sample_id'] for row in predictions] == truth['ids']
        probabilities = np.array([[float(row['probability_0']), float(row['probability_1'])] for row in predictions])
        metrics = calculate_metrics(np.array(truth['labels']), np.array([int(row['prediction']) for row in predictions]), probabilities, [0, 1], names)
        wrapper = dict(schema_version=1, kind='deberta_pair', **context, input_source=provenance['source'],
            columns=data['columns'], id_column=provenance['id_column'], classes=[0, 1], fixture_only=deployment['fixture_only'],
            files={'artifact.json': sha256(artifact / 'artifact.json')}, partd_source_sha256=source_fingerprint())
        if provenance['source'] == 'partb':
            write_json(artifact / 'task_config.json', provenance['config'])
            wrapper['files']['task_config.json'] = sha256(artifact / 'task_config.json')
            wrapper['partb_source_sha256'] = provenance['source_sha256']
        write_json(artifact / 'text_pair.json', wrapper)
        result = dict(event='partd.result', schema_version=1, command='train', status='success', **context,
            metrics=metrics, primary_metric=dict(name='accuracy', direction='maximize', value=metrics['accuracy']),
            artifact=dict(directory=str(artifact), kind='deberta_pair', manifest=str(artifact / 'text_pair.json')),
            input_source=provenance['source'], validation=trained['validation'], candidate=candidate,
            training={key: trained[key] for key in ('best_epoch', 'stop_reason', 'optimizer_steps', 'train_rows', 'augmented_rows', 'precision', 'cuda_peak_allocated_bytes')},
            validation_predictions_path=str(artifact / 'validation-predictions.csv'),
            data=read_json(artifact / 'data-audit.json'), versions=read_json(artifact / 'environment.json'),
            partd_source_sha256=wrapper['partd_source_sha256'], fixture_only=deployment['fixture_only'],
            official_autonomous_result=False, test_data_used=False, llm_api_calls=0, warnings=[], data_warnings=[])
    except Exception as exc:
        result = error_result('train', exc, stage=stage, **context)
    result['elapsed_seconds'] = time.monotonic() - started
    if directory is not None:
        result['result_path'] = str(directory / 'result.json')
        write_json(directory / 'result.json', result)
    return result


def predict_pair(artifact, input_csv, output, *, data_root=None, config_path=None, split='test', partb_root=None,
                 include_probabilities=False, batch_size=None, precision='auto'):
    artifact, output = Path(artifact).resolve(), Path(output).resolve()
    if output.exists() or Path(str(output) + '.metadata.json').exists():
        raise FileExistsError('prediction output already exists')
    wrapper = read_json(artifact / 'text_pair.json')
    if wrapper.get('schema_version') != 1 or wrapper.get('kind') != 'deberta_pair':
        raise ValueError('unsupported text pair wrapper')
    for name, expected in wrapper['files'].items():
        file = (artifact / name).resolve()
        if not file.is_relative_to(artifact) or sha256(file) != expected:
            raise ValueError('text pair metadata checksum differs')
    temporary = None
    try:
        if input_csv is None:
            if wrapper['input_source'] != 'partb' or data_root is None or config_path is not None:
                raise ValueError('use --input or the saved B config with --data-root')
            from .partb_adapter import import_partb, code_fingerprint
            module = import_partb(partb_root)
            if code_fingerprint(module) != wrapper['partb_source_sha256']:
                raise ValueError('Part B source differs from the saved version')
            loader = module.DataModule(artifact / 'task_config.json', data_root)
            if loader.modality != 'text' or loader.features != wrapper['columns']:
                raise ValueError('saved ordered text columns differ')
            data = loader.load_prediction(split=split)  # Features/IDs only, no target read.
            import tempfile
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(suffix='.csv', dir=output.parent, delete=False) as stream:
                temporary = Path(stream.name)
            _write_split(temporary, data, wrapper['columns'])
            input_csv, id_column = temporary, '__partd_id__'
        else:
            if any(value is not None for value in (data_root, config_path, partb_root)):
                raise ValueError('CSV prediction cannot also use B prediction options')
            id_column = wrapper['id_column']
        from .text_pair.runtime import predict
        result = predict(artifact, input_csv, output, id_column=id_column, batch_size=batch_size, precision=precision)
        if not include_probabilities:
            with output.open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            with output.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['sample_id', 'prediction'])
                writer.writeheader()
                writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
        result.update(command='predict', n_predictions=result.pop('rows'), output_path=str(output),
            output_sha256=sha256(output), source_experiment_id=wrapper['experiment_id'], classes=[0, 1],
            input_source=wrapper['input_source'], fixture_only=wrapper['fixture_only'],
            probability_columns={'probability_0': 0, 'probability_1': 1} if include_probabilities else {})
        write_json(str(output) + '.metadata.json', result)
        return result
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
