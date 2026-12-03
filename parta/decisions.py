"""One decision contract shared by the planner prompt and strict validation."""
import json
from importlib.util import find_spec
from difflib import get_close_matches
from partd.capabilities import capabilities

MODELS = {m['name']: set(m['planner_parameter_fields']) for m in capabilities()['models']
          if 'planner_parameter_fields' in m}
MODELS['frozen_vision'] = {'backbone', 'head', 'feature_scaling', 'preprocessing'}
PREPROCESS = {
    'tabular': {'encoding', 'numeric_columns'},
    'text': {'analyzer', 'ngram_range', 'max_features', 'min_df', 'lowercase', 'combine', 'char_weight', 'style_features'},
    'image': set(),
}


def runtime_capabilities(modality, vision=None, deberta=None):
    """Discover D's contract without importing optional training backends."""
    result = capabilities(modality)
    result['unavailable_models'] = []
    available = []
    for model in result['models']:
        reason = None
        if model['name'] == 'tabular_ensemble':
            model['available_algorithms'] = ['extra_trees'] + [x for x in ('catboost', 'lightgbm', 'xgboost') if find_spec(x) is not None]
        if model['name'] == 'catboost' and find_spec('catboost') is None:
            reason = 'Install the locked native extension before running this task.'
        if model['name'] == 'frozen_vision':
            if not vision:
                reason = 'Image execution requires explicit local vision configuration; external weights need course clarification.'
            elif any(find_spec(name) is None for name in ('torch', 'torchvision')):
                reason = 'Install the locked vision extension before running this task.'
        if model['name'] == 'deberta_pair':
            if not deberta or deberta.get('pairwise_preference') is not True:
                reason = 'Enable an explicit deberta deployment for ordered binary text preference tasks.'
            elif any(find_spec(name) is None for name in ('torch', 'transformers', 'sentencepiece')):
                reason = 'Install requirements-deberta.txt and the matching PyTorch build.'
            else:
                import torch
                if deberta.get('require_cuda', True) and not torch.cuda.is_available():
                    reason = 'This DeBERTa deployment requires a CUDA GPU.'
                else:
                    from pathlib import Path
                    from partd.text_pair.core import SOURCES
                    from partd.text_pair.provision import verify_official_files
                    sizes = []
                    for size, spec in SOURCES.items():
                        path = Path(deberta['weights_root']) / spec['repo_id'].split('/')[-1]
                        try:
                            if deberta.get('fixture_only'):
                                if not (path / 'LOCAL_FIXTURE_ONLY.json').is_file():
                                    continue
                            else:
                                verify_official_files(path, spec)
                            sizes.append(size)
                        except (OSError, ValueError):
                            continue
                    if sizes:
                        model['available_sizes'] = sizes
                    else:
                        reason = 'Provision at least one pinned, checksum-verified DeBERTa source before planning.'
        if reason:
            result['unavailable_models'].append({'name': model['name'], 'reason': reason})
        else:
            available.append(model)
    result['models'] = available
    return result


def decision_contract(modality, available=None):
    available = capabilities(modality) if available is None else available
    names = {m['name'] for m in available['models']}
    options = ({'encoding': 'onehot', 'numeric_columns': []} if modality == 'tabular' else
               {'analyzer': 'word', 'ngram_range': [1, 2], 'max_features': 50000,
                'min_df': 2, 'lowercase': True, 'combine': 'concat'})
    model = {'name': 'logistic_regression', 'params': {'C': 1.0, 'max_iter': 1000, 'class_weight': None}}
    if modality == 'image':
        options = {}
        model = {'name': 'frozen_vision', 'params': {'backbone': 'resnet18',
                 'head': {'name': 'logistic_regression', 'params': {'C': 1.0}},
                 'feature_scaling': 'l2', 'preprocessing': 'official'}}
    # A coverage round may exclude LR or one pretrained size. Examples must fit
    # the filtered contract, or the example itself would invite a rejected call.
    records = {m['name']: m for m in available['models']}
    if modality == 'image':
        choices = records.get('frozen_vision', {}).get('coverage_allowed_backbones', ['resnet18'])
        model['params']['backbone'] = choices[0]
    elif 'logistic_regression' not in names and names:
        name = 'deberta_pair' if 'deberta_pair' in names else sorted(names)[0]
        model = {'name': name, 'params': {}}
        if name == 'deberta_pair':
            model['params'] = {'size': records[name]['available_sizes'][0], 'epochs': 4,
                               'learning_rate': 2e-5, 'batch_size': 8, 'gradient_accumulation': 4}
            options = {}
        elif name == 'tabular_ensemble':
            algorithm = records[name].get('coverage_required_algorithms', records[name]['available_algorithms'])[0]
            encoding = 'catboost' if algorithm == 'catboost' else 'native' if algorithm == 'lightgbm' else 'onehot'
            model['params'] = {'members': [{'candidate': {'algorithm': algorithm, 'encoding': encoding,
                'params': {}, 'rules': {'numeric_columns': []}}, 'seed': records[name].get('limits', {}).get('allowed_seeds', [42])[0], 'weight': 1}], 'threshold': .5}
            options = {}
        elif name in ('catboost', 'hist_gradient_boosting'):
            options = {'encoding': 'native', 'numeric_columns': []}
    return {
        'format': 'Exactly one strict JSON object. Double-quoted keys/strings; null, true, false. '
                  'Never Python None/True/False, NaN, Infinity, comments, duplicate keys or markdown fences.',
        'modality': modality,
        'model_parameters': {name: sorted(MODELS[name]) for name in sorted(names)},
        'capabilities': available,
        'preprocess_fields': sorted(PREPROCESS[modality]),
        'structure': 'preprocess_options is a flat object. Put its parameters directly there; '
                     'do not nest text, tabular, tfidf or other wrappers. Spell min_df with an underscore.',
        'experiment_example': {'action': 'experiment', 'reason': 'Illustrative syntax only; choose from observations and feedback.',
                               'model': model,
                               'preprocess_options': options},
        'constraints': [
            'Native CatBoost/HGB: encoding=native and explicit numeric_columns; no generic scaling/SVD.',
            'style_features: optional boolean (default false); append train-scaled raw-text counts/ratios once after TF-IDF.',
            'word_char: fixed word [1,2] and char [3,5]; omit ngram_range. char_weight applies only to word_char.',
            'ComplementNB requires nonnegative inputs: no difference, standard scaling or SVD.',
            'log_loss and multiclass roc_auc require probabilities: calibrate linear_svm or enable rbf_svm probability.',
            'Image: preprocess_options must be empty; frozen backbones resnet18/efficientnet_b0, heads logistic_regression/linear_svm.',
            'Image head params: C, max_iter, class_weight, tol, calibrate (linear_svm only). Scaling: l2/standard/none; preprocessing: official/resize224.',
            'deberta_pair: two ordered text fields, binary label 1 means first wins, primary accuracy; preprocess_options must be empty. Local weights/paths come from deployment, never the model decision.',
            'Never generate runtime paths. Inspect warnings, failure stage, convergence, timings and cache feedback.',
        ],
        'stop_example': {'action': 'stop', 'reason': 'Explain why to stop.'},
    }


class DecisionValidationError(ValueError):
    def __init__(self, code, path, message, **details):
        self.feedback = {'code': code, 'path': path, 'message': message, **details}
        super().__init__(json.dumps(self.feedback, ensure_ascii=False, allow_nan=False))


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DecisionValidationError('duplicate_key', '$', 'Use each JSON key once.', field=key)
        result[key] = value
    return result


def _constant(value):
    raise DecisionValidationError('invalid_json_constant', '$', 'NaN and Infinity are not valid JSON values.')


def _fields(value, allowed, required, path):
    if not isinstance(value, dict):
        raise DecisionValidationError('wrong_type', path, 'Expected a JSON object.', allowed_fields=sorted(allowed))
    unknown, missing = sorted(set(value) - allowed), sorted(required - set(value))
    if unknown or missing:
        hints = []
        for name in unknown[:10]:
            match = get_close_matches(name, allowed, n=1, cutoff=0.7)
            if match:
                hints.append(f'{path}.{name}: use {match[0]} if that was intended.')
            if path == 'preprocess_options' and isinstance(value[name], dict):
                hints.append(f'{path}.{name}: remove this wrapper; put supported parameters directly in preprocess_options.')
                for child in sorted(value[name])[:10]:
                    match = get_close_matches(child, allowed, n=1, cutoff=0.7)
                    if child not in allowed and match:
                        hints.append(f'{path}.{name}.{child}: use {match[0]} if that was intended.')
        raise DecisionValidationError('invalid_fields', path, 'Correct the field names and object structure; do not repeat the invalid object.',
                                      unknown_fields=unknown, missing_fields=missing,
                                      allowed_fields=sorted(allowed), hints=hints)


def parse_decision(text, modality, available=None):
    if modality not in PREPROCESS:
        raise DecisionValidationError('unsupported_modality', '$', 'Only tabular/text/image planning is supported.')
    try:
        decision = json.loads(text, parse_constant=_constant, object_pairs_hook=_object)
    except json.JSONDecodeError as exc:
        raise DecisionValidationError('invalid_json', '$',
            'Return strict JSON only: double quotes, null/true/false instead of None/True/False; no comments or markdown.',
            line=exc.lineno, column=exc.colno, parser_message=exc.msg) from None
    if not isinstance(decision, dict):
        raise DecisionValidationError('wrong_type', '$', 'Expected one JSON object.')
    action = decision.get('action')
    if action not in ('experiment', 'stop'):
        raise DecisionValidationError('invalid_action', 'action', 'Use experiment or stop.')
    fields = {'action', 'reason'} if action == 'stop' else {'action', 'reason', 'model', 'preprocess_options'}
    _fields(decision, fields, fields, '$')
    if not isinstance(decision['reason'], str) or not decision['reason'].strip():
        raise DecisionValidationError('invalid_reason', 'reason', 'Provide a nonempty explanation string.')
    if action == 'stop':
        return decision
    model = decision['model']
    _fields(model, {'name', 'params'}, {'name', 'params'}, 'model')
    supported = {m['name'] for m in (capabilities(modality) if available is None else available)['models']}
    if not isinstance(model['name'], str) or model['name'] not in supported:
        raise DecisionValidationError('unsupported_model', 'model.name', 'Choose an available model for this modality.', allowed_models=sorted(supported))
    _fields(model['params'], MODELS[model['name']], set(), 'model.params')
    _fields(decision['preprocess_options'], PREPROCESS[modality], set(), 'preprocess_options')
    options, params = decision['preprocess_options'], model['params']
    if 'style_features' in options and type(options['style_features']) is not bool:
        raise DecisionValidationError('invalid_style_features', 'preprocess_options.style_features', 'Use a JSON boolean true or false.')
    if model['name'] == 'tabular_ensemble':
        from partd.tabular_pipeline import validate_plan
        try:
            resource = next((m.get('limits') for m in (available or {}).get('models', []) if m['name']=='tabular_ensemble'), None)
            params = validate_plan(params, resource)
            model['params'] = params
            if available is not None:
                record = next(m for m in available['models'] if m['name']=='tabular_ensemble')
                if any(m['candidate']['algorithm'] not in record.get('available_algorithms', ['catboost','lightgbm','xgboost','extra_trees']) for m in params['members']):
                    raise ValueError('candidate algorithm unavailable in this deployment')
                if resource and any(m['seed'] not in resource['allowed_seeds'] for m in params['members']):
                    raise ValueError('use deployment allowed_seeds')
            if options:
                raise ValueError('tabular_ensemble requires empty preprocess_options')
        except (ValueError, TypeError, KeyError) as exc:
            raise DecisionValidationError('invalid_tabular_plan', 'model.params', str(exc)) from None
    problem = None
    if model['name'] in {'catboost', 'hist_gradient_boosting'}:
        if options.get('encoding') != 'native' or 'numeric_columns' not in options:
            problem = 'Use encoding=native and provide numeric_columns explicitly for native categorical models.'
    if options.get('analyzer') == 'word_char' and 'ngram_range' in options:
        problem = 'Remove ngram_range: word_char uses fixed word [1,2] and char [3,5].'
    if 'char_weight' in options and options.get('analyzer') != 'word_char':
        problem = 'char_weight is only supported with analyzer=word_char.'
    if model['name'] == 'complement_nb' and (options.get('combine') == 'difference'
            or params.get('feature_scaling') == 'standard' or params.get('svd_components') is not None):
        problem = 'ComplementNB requires nonnegative features; use concat without standard scaling or SVD.'
    if model['name'] == 'deberta_pair' and options:
        problem = 'DeBERTa requires raw ordered text; preprocess_options must be empty.'
    if model['name'] == 'deberta_pair' and available is not None:
        record = next(m for m in available['models'] if m['name'] == 'deberta_pair')
        if params.get('size', 'small') not in record.get('available_sizes', ['small', 'base']):
            problem = 'Choose a DeBERTa size from available_sizes; its weights must already be provisioned.'
    if problem:
        raise DecisionValidationError('incompatible_preprocessing', 'preprocess_options', problem)
    if modality == 'image':
        from partd.vision_pipeline import validate_candidate
        try:
            validate_candidate(params)
        except (ValueError, TypeError) as exc:
            raise DecisionValidationError('invalid_image_candidate', 'model.params', str(exc)) from None
    # Parameter values are still checked by B/D. Invalid decisions are never
    # silently repaired, flattened or executed by this parser.
    try:
        json.dumps(decision, allow_nan=False)
    except ValueError:
        raise DecisionValidationError('nonfinite_value', '$', 'All numeric values must be finite.') from None
    return decision
