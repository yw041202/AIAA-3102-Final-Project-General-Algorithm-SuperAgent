import copy
import importlib.util
import json
import os
from pathlib import Path

import pytest

from parta.agent import load_task, run, write_json
from parta.decisions import DecisionValidationError, decision_contract, parse_decision, runtime_capabilities
from parta.demo import make_fixture
from partd.capabilities import capabilities


def plan(name, params=None, options=None):
    return {'action': 'experiment', 'reason': 'Generated-data integration check',
            'model': {'name': name, 'params': params or {}}, 'preprocess_options': options or {}}


class Sequence:
    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.contexts = []

    def propose(self, context):
        self.contexts.append(copy.deepcopy(context))
        decision = next(self.decisions, {'action': 'stop', 'reason': 'Acceptance complete'})
        return {'request_status': 'success', 'output_text': json.dumps(decision)}

    def summary(self):
        return {'offline': True, 'live_calls': 0}


@pytest.mark.parametrize('modality', ['tabular', 'text', 'image'])
def test_contract_matches_d_registry_and_examples(modality):
    contract = decision_contract(modality)
    assert set(contract['model_parameters']) == {m['name'] for m in capabilities(modality)['models']}
    parse_decision(json.dumps(contract['experiment_example']), modality)
    parse_decision(json.dumps(contract['stop_example']), modality)


def test_uninstalled_backend_not_offered_or_accepted(monkeypatch):
    monkeypatch.setattr('parta.decisions.find_spec', lambda name: None)
    available = runtime_capabilities('tabular')
    assert 'catboost' not in decision_contract('tabular', available)['model_parameters']
    with pytest.raises(DecisionValidationError, match='available model'):
        parse_decision(json.dumps(plan('catboost', options={'encoding': 'native', 'numeric_columns': []})), 'tabular', available)
    assert not runtime_capabilities('image', {'weights_root': 'x'})['models']


@pytest.mark.parametrize('decision,modality,hint', [
    (plan('catboost'), 'text', 'available model'),
    (plan('hist_gradient_boosting', options={'encoding': 'onehot'}), 'tabular', 'encoding=native'),
    (plan('linear_svm', options={'analyzer': 'word_char', 'ngram_range': [1, 2]}), 'text', 'Remove ngram_range'),
    (plan('linear_svm', options={'analyzer': 'word', 'char_weight': 1}), 'text', 'only supported'),
    (plan('complement_nb', options={'combine': 'difference'}), 'text', 'nonnegative'),
    (plan('frozen_vision', options={'image_size': 64}), 'image', 'invalid_fields'),
    (plan('frozen_vision', {'weights_root': 'LLM-chosen-path'}), 'image', 'invalid_fields'),
    (plan('frozen_vision', {'head': {'name': 'random_forest'}}), 'image', 'image head'),
])
def test_invalid_cross_capability_requests_are_actionable(decision, modality, hint):
    with pytest.raises(DecisionValidationError, match=hint):
        parse_decision(json.dumps(decision), modality)


@pytest.mark.parametrize('name,modality,params,options', [
    ('catboost', 'tabular', {'iterations': 5, 'thread_count': 1}, {'encoding': 'native', 'numeric_columns': ['size']}),
    ('hist_gradient_boosting', 'tabular', {'max_iter': 5, 'min_samples_leaf': 2}, {'encoding': 'native', 'numeric_columns': ['size']}),
    ('linear_svm', 'text', {'C': 1}, {'analyzer': 'word_char', 'min_df': 1, 'char_weight': .5}),
    ('complement_nb', 'text', {'alpha': 1}, {'combine': 'concat', 'min_df': 1}),
])
def test_new_candidates_through_real_a_c_d_loop(tmp_path_factory, name, modality, params, options):
    if name == 'catboost': pytest.importorskip('catboost')
    root = tmp_path_factory.mktemp('new')
    config = load_task(make_fixture(root / 'd', modality))
    planner = Sequence([plan(name, params, options)])
    result = run(config, planner=planner, offline=True)
    assert result['status'] == 'success', result
    assert result['selected']['decision']['model']['name'] == name
    assert result['prediction']['n_predictions'] == 12
    assert planner.contexts[1]['history'][0]['training_feedback']['training']['fit_seconds'] >= 0
    assert name in {m['name'] for m in planner.contexts[0]['capabilities']['models']}
    assert 'test' not in planner.contexts[0]['data']['splits']


def test_training_failure_stage_is_sent_back_before_calibrated_retry(tmp_path_factory):
    root = tmp_path_factory.mktemp('cal')
    config = load_task(make_fixture(root / 'd', 'text', 'log_loss'))
    planner = Sequence([plan('linear_svm'), plan('linear_svm', {'calibrate': True})])
    result = run(config, planner=planner, offline=True)
    assert result['status'] == 'success', result
    failed = planner.contexts[1]['history'][0]['training_feedback']
    assert failed['stage'] == 'model_configuration'
    assert 'probabilities' in failed['error']
    assert result['selected']['experiment_id'] == 'experiment_002'
    assert result['selected']['metric']['direction'] == 'minimize'


def image_fixture(root):
    spec = importlib.util.spec_from_file_location('image_demo', Path(__file__).parents[2] / 'partd/examples/vision_demo.py')
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    data_config = demo.create_images(root / 'raw')
    # A never sees test labels; this input-only manifest reuses validation images
    # solely for an offline pipeline test, not a generalization score.
    import pandas as pd
    table = pd.read_csv(root / 'raw/val.csv').drop(columns='label')
    table.to_csv(root / 'raw/never-created-test.csv', index=False)
    task = root / 'task.json'
    write_json(task, {'task_id': 'generated_image', 'run_id': 'offline', 'data_config': str(data_config),
                     'data_root': str(root / 'raw'), 'output_root': str(root / 'out'),
                     'max_steps': 3, 'execution_timeout': 180, 'exploration': {'mode': 'legacy'},
                     'vision': {'weights_root': os.environ.get('VISION_WEIGHTS_ROOT', str(root / 'missing')),
                                'cache_dir': str(root / 'cache'), 'threads': 2, 'batch_size': 4}})
    return load_task(task)


def test_image_disabled_without_runtime_configuration(tmp_path_factory):
    config = image_fixture(tmp_path_factory.mktemp('off'))
    config.pop('vision')
    planner = Sequence([])
    result = run(config, planner=planner, offline=True)
    assert result['status'] == 'failed'
    assert not planner.contexts
    assert 'explicit local vision configuration' in result['error']


def test_real_image_agent_cache_export_and_prediction(tmp_path_factory):
    if not os.environ.get('VISION_WEIGHTS_ROOT'): pytest.skip('requires provisioned official weights')
    config = image_fixture(tmp_path_factory.mktemp('img'))
    planner = Sequence([plan('frozen_vision', {'head': {'name': 'logistic_regression', 'params': {'C': c}}}) for c in (1, .1)])
    result = run(config, planner=planner, offline=True)
    assert result['status'] == 'success', result
    assert result['prediction']['n_predictions'] == 9
    assert (Path(result['final_model']) / 'image_artifact.json').is_file()
    assert [row['training_feedback']['cache']['hit'] for row in result['history']] == [False, True]
    assert result['selected']['metric']['value'] == max(row['metric']['value'] for row in result['history'])
    assert not (Path(result['run_directory']) / 'final_evaluation.json').exists()
    assert all('test' not in context['data']['splits'] for context in planner.contexts)


def test_runtime_paths_and_thread_limits_are_not_llm_parameters(tmp_path_factory):
    root = tmp_path_factory.mktemp('cfg')
    config = image_fixture(root)
    assert Path(config['vision']['cache_dir']).is_absolute()
    task = root / 'task.json'
    config['vision']['threads'] = 0
    write_json(task, config)
    with pytest.raises(ValueError, match='positive integer'): load_task(task)
