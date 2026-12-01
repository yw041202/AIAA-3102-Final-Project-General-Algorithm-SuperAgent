import copy
import json

import pytest

from parta.agent import load_task, run
from parta.decisions import DecisionValidationError, decision_contract, parse_decision, runtime_capabilities
from parta.demo import make_fixture
from parta.exploration import FamilyExploration, options, resource_context
from partd.capabilities import capabilities


def decision(name, params=None):
    return {'action': 'experiment', 'reason': 'Compare an eligible family',
            'model': {'name': name, 'params': params or {}}, 'preprocess_options': {}}


def text_capabilities(sizes=('small', 'base')):
    caps = capabilities('text')
    if sizes:
        next(m for m in caps['models'] if m['name'] == 'deberta_pair')['available_sizes'] = list(sizes)
    else:
        caps['models'] = [m for m in caps['models'] if m['name'] != 'deberta_pair']
    return caps


def policy(caps, modality='text', **overrides):
    return FamilyExploration({'max_steps': 10, 'exploration': overrides}, modality, caps)


def test_text_cannot_spend_all_rounds_on_lr_or_skip_base():
    caps = text_capabilities()
    original = copy.deepcopy(caps)
    search = policy(caps)
    lr = decision('logistic_regression')
    search.validate(lr, 0)
    search.observe(lr, True)
    for forbidden in (decision('linear_svm'), {'action': 'stop', 'reason': 'cheap models sufficient'}):
        with pytest.raises(DecisionValidationError, match='family_coverage_required'):
            search.validate(forbidden, 1)
    contract = search.planning_capabilities(1)
    assert [m['name'] for m in contract['models']] == ['deberta_pair']
    search.observe(decision('deberta_pair', {'size': 'small'}), True)
    contract = search.planning_capabilities(2)
    assert contract['models'][0]['available_sizes'] == ['base']
    example = decision_contract('text', contract)['experiment_example']
    parsed = parse_decision(json.dumps(example), 'text', contract)
    search.validate(parsed, 2)
    assert parsed['model']['params']['size'] == 'base'
    search.observe(parsed, True)
    assert search.snapshot(3)['coverage_complete']
    search.validate({'action': 'stop', 'reason': 'compared all families'}, 3)
    assert caps == original  # Filtering does not mutate the persistent registry.


def test_unavailable_weights_are_not_scheduled():
    search = policy(text_capabilities(()))
    search.observe(decision('logistic_regression'), True)
    assert search.snapshot(1)['coverage_complete']
    assert search.snapshot(1)['phase'] == 'refinement'
    assert not resource_context({'execution_timeout': 600}, text_capabilities(()))['pretrained_text_available']


def test_failed_family_is_not_covered_and_retries_do_not_starve_untouched():
    search = policy(text_capabilities())
    small = decision('deberta_pair', {'size': 'small'})
    search.observe(small, False)
    assert 'pretrained_text/small' not in search.snapshot(1)['required_next_families']
    search.observe(decision('logistic_regression'), True)
    search.observe(decision('deberta_pair', {'size': 'base'}), True)
    assert search.snapshot(3)['required_next_families'] == ['pretrained_text/small']
    search.observe(small, False)
    state = search.snapshot(4)
    assert state['phase'] == 'refinement'
    assert not state['coverage_complete']
    assert state['failure_limited_families'] == ['pretrained_text/small']


def test_round_limit_preserves_refinement_and_reports_missing_families():
    search = policy(text_capabilities(), max_rounds=1)
    search.observe(decision('logistic_regression'), True)
    state = search.snapshot(1)
    assert state['phase'] == 'refinement'
    assert not state['coverage_complete']
    assert state['pending_families'] == ['pretrained_text/base', 'pretrained_text/small']


def tabular_member(algorithm, weight=1):
    return {'candidate': {'algorithm': algorithm, 'encoding': 'native', 'rules': {'numeric_columns': []},
                          'params': {'n_estimators': 20, 'n_jobs': 1, 'min_child_samples': 1}},
            'seed': 42, 'weight': weight}


def test_tabular_explores_libraries_and_zero_weight_does_not_count():
    caps = capabilities('tabular')
    ensemble = next(m for m in caps['models'] if m['name'] == 'tabular_ensemble')
    ensemble['available_algorithms'] = ['lightgbm', 'xgboost', 'extra_trees', 'catboost']
    search = policy(caps, 'tabular')
    search.observe(decision('hist_gradient_boosting'), True)
    with pytest.raises(DecisionValidationError):
        search.validate(decision('catboost'), 1)
    mixture = decision('tabular_ensemble', {'members': [tabular_member('catboost'), tabular_member('lightgbm', 0)]})
    with pytest.raises(DecisionValidationError):
        search.validate(mixture, 1)
    mixture['model']['params']['members'][1]['weight'] = 1
    search.validate(mixture, 1)
    search.observe(mixture, True)
    assert 'lightgbm' in search.snapshot(2)['successful_families']
    assert 'xgboost' in search.snapshot(2)['required_next_families']


def test_image_backbones_are_distinct_exploration_families():
    search = policy(capabilities('image'), 'image')
    search.observe(decision('frozen_vision', {'backbone': 'resnet18'}), True)
    caps = search.planning_capabilities(1)
    example = decision_contract('image', caps)['experiment_example']
    assert example['model']['params']['backbone'] == 'efficientnet_b0'
    search.validate(example, 1)


@pytest.mark.parametrize('settings', [None, {'mode': 'unknown'}, {'max_rounds': True},
    {'max_rounds': 11}, {'max_failures_per_family': 0}, {'task_name': 'coupon'}])
def test_bad_policy_config(settings):
    with pytest.raises(ValueError):
        options({'max_steps': 10, 'exploration': settings})


def test_legacy_can_refine_or_stop_without_coverage():
    search = policy(text_capabilities(), mode='legacy')
    search.validate({'action': 'stop', 'reason': 'legacy comparison'}, 0)
    assert search.planning_capabilities(0) == text_capabilities()


def test_real_c_loop_covers_families_despite_patience_one(tmp_path, monkeypatch):
    import parta.agent as agent
    pytest.importorskip('lightgbm')
    cfg = load_task(make_fixture(tmp_path/'data'))
    cfg.update(max_steps=5, patience=1, exploration={'mode': 'family_coverage', 'max_rounds': 3})
    caps = runtime_capabilities('tabular')
    caps['models'] = [m for m in caps['models'] if m['name'] in ('logistic_regression', 'random_forest', 'tabular_ensemble')]
    next(m for m in caps['models'] if m['name'] == 'tabular_ensemble')['available_algorithms'] = ['lightgbm']
    monkeypatch.setattr(agent, 'runtime_capabilities', lambda *args: copy.deepcopy(caps))
    plans = iter([decision('logistic_regression'), decision('random_forest', {'n_estimators': 10}),
                  decision('tabular_ensemble', {'members': [tabular_member('lightgbm')]}),
                  {'action': 'stop', 'reason': 'Compared all deployed families'}])
    class Planner:
        contexts = []
        def summary(self): return {'offline': True}
        def propose(self, context):
            self.contexts.append(copy.deepcopy(context))
            return {'request_status': 'success', 'output_text': json.dumps(next(plans))}
    planner = Planner()
    result = run(cfg, planner=planner, offline=True)
    assert result['status'] == 'success', result
    assert result['stop_reason'] == 'planner_stop'
    assert result['exploration']['coverage_complete']
    assert result['exploration']['successful_families'] == ['bagged_trees', 'encoded_non_tree', 'lightgbm']
    assert len(result['history']) == 3
    assert len(planner.contexts) == 4
    assert result['prediction']['n_predictions'] == 12
    assert 'DO_NOT_READ_TEST_LABEL' not in json.dumps(planner.contexts)


def test_repeated_invalid_stop_is_bounded_and_does_not_mark_coverage(tmp_path):
    cfg = load_task(make_fixture(tmp_path/'data'))
    cfg.update(max_steps=5, patience=2, exploration={'mode': 'family_coverage', 'max_rounds': 4})
    class Planner:
        def summary(self): return {}
        def propose(self, context):
            return {'request_status': 'success', 'output_text': json.dumps({'action': 'stop', 'reason': 'skip exploration'})}
    def forbidden(*args, **kwargs): pytest.fail('A rejected plan must not execute')
    result = run(cfg, planner=Planner(), executor=forbidden, offline=True)
    assert result['stop_reason'] == 'invalid_decisions'
    assert len(result['history']) == 2
    assert result['exploration']['successful_families'] == []


@pytest.mark.parametrize('status', ['budget_exceeded', 'success_uncertain', 'error'])
def test_coverage_never_overrides_budget_or_api_stop(tmp_path, status):
    cfg = load_task(make_fixture(tmp_path/'data'))
    cfg['exploration'] = {'mode': 'family_coverage'}
    class Planner:
        def summary(self): return {}
        def propose(self, context): return {'request_status': status}
    def forbidden(*args, **kwargs): pytest.fail('No execution after a failed/uncertain call')
    result = run(cfg, planner=Planner(), executor=forbidden, offline=True)
    assert result['stop_reason'] == status
    assert not result['exploration']['coverage_complete']
