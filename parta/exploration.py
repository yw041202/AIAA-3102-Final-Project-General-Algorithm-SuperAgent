"""Bounded family coverage from runtime capabilities, never dataset identity."""
from copy import deepcopy

from .decisions import DecisionValidationError


def options(config):
    value = config.get('exploration', {})
    if not isinstance(value, dict) or set(value) - {'mode', 'max_rounds', 'max_failures_per_family'}:
        raise ValueError('exploration accepts mode/max_rounds/max_failures_per_family')
    result = {'mode': 'family_coverage', 'max_rounds': max(1, config['max_steps'] - 2),
              'max_failures_per_family': 2, **value}
    if result['mode'] not in ('family_coverage', 'legacy'):
        raise ValueError('exploration.mode must be family_coverage or legacy')
    for key in ('max_rounds', 'max_failures_per_family'):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f'exploration.{key} must be a positive integer')
    if result['max_rounds'] > config['max_steps']:
        raise ValueError('exploration.max_rounds cannot exceed max_steps')
    return result


def family(modality, name, variant=None):
    if name == 'deberta_pair':
        return f'pretrained_text/{variant}'
    if name == 'frozen_vision':
        return f'frozen_vision/{variant}'
    if modality == 'text':
        return 'sparse_text'
    if name == 'tabular_ensemble':
        name = variant
    if name in ('random_forest', 'extra_trees'):
        return 'bagged_trees'
    if name in ('hist_gradient_boosting', 'gradient_boosting', 'catboost'):
        return 'native_or_classic_boosting'
    if name in ('lightgbm', 'xgboost'):
        return name
    if name in ('logistic_regression', 'linear_svm', 'rbf_svm', 'mlp', 'complement_nb'):
        return 'encoded_non_tree'
    return f'model/{name}'


class FamilyExploration:
    def __init__(self, config, modality, capabilities):
        self.options = options(config)
        self.modality = modality
        self.capabilities = deepcopy(capabilities)
        self.families = {}
        for model in capabilities['models']:
            name = model['name']
            variants = (model.get('available_sizes', []) if name == 'deberta_pair' else
                        model.get('available_algorithms', []) if name == 'tabular_ensemble' else
                        ['resnet18', 'efficientnet_b0'] if name == 'frozen_vision' else [None])
            for variant in variants:
                key = family(modality, name, variant)
                self.families.setdefault(key, []).append({'model': name, 'variant': variant})
        self.successful = set()
        self.failures = {key: 0 for key in self.families}
        self.attempts = {key: 0 for key in self.families}

    def decision_families(self, decision):
        model = decision['model']
        name, params = model['name'], model['params']
        if name == 'tabular_ensemble':
            # Zero-weight members do not contribute predictions or satisfy coverage.
            variants = [m['candidate']['algorithm'] for m in params['members'] if m['weight'] > 0]
        elif name == 'deberta_pair':
            variants = [params.get('size', 'small')]
        elif name == 'frozen_vision':
            variants = [params.get('backbone', 'resnet18')]
        else:
            variants = [None]
        return {family(self.modality, name, v) for v in variants}

    def snapshot(self, round_index):
        blocked = {key for key, count in self.failures.items()
                   if count >= self.options['max_failures_per_family'] and key not in self.successful}
        pending = set(self.families) - self.successful - blocked
        active = (self.options['mode'] == 'family_coverage' and bool(pending)
                  and round_index < self.options['max_rounds'])
        # Explore untouched families before retrying a failed family.
        untouched = {key for key in pending if self.attempts[key] == 0}
        required = sorted(untouched or pending) if active else []
        return {'mode': self.options['mode'], 'phase': 'coverage' if active else 'refinement',
                'coverage_round_limit': self.options['max_rounds'],
                'coverage_rounds_remaining': max(0, self.options['max_rounds'] - round_index) if active else 0,
                'required_next_families': required,
                'successful_families': sorted(self.successful), 'pending_families': sorted(pending),
                'failure_limited_families': sorted(blocked),
                'coverage_complete': len(self.successful) == len(self.families),
                'families': {key: {'candidates': choices, 'attempts': self.attempts[key],
                                  'failures': self.failures[key]} for key, choices in self.families.items()},
                'rule': 'During coverage choose at least one required_next_family; do not stop or refine a covered family alone. '
                        'Choose model parameters yourself. After coverage refine using validation feedback; no fixed winner.'}

    def planning_capabilities(self, round_index):
        result = deepcopy(self.capabilities)
        required = set(self.snapshot(round_index)['required_next_families'])
        if not required:
            return result
        models = []
        for model in result['models']:
            name = model['name']
            if name == 'tabular_ensemble':
                algorithms = [a for a in model['available_algorithms'] if family(self.modality, name, a) in required]
                if not algorithms:
                    continue
                # Permit mixtures with earlier families, but require a positive-weight new member.
                model['coverage_required_algorithms'] = algorithms
            elif name == 'deberta_pair':
                model['available_sizes'] = [s for s in model['available_sizes'] if family(self.modality, name, s) in required]
                if not model['available_sizes']:
                    continue
            elif name == 'frozen_vision':
                model['coverage_allowed_backbones'] = [b for b in ('resnet18', 'efficientnet_b0')
                                                       if family(self.modality, name, b) in required]
                if not model['coverage_allowed_backbones']:
                    continue
            elif family(self.modality, name) not in required:
                continue
            # Old search_priority hints must not override coverage of deployed candidates.
            model['search_priority'] = 'coverage_required'
            models.append(model)
        result['models'] = models
        return result

    def validate(self, decision, round_index):
        required = set(self.snapshot(round_index)['required_next_families'])
        if required and (decision['action'] == 'stop' or not (self.decision_families(decision) & required)):
            raise DecisionValidationError('family_coverage_required', 'model',
                'Compare an eligible untested family before stopping or tuning only covered families.',
                required_next_families=sorted(required))

    def observe(self, decision, success):
        for key in self.decision_families(decision):
            if key not in self.families:
                continue
            self.attempts[key] += 1
            if success:
                self.successful.add(key)
            else:
                self.failures[key] += 1


def resource_context(config, capabilities):
    """Declared limits and verified candidate availability; omit paths and secrets."""
    deberta = next((m for m in capabilities['models'] if m['name'] == 'deberta_pair'), None)
    return {'execution_timeout_seconds': config['execution_timeout'],
            'pretrained_text_available': deberta is not None,
            'verified_text_sizes': deberta.get('available_sizes', []) if deberta else [],
            'cuda_required_by_deployment': config.get('deberta', {}).get('require_cuda', True) if deberta else None,
            'training_limit_minutes': config.get('deberta', {}).get('max_wall_minutes') if deberta else None,
            'note': 'Provisioned candidates are executable within their deployment limits. GPU compute is separate '
                    'from the token budget; do not infer a one-hour session cap from remaining_steps.'}
