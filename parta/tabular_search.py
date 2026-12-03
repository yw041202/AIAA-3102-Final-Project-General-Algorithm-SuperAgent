"""Deployment-controlled ensemble opportunities and isolated backend health probes."""
from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from partd.tabular.planning import limits
from .decisions import DecisionValidationError


def options(value, seed=42):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {'limits','split_seed','health_check','max_stage_attempts','disabled_algorithms'}:
        raise ValueError('tabular_search accepts limits/split_seed/health_check/max_stage_attempts/disabled_algorithms')
    result = dict(limits=limits(value.get('limits'), seed), split_seed=value.get('split_seed', seed),
                  health_check=value.get('health_check', True), max_stage_attempts=value.get('max_stage_attempts', 2),
                  disabled_algorithms=value.get('disabled_algorithms', []))
    disabled = result['disabled_algorithms']
    if not isinstance(disabled,list) or any(a not in ('extra_trees','lightgbm','catboost','xgboost') for a in disabled) or len(set(disabled))!=len(disabled):
        raise ValueError('disabled_algorithms must list distinct known backends')
    if type(result['split_seed']) is not int or not 0 <= result['split_seed'] < 2**32:
        raise ValueError('tabular split_seed must be uint32')
    if type(result['health_check']) is not bool or type(result['max_stage_attempts']) is not int or not 1 <= result['max_stage_attempts'] <= 3:
        raise ValueError('invalid tabular health_check or max_stage_attempts')
    return result


def configure_capabilities(available, settings):
    if not settings:
        return {}
    model = next((m for m in available['models'] if m['name']=='tabular_ensemble'), None)
    if model is None:
        return {}
    model['limits'] = deepcopy(settings['limits'])
    results = {}
    for algorithm in settings.get('disabled_algorithms', []):
        if algorithm in model['available_algorithms']:
            model['available_algorithms'].remove(algorithm)
        results[algorithm] = dict(status='disabled', reason='explicit deployment quarantine')
        available['unavailable_models'].append(dict(name='tabular_ensemble/'+algorithm,
            reason='explicit deployment quarantine; inspect backend diagnostics before re-enabling'))
    if settings['health_check']:
        env = {k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('API_KEY','TOKEN','PASSWORD','SECRET'))}
        for algorithm in list(model['available_algorithms']):
            started = time.monotonic()
            try:
                p = subprocess.run([sys.executable, '-m', 'partd.tabular.health', algorithm],
                                   capture_output=True, env=env, timeout=45)
                success = p.returncode == 0
                result = dict(status='success' if success else 'unavailable', exit_code=p.returncode)
            except subprocess.TimeoutExpired:
                success = False
                result = dict(status='unavailable', reason='isolated fit timed out')
            results[algorithm] = {**result, 'seconds':time.monotonic()-started}
            if not success:
                model['available_algorithms'].remove(algorithm)
                available['unavailable_models'].append(dict(name='tabular_ensemble/'+algorithm,
                    reason='isolated synthetic fit failed; excluded before paid planning', health=result))
    if not model['available_algorithms']:
        available['models'].remove(model)
    return results


class EnsembleExploration:
    def __init__(self, config, available, directory):
        self.settings = options(config.get('tabular_search'), config['seed'])
        self.enabled = bool(self.settings and any(m['name']=='tabular_ensemble' for m in available['models']))
        self.directory = Path(directory)
        self.success = set()
        self.attempts = dict(multiseed=0, oof_fusion=0)

    def budget(self):
        path = self.directory/'training-budget.json'
        entries = json.loads(path.read_text())['entries'] if path.exists() else []
        return dict(classifier_fit_calls=len(entries), completed=sum(e['status']=='completed' for e in entries),
                    limit=self.settings['limits']['max_fit_calls'] if self.settings else 0)

    def snapshot(self, family_phase):
        pending = []
        if self.enabled:
            pending = [s for s in self.attempts if s not in self.success and self.attempts[s] < self.settings['max_stage_attempts']]
            if len(self.settings['limits']['allowed_seeds']) < 2:
                pending = [s for s in pending if s!='multiseed']
        required = pending[0] if pending and family_phase!='coverage' else None
        return dict(enabled=self.enabled, required_stage=required, successful=sorted(self.success),
                    attempts=dict(self.attempts), training_budget=self.budget(),
                    skip_reasons=({'multiseed':'deployment supplies only one seed'} if self.enabled and len(self.settings['limits']['allowed_seeds'])<2 else {}),
                    failure_limited=[s for s in self.attempts if self.enabled and s not in self.success and self.attempts[s]>=self.settings['max_stage_attempts']],
                    instruction='When required_stage is set, propose a raw tabular experiment satisfying it; no stop. '
                    'multiseed: fixed fusion, >=2 allowed seeds for at least one identical candidate. '
                    'oof_fusion: >=2 distinct candidate specifications, fusion method simplex/logistic with five common folds. '
                    'Choose members from validation feedback, OOF diversity and resource budget; no predetermined winner.')

    @staticmethod
    def stages(decision):
        if decision.get('action') != 'experiment' or decision['model']['name']!='tabular_ensemble':
            return set()
        p = decision['model']['params']
        seeds = {}
        for m in p['members']:
            if m['weight'] > 0:
                seeds.setdefault(json.dumps(m['candidate'], sort_keys=True),set()).add(m['seed'])
        found = set()
        if not p.get('fusion') and any(len(s)>=2 for s in seeds.values()): found.add('multiseed')
        if len(seeds)>=2 and p.get('fusion',{}).get('method') in ('simplex','logistic') and p['fusion']['folds']==5:
            found.add('oof_fusion')
        return found

    def validate(self, decision, required):
        if required and required not in self.stages(decision):
            raise DecisionValidationError('ensemble_exploration_required','model.params',
                                          'Complete the required ensemble stage before refinement or stop.', required_stage=required)

    def observe(self, decision, success):
        for s in self.stages(decision):
            self.attempts[s] += 1
            if success: self.success.add(s)

    def deployment(self):
        return dict(limits=self.settings['limits'], split_seed=self.settings['split_seed'],
                    cache_dir=str(self.directory/'tabular-cache'), ledger_path=str(self.directory/'training-budget.json'))
