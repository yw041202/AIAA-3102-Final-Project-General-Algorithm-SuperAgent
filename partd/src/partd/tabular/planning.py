"""Strict, bounded plan expansion shared by A and the D execution boundary."""
import copy
import math

DEFAULTS = dict(max_members=16, allowed_seeds=[42], max_fit_calls=800,
                max_experiment_fit_calls=400, threads=4, max_candidates=8)


def limits(value=None, seed=42):
    value = value or {}
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError('unknown tabular resource settings')
    result = {**DEFAULTS, 'allowed_seeds': [seed], **value}
    for key, upper in [('max_members', 64), ('max_fit_calls', 10000),
                       ('max_experiment_fit_calls', 10000), ('threads', 32), ('max_candidates', 32)]:
        if type(result[key]) is not int or not 1 <= result[key] <= upper:
            raise ValueError(f'invalid tabular {key}')
    seeds = result['allowed_seeds']
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 5 or len(set(seeds)) != len(seeds):
        raise ValueError('provide 1-5 distinct deployment seeds')
    if any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError('seeds must be uint32')
    return copy.deepcopy(result)


def number(x, name, low=0, high=float('inf')):
    if type(x) not in (int, float) or not math.isfinite(x) or not low <= x <= high:
        raise ValueError(f'invalid {name}')


def validate_candidate(candidate, threads=4):
    from .models import ALGORITHMS
    if not isinstance(candidate, dict) or candidate.get('algorithm') not in ALGORITHMS:
        raise ValueError('unsupported raw tabular algorithm')
    if set(candidate) - {'algorithm', 'encoding', 'params', 'rules', 'target_columns', 'smooth', 'specialist'}:
        raise ValueError('unknown candidate fields')
    algorithm = candidate['algorithm']
    mode = candidate.get('encoding', 'catboost' if algorithm == 'catboost' else 'onehot')
    allowed = ['catboost'] if algorithm == 'catboost' else ['native', 'onehot'] if algorithm == 'lightgbm' else ['onehot']
    if mode not in allowed:
        raise ValueError(f'{algorithm} requires encoding in {allowed}')
    rules = candidate.get('rules')
    if not isinstance(rules, dict) or not isinstance(rules.get('numeric_columns'), list):
        raise ValueError('declare rules.numeric_columns explicitly')
    if set(rules) - {'numeric_columns', 'ordinal_maps', 'frequency_columns', 'crosses',
                     'selected_values', 'aggregates', 'sums', 'drop_columns'}:
        raise ValueError('unknown feature rule')
    for key in ('numeric_columns', 'frequency_columns', 'drop_columns'):
        columns = rules.get(key, [])
        if not isinstance(columns, list) or any(not isinstance(c, str) or not c for c in columns):
            raise ValueError(f'{key} must be column-name lists')
    for key in ('crosses', 'selected_values', 'aggregates', 'sums'):
        if key in rules and not isinstance(rules[key], list):
            raise ValueError(f'{key} must be a list')
    if not isinstance(rules.get('ordinal_maps', {}), dict):
        raise ValueError('ordinal_maps must map columns to category-number maps')
    params = candidate.get('params', {})
    if not isinstance(params, dict):
        raise ValueError('params must be an object')
    for key in ('random_state', 'random_seed', 'cat_features', 'categorical_feature', 'device', 'task_type'):
        if key in params:
            raise ValueError(f'{key} is owned by the CPU deployment')
    local = candidate.get('specialist', {})
    if not isinstance(local, dict) or set(local) - {'group_column', 'weight', 'min_rows', 'local_params'}:
        raise ValueError('invalid specialist')
    if local:
        if not isinstance(local.get('group_column'), str):
            raise ValueError('specialist.group_column required')
        number(local.get('weight', .25), 'specialist weight', 0, 1)
        if type(local.get('min_rows', 80)) is not int or local.get('min_rows', 80) < 2:
            raise ValueError('specialist min_rows must be >=2')
    for values in (params, local.get('local_params', {})):
        if not isinstance(values, dict):
            raise ValueError('local_params must be an object')
        for name in ('n_jobs', 'thread_count'):
            if name in values and (type(values[name]) is not int or not 1 <= values[name] <= threads):
                raise ValueError(f'use 1-{threads} CPU threads')
        if set(values) & {'random_state', 'random_seed', 'cat_features', 'categorical_feature', 'device', 'task_type'}:
            raise ValueError('local parameters cannot override deployment/seed')
        if any(k == 'seed' or k.endswith('_seed') for k in values):
            raise ValueError('backend seed aliases cannot override deployment seeds')
    targets = candidate.get('target_columns', [])
    if not isinstance(targets, list) or any(not isinstance(c, str) for c in targets):
        raise ValueError('target_columns must be a list of feature names')
    if 'smooth' in candidate:
        number(candidate['smooth'], 'target smoothing')


def normalize_plan(plan, resource=None, *, enforce_seeds=False):
    resource = limits(resource)
    if not isinstance(plan, dict) or set(plan) - {'members', 'groups', 'threshold', 'fusion'}:
        raise ValueError('plan accepts members OR groups, threshold, fusion')
    if ('members' in plan) == ('groups' in plan):
        raise ValueError('use exactly one of members or compact groups')
    if plan.get('threshold', .5) != .5:
        raise ValueError('threshold is fixed at 0.5')
    members = copy.deepcopy(plan.get('members', []))
    if 'groups' in plan:
        if not isinstance(plan['groups'], list):
            raise ValueError('groups must be a list')
        for group in plan['groups']:
            if not isinstance(group, dict) or set(group) != {'candidate', 'seeds', 'weight'}:
                raise ValueError('groups require candidate/seeds/weight; group weight is split across seeds')
            seeds = group['seeds']
            if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
                raise ValueError('group seeds must be a nonempty distinct list')
            number(group['weight'], 'group weight')
            members.extend(dict(candidate=copy.deepcopy(group['candidate']), seed=s,
                                weight=group['weight']/len(seeds)) for s in seeds)
    if not isinstance(members, list) or not 1 <= len(members) <= resource['max_members']:
        raise ValueError(f'use 1-{resource["max_members"]} expanded members')
    import json
    identities = set()
    for member in members:
        if not isinstance(member, dict) or set(member) != {'candidate', 'seed', 'weight'}:
            raise ValueError('members require candidate/seed/weight')
        seed = member['seed']
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('member seed must be uint32')
        if enforce_seeds and seed not in resource['allowed_seeds']:
            raise ValueError('member seed is not in the deployment allowed_seeds')
        number(member['weight'], 'member weight')
        validate_candidate(member['candidate'], resource['threads'])
        # CPU parallelism is deployment-owned, including backend defaults.
        thread_key = 'thread_count' if member['candidate']['algorithm']=='catboost' else 'n_jobs'
        member['candidate'].setdefault('params', {}).setdefault(thread_key, min(4, resource['threads']))
        identity = json.dumps([member['candidate'], seed], sort_keys=True)
        if identity in identities:
            raise ValueError('duplicate candidate/seed member; combine its weights instead')
        identities.add(identity)
    if len({m['seed'] for m in members}) > 5:
        raise ValueError('at most five distinct seeds')
    if len({json.dumps(m['candidate'], sort_keys=True) for m in members}) > resource['max_candidates']:
        raise ValueError('too many distinct candidate specifications')
    total_weight = sum(m['weight'] for m in members)
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError('at least one weight must be positive')
    result = dict(members=members, threshold=.5)
    if 'fusion' in plan:
        fusion = plan['fusion']
        if not isinstance(fusion, dict) or set(fusion) - {'method', 'folds', 'strength'}:
            raise ValueError('fusion accepts method/folds/strength')
        if fusion.get('method') not in ('equal', 'simplex', 'logistic') or type(fusion.get('folds', 5)) is not int or fusion.get('folds', 5) not in (3, 5):
            raise ValueError('fusion method equal/simplex/logistic; folds 3 or 5')
        number(fusion.get('strength', .1), 'fusion strength', .000001, 100)
        if any(m['weight'] <= 0 for m in members):
            raise ValueError('OOF members must all have positive weight')
        result['fusion'] = dict(method=fusion['method'], folds=fusion.get('folds', 5), strength=fusion.get('strength', .1))
    return result
