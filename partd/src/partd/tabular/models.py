"""CPU candidates and reusable probability combinations; no dataset identity lookup."""
import copy
import numpy as np
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import FeatureRules, TabularEncoder, CrossFittedStatistics

ALGORITHMS = ('lightgbm', 'catboost', 'xgboost', 'extra_trees')


def fit_candidate(X, y, spec, seed=42):
    allowed = {'algorithm', 'params', 'rules', 'encoding', 'target_columns', 'smooth', 'specialist'}
    if not isinstance(spec, dict) or set(spec) - allowed or spec.get('algorithm') not in ALGORITHMS:
        raise ValueError('invalid tabular candidate specification')
    y = np.asarray(y)
    if X.empty or len(X) != len(y) or set(np.unique(y)) != {0, 1}:
        raise ValueError('tabular tools currently require binary 0/1 labels and nonempty training rows')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('invalid random seed')
    if spec.get('specialist'):
        options = spec['specialist']
        if set(options) - {'group_column', 'weight', 'min_rows', 'local_params'}:
            raise ValueError('invalid specialist options')
        column = options['group_column']
        weight = float(options.get('weight', .25))
        if column not in X or not 0 <= weight <= 1:
            raise ValueError('invalid specialist group or weight')
        base = {k: v for k, v in spec.items() if k != 'specialist'}
        global_model = fit_candidate(X, y, base, seed)
        models = {}
        groups = X[column].astype(str)
        for group in sorted(groups.unique()):
            mask = (groups == group).to_numpy()
            if mask.sum() < options.get('min_rows', 80) or len(np.unique(y[mask])) < 2:
                continue
            local = copy.deepcopy(base)
            local['params'] = {**base.get('params', {}), **options.get('local_params', {})}
            models[group] = fit_candidate(X.loc[mask], y[mask], local, seed)
        return GroupBlend(global_model, models, column, weight)
    algorithm = spec['algorithm']
    from .execution import ACTIVE_METER
    meter = ACTIVE_METER.get()
    reservation = meter.reserve(algorithm) if meter is not None else None
    params = dict(spec.get('params', {}))
    if any(name in params for name in ['random_state', 'random_seed', 'cat_features', 'categorical_feature']):
        raise ValueError('random seed and column metadata are derived by D, not model params')
    builder = FeatureRules(spec.get('rules', {}))
    frame = builder.fit_transform(X)
    steps = [('feature_rules', builder)]
    if spec.get('target_columns'):
        statistics = CrossFittedStatistics(tuple(spec['target_columns']), spec.get('smooth', 10.), seed)
        frame = statistics.fit_transform(frame, y)
        steps.append(('cross_fitted_statistics', statistics))
    mode = spec.get('encoding', 'catboost' if algorithm == 'catboost' else 'onehot')
    if (algorithm == 'catboost' and mode != 'catboost') or (algorithm in {'xgboost', 'extra_trees'} and mode != 'onehot'):
        raise ValueError('CatBoost needs catboost encoding; XGBoost/ExtraTrees currently need onehot')
    encoder = TabularEncoder(mode)
    matrix = encoder.fit_transform(frame)
    steps.append(('encoding', encoder))
    if algorithm == 'catboost':
        from catboost import CatBoostClassifier
        defaults = dict(iterations=1000, depth=6, learning_rate=.05, l2_leaf_reg=5,
                        thread_count=4, allow_writing_files=False, verbose=False, task_type='CPU')
        defaults.update(params)
        defaults.update(random_seed=seed, cat_features=[frame.columns.get_loc(c) for c in encoder.categorical_],
                        allow_writing_files=False)
        classifier = CatBoostClassifier(**defaults)
    elif algorithm == 'xgboost':
        from xgboost import XGBClassifier
        defaults = dict(n_estimators=700, max_depth=5, learning_rate=.04, min_child_weight=3,
                        reg_lambda=3., subsample=.85, colsample_bytree=.9,
                        tree_method='hist', device='cpu', n_jobs=4, eval_metric='logloss')
        defaults.update(params)
        classifier = XGBClassifier(**defaults, random_state=seed)
    elif algorithm == 'extra_trees':
        imputer = SimpleImputer(strategy='median', keep_empty_features=True)
        matrix = imputer.fit_transform(matrix)
        steps.append(('imputer', imputer))
        defaults = dict(n_estimators=600, min_samples_leaf=2, max_features=.8, n_jobs=4)
        defaults.update(params)
        classifier = ExtraTreesClassifier(**defaults, random_state=seed)
    else:
        from lightgbm import LGBMClassifier
        defaults = dict(n_estimators=700, learning_rate=.05, num_leaves=31, min_child_samples=20,
                        reg_lambda=1., colsample_bytree=.9, subsample=.9, subsample_freq=1,
                        n_jobs=4, verbosity=-1, deterministic=True, force_col_wise=True)
        defaults.update(params)
        classifier = LGBMClassifier(**defaults, random_state=seed)
    classifier.fit(matrix, y)
    if meter is not None:
        meter.finish(reservation)
    steps.append(('classifier', classifier))
    return Pipeline(steps)


class GroupBlend:
    def __init__(self, global_model, models, group_column, weight):
        self.global_model, self.models = global_model, models
        self.group_column, self.weight = group_column, weight

    def predict_proba(self, X):
        p = self.global_model.predict_proba(X)[:, 1]
        groups = X[self.group_column].astype(str)
        for group, model in self.models.items():
            mask = (groups == group).to_numpy()
            if mask.any():
                p[mask] = (1-self.weight)*p[mask] + self.weight*model.predict_proba(X.loc[mask])[:, 1]
        return np.column_stack([1-p, p])


class ProbabilityEnsemble:
    def __init__(self, models, weights=None, threshold=.5, meta=None):
        self.models = models
        weights = np.ones(len(models)) if weights is None else np.asarray(weights, dtype=float)
        if not len(models) or len(weights) != len(models) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError('ensemble needs finite nonnegative weights matching its models')
        if not np.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError('threshold must be strictly between zero and one')
        self.weights = weights / weights.sum()
        self.threshold, self.meta = threshold, meta
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        base = np.column_stack([model.predict_proba(X)[:, 1] for model in self.models])
        p = base @ self.weights if self.meta is None else self.meta.predict_proba(logit(np.clip(base, .001, .999)))[:, 1]
        return np.column_stack([1-p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def fit_blend(oof, labels, method='equal', strength=.1):
    """Learn from training OOF only; returned in-sample meta scores are not CV estimates."""
    oof = np.asarray(oof, dtype=float)
    labels = np.asarray(labels)
    if oof.ndim != 2 or len(oof) != len(labels) or not np.isfinite(oof).all() or np.any((oof < 0) | (oof > 1)):
        raise ValueError('invalid OOF probabilities')
    uniform = np.ones(oof.shape[1]) / oof.shape[1]
    if method == 'equal':
        return dict(weights=uniform, meta=None, fitted_probabilities=oof @ uniform)
    if method == 'logistic':
        meta = LogisticRegression(C=strength, max_iter=1500).fit(logit(np.clip(oof, .001, .999)), labels)
        return dict(weights=uniform, meta=meta, fitted_probabilities=meta.predict_proba(logit(np.clip(oof, .001, .999)))[:, 1])
    if method != 'simplex' or strength < 0:
        raise ValueError('invalid combination method/strength')
    def objective(weights):
        p = np.clip(oof @ weights, 1e-7, 1-1e-7)
        return -np.mean(labels*np.log(p)+(1-labels)*np.log1p(-p))+strength*np.sum((weights-uniform)**2)
    solution = minimize(objective, uniform, method='SLSQP', bounds=[(0., 1.)]*len(uniform),
                        constraints={'type': 'eq', 'fun': lambda weights: weights.sum()-1},
                        options={'ftol': 1e-10, 'maxiter': 200})
    if not solution.success:
        raise RuntimeError(solution.message)
    weights = np.maximum(solution.x, 0)
    weights /= weights.sum()
    return dict(weights=weights, meta=None, fitted_probabilities=oof @ weights)
