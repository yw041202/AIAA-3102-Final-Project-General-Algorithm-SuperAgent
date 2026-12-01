"""Explicit column rules; every learned transform is fitted on training rows only."""
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, TargetEncoder


def categorical(series):
    values = series.astype('string').str.strip()
    return values.mask(values.str.lower().isin(['', 'nan', 'none', 'null', '?']))


class FeatureRules(BaseEstimator, TransformerMixin):
    def __init__(self, rules=None):
        self.rules = rules

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        if not self.columns_ or X.columns.duplicated().any():
            raise ValueError('unique nonempty feature columns are required')
        rules = self.rules or {}
        allowed = {'numeric_columns', 'ordinal_maps', 'frequency_columns', 'crosses',
                   'selected_values', 'aggregates', 'sums', 'drop_columns'}
        if set(rules) - allowed:
            raise ValueError('unknown feature rule fields')
        references = [*rules.get('numeric_columns', []), *rules.get('ordinal_maps', {}),
                      *rules.get('frequency_columns', []), *rules.get('drop_columns', [])]
        for columns in rules.get('crosses', []):
            references.extend(columns)
        for rule in rules.get('selected_values', []):
            references.extend([rule['selector'], *rule['columns'].values()])
        for rule in [*rules.get('aggregates', []), *rules.get('sums', [])]:
            references.extend(rule['columns'])
        if not set(references) <= set(self.columns_):
            raise ValueError('feature rules reference absent input columns')
        self.frequency_ = {c: categorical(X[c]).fillna('__MISSING__').value_counts(normalize=True).to_dict()
                           for c in rules.get('frequency_columns', [])}
        return self

    def transform(self, X):
        if list(X.columns) != self.columns_:
            raise ValueError('raw feature columns/order differ from training')
        rules = self.rules or {}
        out = X.copy()
        for c in rules.get('numeric_columns', []):
            out[c] = pd.to_numeric(categorical(X[c]), errors='raise').astype(float)
        for c, mapping in rules.get('ordinal_maps', {}).items():
            raw = categorical(X[c])
            out['num_order_' + c] = raw.map(mapping).astype(float)
            out['num_missing_' + c] = raw.isna().astype(float)
        for c, mapping in self.frequency_.items():
            out['num_frequency_' + c] = categorical(X[c]).fillna('__MISSING__').map(mapping).fillna(0).astype(float)
        for columns in rules.get('crosses', []):
            out['cross_' + '_'.join(columns)] = pd.Series(
                [json.dumps(v, ensure_ascii=False, separators=(',', ':')) for v in
                 zip(*(categorical(X[c]).fillna('__MISSING__').tolist() for c in columns))], index=X.index)
        for rule in rules.get('selected_values', []):
            values = pd.Series(np.nan, index=X.index, dtype=float)
            selector = categorical(X[rule['selector']])
            for value, column in rule['columns'].items():
                mapped = categorical(X[column]).map(rule['value_map']).astype(float)
                values.loc[selector == value] = mapped.loc[selector == value]
            out['num_' + rule['name']] = values
            out['num_' + rule['name'] + '_missing'] = values.isna().astype(float)
        for rule in rules.get('aggregates', []):
            values = pd.DataFrame({c: categorical(X[c]).map(rule['value_map']).astype(float) for c in rule['columns']})
            out['num_' + rule['name'] + '_mean'] = values.mean(axis=1)
            out['num_' + rule['name'] + '_max'] = values.max(axis=1)
            out['num_' + rule['name'] + '_missing'] = values.isna().sum(axis=1).astype(float)
        for rule in rules.get('sums', []):
            out['num_' + rule['name']] = sum(pd.to_numeric(X[c], errors='raise').astype(float) for c in rule['columns'])
        return out.drop(columns=rules.get('drop_columns', []))


class CrossFittedStatistics(BaseEstimator, TransformerMixin):
    def __init__(self, columns=(), smooth=10., seed=42):
        self.columns, self.smooth, self.seed = columns, smooth, seed

    def _input(self, X):
        return pd.DataFrame({c: categorical(X[c]).fillna('__MISSING__') for c in self.columns}, index=X.index)

    def _output(self, X, values):
        out = X.drop(columns=list(self.columns)).copy()
        for i in range(len(self.columns)):
            out[f'num_target_statistic_{i}'] = values[:, i]
        return out

    def fit_transform(self, X, y, **kwargs):
        self.encoder_ = TargetEncoder(target_type='binary', smooth=self.smooth, cv=5, shuffle=True, random_state=self.seed)
        return self._output(X, self.encoder_.fit_transform(self._input(X), y))

    def fit(self, X, y):
        self.encoder_ = TargetEncoder(target_type='binary', smooth=self.smooth, cv=5, shuffle=True, random_state=self.seed).fit(self._input(X), y)
        return self

    def transform(self, X):
        return self._output(X, self.encoder_.transform(self._input(X)))


class TabularEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, mode='onehot'):
        self.mode = mode

    def fit(self, X, y=None):
        if self.mode not in {'onehot', 'native', 'catboost'}:
            raise ValueError('encoding must be onehot, native or catboost')
        self.columns_ = list(X.columns)
        self.numeric_ = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
        self.categorical_ = [c for c in X if c not in self.numeric_]
        self.categories_ = {c: sorted(categorical(X[c]).dropna().unique().tolist()) for c in self.categorical_}
        if self.mode == 'onehot' and self.categorical_:
            self.onehot_ = OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float64).fit(
                pd.DataFrame({c: categorical(X[c]).fillna('__MISSING__') for c in self.categorical_}))
        return self

    def transform(self, X):
        if list(X.columns) != self.columns_:
            raise ValueError('engineered features differ from training')
        numeric = {c: pd.to_numeric(categorical(X[c]), errors='raise').astype(float) for c in self.numeric_}
        if any(np.isinf(v.to_numpy()).any() for v in numeric.values()):
            raise ValueError('numeric infinity is not supported')
        if self.mode == 'onehot':
            parts = []
            if self.numeric_:
                parts.append(sparse.csr_matrix(np.column_stack([numeric[c] for c in self.numeric_])))
            if self.categorical_:
                parts.append(self.onehot_.transform(pd.DataFrame({c: categorical(X[c]).fillna('__MISSING__') for c in self.categorical_})))
            return sparse.hstack(parts, format='csr')
        out = X.copy()
        for c in self.numeric_:
            out[c] = numeric[c]
        for c in self.categorical_:
            raw = categorical(X[c])
            out[c] = raw.fillna('__MISSING__').astype(str) if self.mode == 'catboost' else pd.Categorical(raw, categories=self.categories_[c])
        return out
