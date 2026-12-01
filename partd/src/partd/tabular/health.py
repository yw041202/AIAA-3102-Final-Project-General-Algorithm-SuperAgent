"""Small isolated fit probe; no credentials, teacher files or model API calls."""
import sys
import pandas as pd
import numpy as np
from .models import fit_candidate

if __name__ == '__main__':
    algorithm = sys.argv[1]
    params = dict(iterations=3, thread_count=1) if algorithm=='catboost' else dict(n_estimators=3,n_jobs=1)
    model = fit_candidate(pd.DataFrame({'x':[str(i%5) for i in range(40)]}), np.arange(40)%2,
        dict(algorithm=algorithm, encoding='catboost' if algorithm=='catboost' else 'onehot',
             params=params, rules={'numeric_columns':[]}),42)
    assert model.predict_proba(pd.DataFrame({'x':['0','1']})).shape == (2,2)
