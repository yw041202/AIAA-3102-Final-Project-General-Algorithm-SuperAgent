"""Aligned training-only OOF predictions; identical raw feature rows stay together."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from .models import fit_candidate


def training_oof(X,y,spec,*,n_splits=5,seed=42,split_seed=61203):
    y=np.asarray(y)
    groups=pd.util.hash_pandas_object(X.astype(str),index=False).to_numpy()
    folds=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=split_seed)
    oof=np.empty(len(y));records=[]
    for index,(a,b) in enumerate(folds.split(X,y,groups),1):
        model=fit_candidate(X.iloc[a],y[a],spec,seed)
        p=model.predict_proba(X.iloc[b])[:,1]
        oof[b]=p
        records.append(dict(fold=index,train_rows=len(a),validation_rows=len(b),
                            accuracy=float(accuracy_score(y[b],p>=.5)),log_loss=float(log_loss(y[b],p))))
    return oof,dict(n_splits=n_splits,seed=seed,split_seed=split_seed,folds=records,
                    accuracy=float(accuracy_score(y,oof>=.5)),log_loss=float(log_loss(y,oof)),
                    grouping='identical raw feature rows; not asserted to be user identities',test_data_used=False)
