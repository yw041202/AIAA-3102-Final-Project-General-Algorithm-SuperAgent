"""Explicit single-experiment train/predict entry point for A or C to invoke."""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from .artifacts import save_bundle, load_bundle, sha256, write_json
from .models import fit_candidate, ProbabilityEnsemble


def binary_labels(values):
    numeric=pd.to_numeric(pd.Series(values),errors='raise').to_numpy()
    if not np.isin(numeric,[0,1]).all():
        raise ValueError('labels must be exactly binary 0/1; fractional labels are not accepted')
    return numeric.astype(int)


def load_development(data, base):
    source = data.get('source')
    if source == 'partb':
        if set(data)-{'source','config_path','data_root','partb_root','preprocess_options'} or data.get('preprocess_options'):
            raise ValueError('tabular tools require raw B frames; preprocess_options must be empty')
        from partd.partb_adapter import import_partb, code_fingerprint
        root = str((base/data['partb_root']).resolve()) if data.get('partb_root') else None
        module = import_partb(root)
        loader = module.DataModule((base/data['config_path']).resolve(),(base/data['data_root']).resolve())
        if loader.modality != 'tabular':
            raise ValueError('raw tabular data is required')
        train, val = loader.load_development()
        return train.x, binary_labels(train.y), train.sample_ids.astype(str).tolist(), val.x, binary_labels(val.y), val.sample_ids.astype(str).tolist(), dict(source='partb',source_sha256=code_fingerprint(module))
    if source != 'tabular_csv' or set(data)-{'source','train_csv','validation_csv','feature_columns','target_column','id_column'}:
        raise ValueError('data.source must be partb or tabular_csv; test paths are not accepted')
    paths = [(base/data[key]).resolve() for key in ['train_csv','validation_csv']]
    if paths[0] == paths[1]:
        raise ValueError('train and validation files must differ')
    columns = data['feature_columns']
    target, id_column = data.get('target_column','label'),data.get('id_column','sample_id')
    if len(set(columns)) != len(columns) or target in columns or id_column in columns or target == id_column:
        raise ValueError('feature/label/ID columns must be distinct')
    splits=[]
    for path in paths:
        frame=pd.read_csv(path,dtype=str,keep_default_na=False)
        if not set([*columns,target,id_column])<=set(frame):
            raise ValueError('missing raw feature, label or ID columns')
        raw_y=frame[target].to_numpy()
        if not set(raw_y)<={'0','1'}:
            raise ValueError('labels must be 0/1')
        splits.extend([frame[columns],raw_y.astype(int),frame[id_column].tolist()])
    return (*splits,dict(source=source,train_sha256=sha256(paths[0]),validation_sha256=sha256(paths[1])))


def train(request_path):
    started=time.monotonic()
    path=Path(request_path).resolve()
    request=json.loads(path.read_text(encoding='utf-8'))
    if request.get('schema_version')!=1 or set(request)-{'schema_version','data','candidate','seeds','plan','output_dir'}:
        raise ValueError('invalid single-experiment tabular request')
    if ('candidate' in request)==('plan' in request):
        raise ValueError('supply exactly one candidate or a fixed ensemble plan')
    seeds=request.get('seeds',[42])
    if not isinstance(seeds,list) or not seeds or any(type(seed) is not int or not 0<=seed<2**32 for seed in seeds):
        raise ValueError('seeds must be a nonempty list of uint32 integers')
    output=(path.parent/request['output_dir']).resolve()
    if output.exists():
        raise FileExistsError('choose a new experiment output')
    X,y,ids,val,labels,val_ids,provenance=load_development(request['data'],path.parent)
    if (len(ids)!=len(set(ids)) or len(val_ids)!=len(set(val_ids)) or '' in ids or '' in val_ids or set(ids)&set(val_ids)):
        raise ValueError('train/validation IDs must be unique, nonempty and disjoint')
    if set(np.unique(labels))-set(np.unique(y)):
        raise ValueError('validation labels are absent from training')
    if 'candidate' in request:
        spec=request['candidate']
        members=[dict(candidate=spec,seed=seed,weight=1.) for seed in seeds]
        threshold=.5
    else:
        if 'seeds' in request:
            raise ValueError('fixed plan declares a seed for each member; omit root seeds')
        plan=request['plan']
        if not isinstance(plan,dict) or set(plan)-{'members','threshold'}:
            raise ValueError('invalid fixed ensemble plan')
        members=plan['members'];threshold=plan.get('threshold',.5)
        if not isinstance(members,list) or not members:
            raise ValueError('fixed plan needs members')
        for member in members:
            if not isinstance(member,dict) or set(member)!={'candidate','seed','weight'}:
                raise ValueError('each member requires candidate, seed and weight')
    weights=[member['weight'] for member in members]
    ProbabilityEnsemble([object()]*len(members),weights,threshold)  # validate before expensive fitting
    models=[fit_candidate(X,y,member['candidate'],member['seed']) for member in members]
    model=ProbabilityEnsemble(models,weights,threshold)
    p=model.predict_proba(val)[:,1]
    metrics=dict(accuracy=float(accuracy_score(labels,p>=threshold)),log_loss=float(log_loss(labels,p)))
    manifest=save_bundle(output,model,list(X.columns),algorithms=[member['candidate']['algorithm'] for member in members],
                         training=dict(members=members,threshold=threshold,provenance=provenance,rows=len(X),
                                       validation_rows=len(val),metrics=metrics,test_data_used=False,
                                       selection_owner='A'))
    pd.DataFrame(dict(sample_id=val_ids,prediction=(p>=threshold).astype(int),probability_0=1-p,
                      probability_1=p)).to_csv(output/'validation_predictions.csv',index=False)
    result=dict(event='partd.tabular.result',status='success',command='train',metrics=metrics,
                primary_metric=dict(name='accuracy',direction='maximize',value=metrics['accuracy']),
                artifact=str(output),model_sha256=manifest['model_sha256'],candidate_fit_requests=len(members),
                elapsed_seconds=time.monotonic()-started,test_data_used=False,selection_owner='A')
    write_json(output/'result.json',result)
    return result


def predict(artifact,input_path,output):
    started=time.monotonic()
    output=Path(output).resolve()
    if output.exists() or Path(str(output)+'.metadata.json').exists():
        raise FileExistsError('choose a new prediction output')
    model,manifest=load_bundle(artifact)
    columns=manifest['feature_columns']
    # Read only raw features and IDs, even if the caller's CSV also contains a label.
    frame=pd.read_csv(input_path,dtype=str,keep_default_na=False,usecols=['sample_id',*columns])
    if frame.empty or frame['sample_id'].duplicated().any() or (frame['sample_id']=='').any():
        raise ValueError('prediction requires nonempty, unique IDs')
    p=model.predict_proba(frame[columns])[:,1]
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('invalid output probabilities')
    labels=(p>=manifest['threshold']).astype(int)
    output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(sample_id=frame['sample_id'],prediction=labels,probability_0=1-p,
                      probability_1=p)).to_csv(output,index=False)
    proof=dict(event='partd.tabular.result',status='success',command='predict',rows=len(p),
               fit_calls=0,labels_read=False,threshold=manifest['threshold'],output_sha256=sha256(output),
               elapsed_seconds=time.monotonic()-started)
    write_json(str(output)+'.metadata.json',proof)
    return proof


def capabilities():
    return dict(schema_version=1,selection_owner='A',entry_point='python -m partd.tabular',
                algorithms=['lightgbm','catboost','xgboost','extra_trees'],
                task_type='binary_classification_0_1',raw_inputs=True,
                input_sources=['partb','tabular_csv'],cpu_supported=True,
                candidate_fields=['algorithm','params','rules','encoding','target_columns','smooth','specialist'],
                feature_rule_fields=['numeric_columns','ordinal_maps','frequency_columns','crosses',
                                     'selected_values','aggregates','sums','drop_columns'],
                fixed_ensemble_request=True,training_uses_test=False,existing_partd_train_dispatch_changed=False)


def main():
    parser=argparse.ArgumentParser()
    subs=parser.add_subparsers(dest='command',required=True)
    t=subs.add_parser('train');t.add_argument('--request',required=True)
    p=subs.add_parser('predict');p.add_argument('--artifact',required=True);p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    subs.add_parser('capabilities')
    args=parser.parse_args()
    try:
        if args.command=='capabilities':
            result=capabilities()
        else:
            result=train(args.request) if args.command=='train' else predict(args.artifact,args.input,args.output)
    except Exception as exc:
        print(json.dumps(dict(event='partd.tabular.result',status='failed',error_type=type(exc).__name__,error=str(exc))))
        return 1
    print(json.dumps(result))
    return 0


if __name__=='__main__':
    sys.exit(main())
