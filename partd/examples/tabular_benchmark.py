"""Reproduce a supplied development plan. This is an experiment driver, not the Agent."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'partd/src'))
from partd.tabular.__main__ import load_development
from partd.tabular.artifacts import write_json,save_bundle
from partd.tabular.cv import training_oof
from partd.tabular.models import fit_candidate,ProbabilityEnsemble,fit_blend


def metrics(y,p,t=.5):
    correct=int(np.sum((p>=t)==y))
    return dict(accuracy=correct/len(y),correct=correct,total=len(y),log_loss=float(log_loss(y,p)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--development',required=True,help='JSON object with a data field in the tabular request format')
    parser.add_argument('--plan',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    request_path=Path(args.development).resolve()
    request=json.loads(request_path.read_text(encoding='utf-8'))
    plan=json.loads(Path(args.plan).read_text(encoding='utf-8'))
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    X,y,ids,val,labels,val_ids,provenance=load_development(request['data'],request_path.parent)
    if set(ids)&set(val_ids):raise ValueError('training/validation IDs overlap')
    write_json(out/'plan.json',plan)
    rows=[]
    for i,spec in enumerate(plan['specifications'],1):
        p,cv=training_oof(X,y,spec,n_splits=3,seed=42,split_seed=plan['folds3_seed'])
        name=f'd{i:03d}_{spec["algorithm"]}'
        np.save(out/(name+'-3fold-oof.npy'),p,allow_pickle=False)
        rows.append(dict(candidate=name,spec=spec,training_oof=metrics(y,p),folds=cv['folds']))
        write_json(out/'screen-results.json',rows)
        print(json.dumps(dict(stage='screen',candidate=name,**metrics(y,p))),flush=True)
    algorithms=list(dict.fromkeys(spec['algorithm'] for spec in plan['specifications']))
    leaders=[sorted([r for r in rows if r['spec']['algorithm']==algorithm],
                    key=lambda r:(-r['training_oof']['accuracy'],r['training_oof']['log_loss']))[0]
             for algorithm in algorithms]
    write_json(out/'locked-leaders.json',dict(leaders=leaders,official_validation_used_for_choice=False))
    oofs=[];families=[];all_seed_models=[]
    for row in leaders:
        p,cv=training_oof(X,y,row['spec'],n_splits=5,seed=42,split_seed=plan['folds5_seed'])
        np.save(out/(row['candidate']+'-5fold-oof.npy'),p,allow_pickle=False)
        oofs.append(p);row['training_5fold']=metrics(y,p)
        models=[];seed_scores=[]
        for seed in plan['seeds']:
            model=fit_candidate(X,y,row['spec'],seed);models.append(model)
            seed_scores.append(dict(seed=seed,**metrics(labels,model.predict_proba(val)[:,1])))
        families.append(ProbabilityEnsemble(models));all_seed_models.append(models)
        row['seed_scores']=seed_scores
        row['seed_mean']=float(np.mean([r['accuracy'] for r in seed_scores]))
        row['family_validation']=metrics(labels,families[-1].predict_proba(val)[:,1])
        write_json(out/'verified-leaders.json',leaders)
    oof=np.column_stack(oofs);choices=[];objects={}
    for subset in plan['blend_subsets']:
        indices=[algorithms.index(name) for name in subset]
        for method,strength in plan['blend_methods']:
            fitted=fit_blend(oof[:,indices],y,method,strength)
            learned=max(np.round(np.arange(.45,.551,.01),2),
                key=lambda t:(((fitted['fitted_probabilities']>=t)==y).mean(),-abs(t-.5)))
            for label,threshold in [('fixed',.5),('oof_fit_threshold',float(learned))]:
                name='_'.join(subset)+'_'+method+'_'+label
                model=ProbabilityEnsemble([families[i] for i in indices],fitted['weights'],threshold,fitted['meta'])
                choices.append(dict(name=name,algorithms=subset,method=method,strength=strength,
                                    threshold=threshold,weights=fitted['weights'].tolist(),
                                    validation=metrics(labels,model.predict_proba(val)[:,1],threshold)))
                objects[name]=(model,indices,fitted)
    for i,row in enumerate(leaders):
        name=algorithms[i]+'_five_seed'
        choices.append(dict(name=name,algorithms=[algorithms[i]],method='single_family',threshold=.5,
                            weights=[1.],validation=row['family_validation']))
        objects[name]=(families[i],[i],dict(weights=np.array([1.]),meta=None))
    write_json(out/'validation-combinations.json',choices)
    winner=sorted(choices,key=lambda r:(-r['validation']['accuracy'],r['validation']['log_loss']))[0]
    model,indices,fitted=objects[winner['name']]
    save_bundle(out/'selected',model,list(X),algorithms=winner['algorithms'],
                training=dict(provenance=provenance,selected=winner,leaders=leaders,test_data_used=False,
                              official_autonomous_result=False))
    p=model.predict_proba(val)[:,1]
    pd.DataFrame(dict(sample_id=val_ids,prediction=(p>=winner['threshold']).astype(int),
                      probability_0=1-p,probability_1=p)).to_csv(out/'selected/validation_predictions.csv',index=False)
    seed_scores=[]
    for k,seed in enumerate(plan['seeds']):
        alternate=ProbabilityEnsemble([all_seed_models[i][k] for i in indices],fitted['weights'],winner['threshold'],fitted['meta'])
        seed_scores.append(dict(seed=seed,**metrics(labels,alternate.predict_proba(val)[:,1],winner['threshold'])))
    summary=dict(status='complete',selected=winner,leaders=leaders,seed_validation=seed_scores,
                 seed_mean=float(np.mean([r['accuracy'] for r in seed_scores])),test_data_used=False,
                 official_autonomous_result=False,validation_tuned=True,
                 meta_fit_score_is_not_unbiased_cv=True,
                 stability_scope='All selected base families vary; learned meta and threshold remain fixed.')
    write_json(out/'summary.json',summary)
    print(json.dumps(dict(stage='complete',selected=winner)),flush=True)


if __name__=='__main__':main()
