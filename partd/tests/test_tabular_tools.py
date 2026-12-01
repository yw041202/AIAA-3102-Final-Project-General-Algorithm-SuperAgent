"""Check actual fitting, state reuse, label-free CLI and failure boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
pd = pytest.importorskip('pandas')

from partd.tabular.features import FeatureRules, CrossFittedStatistics
from partd.tabular.models import fit_candidate, ProbabilityEnsemble, fit_blend
from partd.tabular.artifacts import save_bundle, load_bundle
from partd.tabular.__main__ import train, predict, binary_labels


def fixture():
    rng=np.random.default_rng(125)
    n=100
    x=pd.DataFrame({'amount':rng.normal(size=n).astype(str),
                    'kind':rng.choice(['red','blue','green'],n)})
    y=((pd.to_numeric(x.amount)+.7*(x.kind=='red'))>0).to_numpy().astype(int)
    return x,y


@pytest.mark.parametrize('algorithm',['catboost','xgboost','extra_trees','lightgbm'])
def test_complete_bundle_in_new_process(tmp_path,algorithm):
    if algorithm!='extra_trees':pytest.importorskip(algorithm)
    x,y=fixture()
    params={'iterations':15,'depth':3} if algorithm=='catboost' else {'n_estimators':15}
    spec=dict(algorithm=algorithm,params=params,rules={'numeric_columns':['amount']})
    model=ProbabilityEnsemble([fit_candidate(x,y,spec,42)])
    val=pd.DataFrame({'amount':['','0.5','-0.5'],'kind':['unseen','red','?']})
    expected=model.predict_proba(val)[:,1]
    directory=tmp_path/'artifact'
    save_bundle(directory,model,list(x),algorithms=[algorithm])
    frame=val.copy();frame['sample_id']=['p0','p1','p2'];frame['label']=['do not read']*3
    input_path=tmp_path/'input.csv';frame.to_csv(input_path,index=False)
    output=tmp_path/'prediction.csv'
    env=os.environ.copy()
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[1]/'src')
    done=subprocess.run([sys.executable,'-m','partd.tabular','predict','--artifact',str(directory),
                         '--input',str(input_path),'--output',str(output)],env=env,cwd=tmp_path,
                        capture_output=True,text=True,timeout=45)
    assert done.returncode==0,done.stdout+done.stderr
    actual=pd.read_csv(output)
    assert actual.sample_id.tolist()==['p0','p1','p2']
    np.testing.assert_allclose(actual.probability_1,expected,atol=1e-12,rtol=0)
    assert json.loads(Path(str(output)+'.metadata.json').read_text())['labels_read'] is False
    assert np.isfinite(actual.probability_1).all()
    with pytest.raises(FileExistsError):predict(directory,input_path,output)
    # A corrupted artifact must be rejected before deserialization.
    with (directory/'model.joblib').open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='checksum'):load_bundle(directory)


def test_train_csv_separation_and_new_categories(tmp_path):
    x,y=fixture()
    for name,part in [('train',slice(0,75)),('val',slice(75,None))]:
        frame=x.iloc[part].copy();frame['label']=y[part]
        frame['sample_id']=[f'{name}:{i}' for i in range(len(frame))]
        frame.to_csv(tmp_path/(name+'.csv'),index=False)
    request=dict(schema_version=1,data=dict(source='tabular_csv',train_csv='train.csv',validation_csv='val.csv',
                    feature_columns=list(x)),candidate=dict(algorithm='extra_trees',params={'n_estimators':15},
                    rules={'numeric_columns':['amount']}),seeds=[42,17],output_dir='model')
    path=tmp_path/'request.json';path.write_text(json.dumps(request))
    result=train(path)
    assert result['status']=='success' and result['selection_owner']=='A'
    assert not result['test_data_used']
    request['data']['test_csv']='forbidden.csv'
    request['output_dir']='different'
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='test paths'):train(path)


def test_train_only_statistics_and_unknown_frequency():
    x=pd.DataFrame({'kind':['a','a','b','b','c','c']*4})
    y=np.array([0,0,1,1,0,1]*4)
    rule=FeatureRules({'frequency_columns':['kind']}).fit(x)
    assert rule.transform(pd.DataFrame({'kind':['new']})).num_frequency_kind.iloc[0]==0
    stats=CrossFittedStatistics(('kind',),smooth=2.)
    cross=stats.fit_transform(x,y)
    full=stats.transform(x)
    assert not np.allclose(cross,full)
    assert np.isfinite(stats.transform(pd.DataFrame({'kind':['new']})).to_numpy()).all()
    with pytest.raises(ValueError,match='absent'):FeatureRules({'crosses':[['missing','kind']]}).fit(x)


def test_blend_weight_constraints_and_validation():
    rng=np.random.default_rng(5)
    y=rng.integers(0,2,100)
    p=np.column_stack([np.clip(.15+.7*y+rng.normal(0,.2,100),.01,.99),rng.uniform(.1,.9,100)])
    result=fit_blend(p,y,'simplex',.05)
    assert (result['weights']>=0).all()
    assert result['weights'].sum()==pytest.approx(1)
    assert result['weights'][0]>result['weights'][1]
    with pytest.raises(ValueError):ProbabilityEnsemble([object()],[-1])
    with pytest.raises(ValueError):ProbabilityEnsemble([object()],threshold=1.)


def test_binary_labels_are_not_silently_truncated():
    np.testing.assert_array_equal(binary_labels(['0','1']),[0,1])
    for bad in [[0,.7,1],[0,2,1],[0,np.nan,1]]:
        with pytest.raises(ValueError,match='exactly binary'):binary_labels(bad)


def test_specialist_unknown_group_falls_back_to_global():
    pytest.importorskip('lightgbm')
    x,y=fixture()
    spec=dict(algorithm='lightgbm',params={'n_estimators':10},rules={'numeric_columns':['amount']},
              specialist=dict(group_column='kind',min_rows=10,weight=.25))
    model=fit_candidate(x,y,spec)
    unseen=pd.DataFrame({'amount':['1.'],'kind':['unseen']})
    np.testing.assert_allclose(model.predict_proba(unseen),model.global_model.predict_proba(unseen))


def test_b_loader_never_reads_test(tmp_path,monkeypatch):
    from partd.demo_data import create_partb_inputs
    from partd.partb_adapter import import_partb
    repo=Path(__file__).resolve().parents[2]
    folder=tmp_path/'fixture'
    create_partb_inputs(folder,repo/'partb')
    module=import_partb(str(repo/'partb'))
    original=module.DataModule._read
    reads=[]
    def development_only(self,name,with_labels):
        assert name in {'train','val'}
        reads.append(name)
        return original(self,name,with_labels)
    monkeypatch.setattr(module.DataModule,'_read',development_only)
    request=dict(schema_version=1,data=dict(source='partb',config_path='config.json',data_root='.',
                    partb_root=str(repo/'partb'),preprocess_options={}),candidate=dict(algorithm='extra_trees',
                    params={'n_estimators':10},rules={'numeric_columns':['amount']}),output_dir='model')
    path=folder/'new-request.json';path.write_text(json.dumps(request))
    assert train(path)['status']=='success'
    assert set(reads)=={'train','val'}


def test_oof_fits_transform_state_in_each_fold():
    from partd.tabular.cv import training_oof
    x,y=fixture()
    p,report=training_oof(x,y,dict(algorithm='extra_trees',params={'n_estimators':10},
                                 rules={'numeric_columns':['amount']}),n_splits=3)
    assert p.shape==y.shape and np.isfinite(p).all()
    assert sum(row['validation_rows'] for row in report['folds'])==len(x)
    assert all(row['train_rows']<len(x) for row in report['folds'])


def test_fixed_plan_has_agent_supplied_weights_and_threshold(tmp_path):
    x,y=fixture()
    for name,sl in [('train',slice(0,75)),('val',slice(75,None))]:
        frame=x.iloc[sl].copy();frame['label']=y[sl]
        frame['sample_id']=[f'{name}:{i}' for i in range(len(frame))]
        frame.to_csv(tmp_path/(name+'.csv'),index=False)
    spec=dict(algorithm='extra_trees',params={'n_estimators':10},rules={'numeric_columns':['amount']})
    request=dict(schema_version=1,data=dict(source='tabular_csv',train_csv='train.csv',validation_csv='val.csv',feature_columns=list(x)),
                 plan=dict(members=[dict(candidate=spec,seed=42,weight=.3),dict(candidate=spec,seed=17,weight=.7)],threshold=.53),
                 output_dir='plan-model')
    path=tmp_path/'plan.json';path.write_text(json.dumps(request))
    assert train(path)['candidate_fit_requests']==2
    model,manifest=load_bundle(tmp_path/'plan-model')
    assert manifest['threshold']==.53
    np.testing.assert_allclose(model.weights,[.3,.7])


def test_benchmark_reproducer_on_synthetic_data(tmp_path):
    for dependency in ['catboost','xgboost','lightgbm']:pytest.importorskip(dependency)
    x,y=fixture()
    for name,sl in [('train',slice(0,75)),('val',slice(75,None))]:
        frame=x.iloc[sl].copy();frame['label']=y[sl]
        frame['sample_id']=[f'{name}:{i}' for i in range(len(frame))]
        frame.to_csv(tmp_path/(name+'.csv'),index=False)
    data=dict(source='tabular_csv',train_csv='train.csv',validation_csv='val.csv',feature_columns=list(x))
    request=tmp_path/'data-request.json';request.write_text(json.dumps(dict(data=data)))
    algorithms=['catboost','xgboost','extra_trees','lightgbm']
    specs=[dict(algorithm=a,rules={'numeric_columns':['amount']},
                params={'iterations':10,'depth':3} if a=='catboost' else {'n_estimators':10}) for a in algorithms]
    plan=dict(specifications=specs,seeds=[42,17],folds3_seed=61202,folds5_seed=61203,
              blend_subsets=[algorithms,['catboost','lightgbm']],blend_methods=[['equal',0.],['simplex',.05],['logistic',.1]])
    plan_path=tmp_path/'plan.json';plan_path.write_text(json.dumps(plan))
    script=Path(__file__).resolve().parents[1]/'examples/tabular_benchmark.py'
    child=subprocess.run([sys.executable,str(script),'--development',str(request),'--plan',str(plan_path),
                          '--output',str(tmp_path/'benchmark')],capture_output=True,text=True,timeout=90)
    assert child.returncode==0,child.stdout+child.stderr
    summary=json.loads((tmp_path/'benchmark/summary.json').read_text())
    assert summary['status']=='complete' and not summary['test_data_used']
    assert len(summary['seed_validation'])==2
    assert load_bundle(tmp_path/'benchmark/selected')[1]['training']['official_autonomous_result'] is False
