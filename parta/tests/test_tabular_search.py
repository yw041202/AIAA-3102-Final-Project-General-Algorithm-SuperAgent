import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from parta.agent import load_task, run
from parta.demo import make_fixture
from parta.decisions import parse_decision, runtime_capabilities
from parta.tabular_search import EnsembleExploration, options, configure_capabilities
from partd.tabular.planning import normalize_plan
from partd.tabular.execution import execute_plan, common_folds, Cache, FitMeter
from partd.tabular.artifacts import load_bundle


def candidate(depth=3):
    return dict(algorithm='extra_trees', encoding='onehot',
                params=dict(n_estimators=4,max_depth=depth,n_jobs=1),rules={'numeric_columns':['x']})


def member(depth=3, seed=42):
    return dict(candidate=candidate(depth),seed=seed,weight=1)


def plan(fusion=None):
    p = dict(members=[member(),member(4)],threshold=.5)
    if fusion: p['fusion'] = dict(method=fusion,folds=5,strength=.1)
    return p


def data():
    X=pd.DataFrame({'x':np.arange(100).astype(str),'color':['a','b']*50})
    y=np.arange(100)%2
    val=pd.DataFrame({'x':np.arange(100,120).astype(str),'color':['a','b']*10})
    return X,y,[f't{i}' for i in range(100)],val,np.arange(20)%2,[f'v{i}' for i in range(20)],{'source':'synthetic'}


def deployment(tmp_path, name='e1', **overrides):
    return dict(limits={'max_fit_calls':100,'max_experiment_fit_calls':100,**overrides},
        ledger_path=str(tmp_path/'budget.json'),cache_dir=str(tmp_path/'cache'),split_seed=42,experiment_id=name)


def test_full_reference_is_expressible_and_compact_weights_preserved():
    root=Path(__file__).resolve().parents[2]
    p=json.loads((root/'partd/evidence/tabular-20261201/reference-request.json').read_text())['plan']
    result=normalize_plan(p,{'allowed_seeds':[42,17,123,2026,61201]},enforce_seeds=True)
    assert len(result['members'])==16
    assert len({m['seed'] for m in result['members']})==5
    compact=normalize_plan({'groups':[{'candidate':candidate(),'seeds':[42,17],'weight':.4},
                                    {'candidate':candidate(4),'seeds':[42],'weight':.6}]})
    assert [m['weight'] for m in compact['members']]==[.2,.2,.6]


@pytest.mark.parametrize('mutate',[
    lambda p:p.update(threshold=.6),
    lambda p:p['members'].append(copy.deepcopy(p['members'][0])),
    lambda p:p['members'][0].update(seed=999),
    lambda p:p['members'][0].update(weight=float('nan')),
    lambda p:p['members'][0]['candidate'].update(encoding='native'),
    lambda p:p['members'][0]['candidate']['params'].update(random_state=7),
    lambda p:p['members'][0]['candidate']['params'].update(bagging_seed=7),
    lambda p:[m.update(weight=1e308) for m in p['members']],
    lambda p:p['members'][0]['candidate'].update(specialist={'group_column':'color','local_params':{'n_jobs':20}}),
    lambda p:p.update(fusion={'method':'logistic','folds':2}),
])
def test_bad_plans_rejected(mutate):
    p=plan();mutate(p)
    with pytest.raises((ValueError,TypeError)):
        normalize_plan(p,{'allowed_seeds':[42]},enforce_seeds=True)


def test_parser_rejects_unavailable_backend():
    caps=runtime_capabilities('tabular')
    record=next(m for m in caps['models'] if m['name']=='tabular_ensemble')
    record['available_algorithms']=['lightgbm']
    d={'action':'experiment','reason':'probe','preprocess_options':{},'model':{'name':'tabular_ensemble','params':plan()}}
    with pytest.raises(ValueError,match='unavailable'):parse_decision(json.dumps(d),'tabular',caps)


def test_probe_removes_failed_backends_and_does_not_inherit_secrets(monkeypatch):
    import parta.tabular_search as search
    caps=runtime_capabilities('tabular')
    record=next(m for m in caps['models'] if m['name']=='tabular_ensemble')
    record['available_algorithms']=['extra_trees','xgboost']
    monkeypatch.setenv('AIAA3102_API_KEY','test-secret-not-a-real-key')
    class Result:
        returncode=3221226505
    def probe(args,**kwargs):
        assert 'AIAA3102_API_KEY' not in kwargs['env']
        r=Result();r.returncode=0 if args[-1]=='extra_trees' else 3221226505;return r
    monkeypatch.setattr(search.subprocess,'run',probe)
    result=configure_capabilities(caps,options({}))
    assert record['available_algorithms']==['extra_trees']
    assert result['xgboost']['status']=='unavailable'


def test_failed_fit_keeps_reservation_and_specialists_count(tmp_path):
    args=data();p=plan();p['members']=[member()]
    p['members'][0]['candidate']['specialist']={'group_column':'x','min_rows':2}
    # Two mixed-label groups: one global and two local classifiers.
    args=list(args);args[0]['x']=[str(i//50) for i in range(100)]
    r=execute_plan(*args,p,deployment(tmp_path),tmp_path/'model')
    assert r['training']['classifier_fit_calls']==3
    meter=FitMeter(tmp_path/'other.json',10,1,'same')
    meter.reserve('extra_trees')
    again=FitMeter(tmp_path/'other.json',10,1,'same')
    with pytest.raises(ValueError,match='budget exhausted'):again.reserve('extra_trees')


def test_deployment_thread_limit_applies_to_implicit_backend_defaults():
    p=plan();p['members'][0]['candidate']['params'].pop('n_jobs')
    normalized=normalize_plan(p,{'threads':1})
    assert normalized['members'][0]['candidate']['params']['n_jobs']==1


def test_quarantine_precedes_discovery_and_paid_planning():
    caps=runtime_capabilities('tabular')
    health=configure_capabilities(caps,options({'health_check':False,'disabled_algorithms':['xgboost']}))
    record=next(m for m in caps['models'] if m['name']=='tabular_ensemble')
    assert 'xgboost' not in record['available_algorithms']
    assert health['xgboost']['status']=='disabled'
    with pytest.raises(ValueError):options({'disabled_algorithms':['unknown']})


def test_group_folds_are_aligned_and_do_not_split_duplicates():
    X,y,*_=data();X=pd.concat([X,X],ignore_index=True);y=np.tile(y,2)
    folds,assignments=common_folds(X,y,5,42)
    assert (assignments[:100]==assignments[100:]).all()
    assert sorted(np.concatenate([held for _,held in folds]).tolist())==list(range(200))
    for train,held in folds:assert not set(train)&set(held)


@pytest.mark.parametrize('method',['equal','simplex','logistic'])
def test_real_oof_cache_reload_and_alignment(tmp_path,method):
    p=plan(method)
    r=execute_plan(*data(),p,deployment(tmp_path),tmp_path/'first')
    assert r['training']['classifier_fit_calls']==12 # 2 * (5 folds + full fit)
    assert not r['training']['meta_training_fit']['unbiased_cv_estimate']
    model,manifest=load_bundle(tmp_path/'first')
    pred=pd.read_csv(tmp_path/'first/validation_predictions.csv')
    assert np.allclose(model.predict_proba(data()[3])[:,1],pred.probability_1)
    matrix=np.load(tmp_path/'first/training_oof.npy')
    align=json.loads((tmp_path/'first/oof_alignment.json').read_text())
    assert matrix.shape==(100,2) and align['sample_ids']==data()[2]
    r2=execute_plan(*data(),p,deployment(tmp_path,'e2'),tmp_path/'second')
    assert r2['training']['classifier_fit_calls']==0 and r2['training']['cache_hits']==4
    assert (tmp_path/'first/validation_predictions.csv').read_bytes()==(tmp_path/'second/validation_predictions.csv').read_bytes()
    changed=list(data());changed[1]=1-changed[1]
    r3=execute_plan(*changed,p,deployment(tmp_path,'e3'),tmp_path/'changed')
    assert r3['training']['classifier_fit_calls']==12 # changed labels invalidate cache


def test_budget_reserved_before_fit_and_not_reset(tmp_path):
    with pytest.raises(ValueError,match='budget exhausted'):
        execute_plan(*data(),plan('logistic'),deployment(tmp_path,max_fit_calls=2),tmp_path/'no-output')
    ledger=json.loads((tmp_path/'budget.json').read_text())
    assert len(ledger['entries'])==2
    assert not (tmp_path/'no-output').exists()
    with pytest.raises(ValueError,match='budget exhausted'):
        execute_plan(*data(),plan(),deployment(tmp_path,'e2',max_fit_calls=2),tmp_path/'still-no-output')


def test_cache_corruption_rejected_and_key_includes_settings(tmp_path):
    cache=Cache(tmp_path,{'data':'same','source':'v1'})
    assert cache.get('oof',member(),lambda:np.array([.2,.8]),extra=[0,1]) is not None
    assert cache.get('oof',member(4),lambda:np.array([.3,.7]),extra=[0,1]) is not None
    assert cache.misses==2
    for file in tmp_path.glob('*.joblib'): file.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):cache.get('oof',member(),lambda:None,extra=[0,1])


def test_stage_failures_bounded_and_stop_guarded(tmp_path):
    cfg={'seed':42,'tabular_search':{'health_check':False,'limits':{'allowed_seeds':[42,17]}}}
    e=EnsembleExploration(cfg,runtime_capabilities('tabular'),tmp_path)
    assert e.snapshot('coverage')['required_stage'] is None
    assert e.snapshot('refinement')['required_stage']=='multiseed'
    with pytest.raises(ValueError):e.validate({'action':'stop'},'multiseed')
    d={'action':'experiment','model':{'name':'tabular_ensemble','params':{'members':[member(),member(seed=17)]}}}
    e.observe(d,False);e.observe(d,False)
    assert e.snapshot('refinement')['failure_limited']==['multiseed']
    assert e.snapshot('refinement')['required_stage']=='oof_fusion'


def test_real_c_agent_requires_multiseed_and_oof_despite_patience_one(tmp_path,monkeypatch):
    import parta.agent as agent
    cfg=load_task(make_fixture(tmp_path/'d'))
    for split,count in [('train',100),('val',20)]:
        p=tmp_path/'d'/f'{split}.csv';frame=pd.read_csv(p)
        frame=pd.DataFrame({'id':[f'{split}_{i}' for i in range(count)],'color':['blue','red']*(count//2),
                            'size':np.arange(count),'label':np.arange(count)%2});frame.to_csv(p,index=False)
    cfg.update(max_steps=5,patience=1,tabular_search=options({'health_check':False,'limits':{'allowed_seeds':[42,17]}}))
    caps=runtime_capabilities('tabular');caps['models']=[m for m in caps['models'] if m['name']=='tabular_ensemble']
    caps['models'][0]['available_algorithms']=['extra_trees']
    monkeypatch.setattr(agent,'runtime_capabilities',lambda *a:copy.deepcopy(caps))
    def spec(depth):
        x=candidate(depth);x['rules']['numeric_columns']=['size'];return x
    class Planner:
        contexts=[]
        def summary(self):return {'offline':True}
        def propose(self,c):
            self.contexts.append(copy.deepcopy(c))
            stage=c['ensemble_exploration']['required_stage']
            if stage=='multiseed':p={'groups':[{'candidate':spec(3),'seeds':[42,17],'weight':1}]}
            elif stage=='oof_fusion':p={'groups':[{'candidate':spec(3),'seeds':[42,17],'weight':1},{'candidate':spec(4),'seeds':[42],'weight':1}], 'fusion':{'method':'logistic','folds':5}}
            else:return {'request_status':'success','output_text':json.dumps({'action':'stop','reason':'completed'})}
            return {'request_status':'success','output_text':json.dumps({'action':'experiment','reason':'required stage','model':{'name':'tabular_ensemble','params':p},'preprocess_options':{}})}
    planner=Planner();r=run(cfg,planner=planner,offline=True)
    assert r['status']=='success',r
    assert r['ensemble_exploration']['successful']==['multiseed','oof_fusion']
    assert len(r['history'])==2
    assert r['prediction']['n_predictions']==12
    assert 'DO_NOT_READ_TEST_LABEL' not in json.dumps(planner.contexts)
    assert r['ensemble_exploration']['training_budget']['classifier_fit_calls']==18


@pytest.mark.parametrize('status',['error','budget_exceeded','success_uncertain'])
def test_ensemble_never_overrides_api_stop(tmp_path,status):
    cfg=load_task(make_fixture(tmp_path/'d'));cfg['tabular_search']=options({'health_check':False,'limits':{'allowed_seeds':[42,17]}})
    class Planner:
        def summary(self):return {}
        def propose(self,c):return {'request_status':status}
    r=run(cfg,planner=Planner(),offline=True)
    assert r['stop_reason']==status and not r['history']
