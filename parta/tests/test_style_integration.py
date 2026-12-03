import json
import numpy as np
import pandas as pd
import pytest
from parta.agent import load_task, run
from parta.demo import make_fixture
from parta.decisions import parse_decision, decision_contract, DecisionValidationError
from partb import DataSplit, Preprocessor
from partd.advanced_preprocessing import AdvancedPreprocessor


def decision(analyzer='word_char', enabled=True):
    return {'action':'experiment','reason':'style integration',
            'model':{'name':'logistic_regression','params':{'C':1}},
            'preprocess_options':{'analyzer':analyzer,'style_features':enabled,'min_df':1}}


def test_contract_and_bad_type():
    assert 'style_features' in decision_contract('text')['preprocess_fields']
    for value in ('true', 1, None, []):
        with pytest.raises(DecisionValidationError): parse_decision(json.dumps(decision(enabled=value)), 'text')


@pytest.mark.parametrize('combine',['concat','difference'])
def test_joint_append_once_and_reload(tmp_path, combine):
    frame=pd.DataFrame({'a':['WOW 12?!','quiet park'],'b':['quiet park','New park']})
    train=DataSplit('train',frame,np.array([0,1]),np.array(['a','b']))
    base=AdvancedPreprocessor('text',{'combine':combine},'word_char').fit(train)
    enhanced=AdvancedPreprocessor('text',{'combine':combine,'style_features':True},'word_char').fit(train)
    x,y=base.transform(frame),enhanced.transform(frame)
    assert y.shape[1]-x.shape[1]==(16 if combine=='concat' else 8)
    assert (x!=y[:,:x.shape[1]]).nnz==0
    assert all(not p.style_enabled for p in enhanced.parts)
    before=enhanced.style_scale.copy()
    enhanced.transform(frame.iloc[::-1]);np.testing.assert_equal(before,enhanced.style_scale)
    path=tmp_path/'p.joblib';enhanced.save(path)
    assert (y!=Preprocessor.load(path).transform(frame)).nnz==0


@pytest.mark.parametrize('analyzer',['word','char','word_char'])
def test_real_a_c_d_style_run(tmp_path, analyzer):
    cfg=load_task(make_fixture(tmp_path/'data','text'))
    class Planner:
        count=0
        def summary(self): return {}
        def propose(self,context):
            self.count+=1
            value=decision(analyzer) if self.count==1 else {'action':'stop','reason':'done'}
            return {'request_status':'success','output_text':json.dumps(value)}
    result=run(cfg,planner=Planner(),offline=True)
    assert result['status']=='success',result
    assert result['selected']['decision']['preprocess_options']['style_features'] is True
    assert result['prediction']['n_predictions']==12
