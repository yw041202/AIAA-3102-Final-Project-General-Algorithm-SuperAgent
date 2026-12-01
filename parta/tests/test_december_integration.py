import json
from pathlib import Path
import pytest
from parta.agent import load_task, run
from parta.demo import make_fixture
from parta.observations import build_observations, validate_options
from partb import DataModule


def test_enhanced_context_train_only(tmp_path):
    cfg = load_task(make_fixture(tmp_path/'data'))
    loader = DataModule(cfg['data_config'], cfg['data_root'])
    audit = loader.audit()
    assert build_observations(loader, audit, cfg) == audit
    cfg.update(summary_mode='enhanced', task_description='Predict color class', label_semantics={'0':'blue','1':'red'})
    result = build_observations(loader, audit, cfg)['enhanced_context']
    assert len(result['training_examples']) == 3
    assert result['training_examples'][0]['label'] == '0'
    assert 'DO_NOT_READ_TEST_LABEL' not in json.dumps(result)
    assert result['label_semantics']['1'] == 'red'
    cfg['label_semantics']['2'] = 'invalid'
    with pytest.raises(ValueError):
        build_observations(loader, audit, cfg)


@pytest.mark.parametrize('values', [{'summary_mode':'wrong'}, {'additional_metrics':['unknown']}, {'additional_metrics':['accuracy','accuracy']}])
def test_invalid_options(values):
    with pytest.raises(ValueError): validate_options(values)


def test_tabular_unified_loop_and_additional_feedback(tmp_path):
    cfg = load_task(make_fixture(tmp_path/'data'))
    class Planner:
        contexts = []
        def summary(self): return {}
        def propose(self, context):
            self.contexts.append(json.loads(json.dumps(context)))
            value = {'action':'stop','reason':'done'} if context['history'] else {
                'action':'experiment', 'reason':'test new raw adapter', 'preprocess_options':{},
                'model':{'name':'tabular_ensemble','params':{'members':[{
                    'candidate':{'algorithm':'extra_trees','encoding':'onehot',
                        'params':{'n_estimators':10,'n_jobs':1}, 'rules':{'numeric_columns':['size']}},
                    'seed':42,'weight':1}]}}}
            return {'request_status':'success','output_text':json.dumps(value)}
    planner=Planner()
    result=run(cfg,planner=planner,offline=True)
    assert result['status']=='success', result
    assert result['prediction']['n_predictions']==12
    assert 'f1_macro' in planner.contexts[1]['history'][0]['training_feedback']['metrics']
    assert Path(result['final_model'], 'tabular_adapter.json').is_file()
    assert 'DO_NOT_READ_TEST_LABEL' not in json.dumps(planner.contexts)
