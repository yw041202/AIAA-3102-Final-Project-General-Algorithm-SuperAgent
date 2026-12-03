"""Synthetic B -> C -> D train/save/load/predict acceptance; no course data or LLM."""
from pathlib import Path
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'partd/src'),str(REPO/'partc/src'),str(REPO)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--algorithm',choices=['lightgbm','catboost','xgboost','extra_trees'],default='lightgbm')
    args=parser.parse_args()
    from partd.demo_data import create_partb_inputs
    from partd.tabular.artifacts import write_json
    from partc import PythonExecutor, StructuredLogger
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    fixture=output/'fixture'
    create_partb_inputs(fixture,REPO/'partb')
    params={'iterations':30,'depth':4} if args.algorithm=='catboost' else {'n_estimators':30}
    request=dict(schema_version=1,data=dict(source='partb',config_path='config.json',data_root='.',
                    partb_root=str(REPO/'partb'),preprocess_options={}),
                 candidate=dict(algorithm=args.algorithm,params=params,rules={'numeric_columns':['amount']}),
                 seeds=[42,17],output_dir='saved-model')
    path=fixture/'tabular-request.json';write_json(path,request)
    env={'PYTHONPATH':os.pathsep.join([str(REPO/'partd/src'),str(REPO/'partc/src'),str(REPO)]),
         'LOKY_MAX_CPU_COUNT':'4'}
    executor=PythonExecutor(python=sys.executable,cwd=str(output),output_dir=str(output/'captured-output'),
                            allowed_roots=[str(output)],timeout_seconds=120,env=env)
    logger=StructuredLogger(str(output/'logs'))
    worker=REPO/'partd/examples/tabular_worker.py'
    def execute(arguments):
        result=executor.execute_file(str(worker),args=arguments,task_id='synthetic_tabular',run_id='acceptance')
        logger.log_execution(result)
        if result.status!='success':
            raise RuntimeError(f'{result.status}; inspect {result.stderr_path}')
        payload=json.loads(result.stdout.strip().splitlines()[-1])
        assert payload['status']=='success'
        return payload,result.elapsed_seconds
    trained,train_seconds=execute(['train','--request',str(path)])
    artifact=Path(trained['artifact'])
    expected=pd.read_csv(artifact/'validation_predictions.csv')
    raw=pd.read_csv(fixture/'val.csv').drop(columns='label')
    input_path=output/'unlabeled.csv';raw.to_csv(input_path,index=False)
    # Loading must succeed without the original training or validation files.
    (fixture/'train.csv').rename(fixture/'train.unavailable')
    (fixture/'val.csv').rename(fixture/'val.unavailable')
    predicted,predict_seconds=execute(['predict','--artifact',str(artifact),'--input',str(input_path),
                                       '--output',str(output/'prediction.csv')])
    actual=pd.read_csv(output/'prediction.csv')
    assert actual.sample_id.tolist()==expected.sample_id.tolist()
    assert actual.prediction.tolist()==expected.prediction.tolist()
    delta=float(np.max(np.abs(actual.probability_1-expected.probability_1)))
    assert delta<=1e-12 and predicted['fit_calls']==0 and not predicted['labels_read']
    proof=dict(status='success',synthetic=True,algorithm=args.algorithm,n_predictions=len(actual),
               labels_identical=True,probabilities_max_abs_difference=delta,
               c_training_seconds=train_seconds,c_prediction_seconds=predict_seconds,
               prediction_without_training_files=True,course_data_used=False,paid_llm_calls=0)
    write_json(output/'verification.json',proof)
    print(json.dumps(proof))


if __name__=='__main__':main()
