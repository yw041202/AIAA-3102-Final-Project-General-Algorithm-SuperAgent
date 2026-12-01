import copy
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from partd import train, predict
from partd.text_pair.core import read_pairs, source_hash
from partd.text_pair_pipeline import deployment_options

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'partc/src'))


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    pytest.importorskip('transformers')
    spec = importlib.util.spec_from_file_location('pair_demo', ROOT / 'partd/examples/text_pair_demo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = module.create_fixture(tmp_path_factory.mktemp('dp') / 'demo')
    from partd.c_executor import execute_via_c
    result = execute_via_c(['train', '--request', str(path)], partc_root=ROOT / 'partc',
        workdir=path.parent / 'c-fit', task_id='pair_demo', run_id='acceptance', timeout_seconds=300)
    assert result['status'] == 'success', result
    return path, result['partd_result']


def test_preference_contract_and_deployment_checks(tmp_path):
    with pytest.raises(ValueError, match='ID must be separate'):
        read_pairs(tmp_path / 'absent.csv', ['a', 'b'], 'target', 'target')
    with pytest.raises(ValueError, match='pairwise_preference'):
        deployment_options({'weights_root': 'weights'}, tmp_path)
    with pytest.raises(ValueError, match='threads'):
        deployment_options(dict(weights_root='weights', pairwise_preference=True, threads=0), tmp_path)


def test_c_training_preserves_b_ids_and_independent_metrics(trained):
    path, result = trained
    import torch
    from transformers import DebertaV2ForSequenceClassification
    artifact = Path(result['artifact']['directory'])
    assert result['fixture_only'] and not result['official_autonomous_result']
    assert result['training']['optimizer_steps'] > 0
    assert result['training']['augmented_rows'] == 64
    manifest = json.loads((artifact / 'artifact.json').read_text(encoding='utf-8'))
    before = DebertaV2ForSequenceClassification.from_pretrained(path.parent / 'weights/deberta-v3-small', local_files_only=True)
    after = DebertaV2ForSequenceClassification.from_pretrained(artifact / manifest['best']['checkpoint'], local_files_only=True)
    assert not torch.equal(before.deberta.encoder.layer[0].attention.self.query_proj.weight,
                           after.deberta.encoder.layer[0].attention.self.query_proj.weight)
    with (artifact / 'validation-predictions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    with (path.parent / 'val.csv').open() as stream:
        labels = list(csv.DictReader(stream))
    assert [r['sample_id'] for r in rows] == [r['sample_id'] for r in labels]
    assert result['metrics']['accuracy'] == np.mean([p['prediction'] == y['label'] for p, y in zip(rows, labels)])
    assert manifest['source_sha256'] == source_hash()


def test_new_c_process_portable_prediction_and_corruption(trained, tmp_path):
    path, result = trained
    from partd.c_executor import execute_via_c
    source = Path(result['artifact']['directory'])
    artifact = tmp_path / 'portable'
    shutil.copytree(source, artifact)
    # CSV has text and stable IDs, with no label column.
    with (path.parent / 'val.csv').open() as stream:
        original = list(csv.DictReader(stream))
    input_path = tmp_path / 'unlabeled.csv'
    with input_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['sample_id', 'text_A', 'text_B'])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in original)
    output = tmp_path / 'predictions.csv'
    response = execute_via_c(['predict', '--artifact', str(artifact), '--input', str(input_path),
        '--output', str(output), '--include-probabilities'], partc_root=ROOT / 'partc',
        workdir=tmp_path / 'c-predict', task_id='pair_demo', run_id='acceptance', timeout_seconds=300)
    assert response['status'] == 'success', response
    with output.open() as stream:
        predicted = list(csv.DictReader(stream))
    with (source / 'validation-predictions.csv').open() as stream:
        validation = list(csv.DictReader(stream))
    np.testing.assert_allclose([float(r['probability_1']) for r in predicted],
                               [float(r['probability_1']) for r in validation], atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.array([float(r['probability_1']) for r in predicted]).reshape(-1, 2).sum(axis=1), 1, atol=1e-7)
    assert response['partd_result']['source_experiment_id'] == 'tiny'
    assert response['partd_result']['fit_calls'] == 0
    assert response['partd_result']['precision'] == result['training']['precision']
    with pytest.raises(FileExistsError):
        predict(artifact, input_path, output)
    manifest = json.loads((artifact / 'artifact.json').read_text(encoding='utf-8'))
    tokenizer = artifact / manifest['best']['checkpoint'] / 'tokenizer.json'
    tokenizer.write_bytes(tokenizer.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='checksum'):
        predict(artifact, input_path, tmp_path / 'bad.csv')
    assert not (tmp_path / 'bad.csv').exists()


def test_raw_csv_request_and_duplicate_run_protection(trained, tmp_path):
    path, _ = trained
    request = json.loads(path.read_text(encoding='utf-8'))
    request.update(output_dir=str(tmp_path / 'artifacts'), preprocessing='text_pair',
        data=dict(source='text_pair_csv', train_csv=str(path.parent / 'train.csv'),
            validation_csv=str(path.parent / 'val.csv'), text_columns=['text_A', 'text_B'],
            target_column='label', id_column='sample_id'))
    request['model']['params']['epochs'] = 1
    target = tmp_path / 'request.json'
    target.write_text(json.dumps(request), encoding='utf-8')
    result = train(target)
    assert result['status'] == 'success', result
    result_file = Path(result['result_path'])
    original = result_file.read_bytes()
    assert train(target)['status'] == 'error'
    assert result_file.read_bytes() == original


def test_optional_a_loop_trains_selects_exports_and_predicts(trained):
    path, _ = trained
    from parta.agent import load_task, run
    from parta.decisions import runtime_capabilities, parse_decision, DecisionValidationError
    assert 'deberta_pair' not in {m['name'] for m in runtime_capabilities('text')['models']}
    decision = dict(action='experiment', reason='Offline interface acceptance',
        model=dict(name='deberta_pair', params=dict(epochs=1, max_length=48, batch_size=8, precision='fp32')),
        preprocess_options={})
    with pytest.raises(DecisionValidationError, match='empty'):
        invalid = copy.deepcopy(decision)
        invalid['preprocess_options']['combine'] = 'concat'
        parse_decision(json.dumps(invalid), 'text')
    class Planner:
        def __init__(self): self.contexts = []
        def summary(self): return dict(offline=True, live_calls=0)
        def propose(self, context):
            self.contexts.append(copy.deepcopy(context))
            value = decision if len(self.contexts) == 1 else dict(action='stop', reason='Acceptance complete')
            return dict(request_status='success', output_text=json.dumps(value))
    planner = Planner()
    config = load_task(path.parent / 'agent.json')
    result = run(config, planner=planner, offline=True)
    assert result['status'] == 'success', result
    assert result['selected']['decision']['model']['name'] == 'deberta_pair'
    assert result['prediction']['n_predictions'] == 8
    assert result['prediction']['source_experiment_id'] == result['selected']['experiment_id']
    assert 'test' not in planner.contexts[0]['data']['splits']
    assert planner.summary()['live_calls'] == 0
