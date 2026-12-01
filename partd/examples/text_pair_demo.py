"""Offline acceptance with a tiny random DeBERTa; no course data or downloads."""
from pathlib import Path
import argparse
import csv
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'partd/src'))


def create_fixture(out):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from tokenizers.trainers import WordLevelTrainer
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification, PreTrainedTokenizerFast
    from partd.common import write_json
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rows = {}
    for name, indices in [('train', range(16)), ('val', range(16, 22)), ('test', range(22, 26))]:
        rows[name] = []
        for i in indices:
            a, b = f'bright guide item {i}', f'plain report item {i}'
            rows[name].extend([(f'{name}:{i}:a', a, b, 1), (f'{name}:{i}:b', b, a, 0)])
        with (out / f'{name}.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            # Test fixture intentionally contains no labels.
            writer.writerow(['sample_id', 'text_A', 'text_B'] + (['label'] if name != 'test' else []))
            writer.writerows([row if name != 'test' else row[:3] for row in rows[name]])
    tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator([text for row in rows['train'] for text in row[1:3]],
        trainer=WordLevelTrainer(special_tokens=['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']))
    tokenizer.post_processor = TemplateProcessing(single='[CLS] $A [SEP]', pair='[CLS] $A [SEP] $B [SEP]',
        special_tokens=[('[CLS]', 2), ('[SEP]', 3)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]',
        cls_token='[CLS]', sep_token='[SEP]', mask_token='[MASK]', model_max_length=64)
    initial = out / 'weights/deberta-v3-small'
    fast.save_pretrained(initial)
    model = DebertaV2ForSequenceClassification(DebertaV2Config(vocab_size=len(fast), hidden_size=24,
        num_hidden_layers=1, num_attention_heads=4, intermediate_size=48, max_position_embeddings=64,
        relative_attention=True, position_buckets=16, max_relative_positions=32, pos_att_type=['p2c', 'c2p'],
        share_att_key=True, norm_rel_ebd='layer_norm', position_biased_input=False, layer_norm_eps=1e-7,
        type_vocab_size=0, num_labels=2))
    model.save_pretrained(initial, safe_serialization=True)
    write_json(initial / 'LOCAL_FIXTURE_ONLY.json', {'random_initialization': True, 'not_a_performance_benchmark': True})
    config = dict(modality='text', format='csv', feature_columns=['text_A', 'text_B'], label_column='label',
        id_column='sample_id', allowed_labels=[0, 1], metric='accuracy',
        splits={name: {'path': f'{name}.csv'} for name in rows})
    write_json(out / 'task.json', config)
    deployment = dict(weights_root=str(out / 'weights'), pairwise_preference=True,
        require_cuda=False, fixture_only=True, max_wall_minutes=2, threads=2)
    request = dict(schema_version=1, task_id='pair_demo', run_id='acceptance', experiment_id='tiny',
        data=dict(source='partb', config_path=str(out / 'task.json'), data_root=str(out),
            partb_root=str(ROOT / 'partb'), preprocess_options={}),
        model=dict(name='deberta_pair', params=dict(size='small', epochs=2, batch_size=5, eval_batch_size=4,
            gradient_accumulation=3, learning_rate=.005, max_length=48, precision='fp32')),
        seed=42, preprocessing='partb', metrics=dict(primary='accuracy', additional=['log_loss', 'f1_macro']),
        output_dir=str(out / 'artifacts'), deberta=deployment)
    write_json(out / 'request.json', request)
    write_json(out / 'agent.json', dict(task_id='pair_demo', run_id='agent_acceptance', data_config=str(out / 'task.json'),
        data_root=str(out), output_root=str(out / 'agent'), budget_rmb='1', max_steps=2, patience=2,
        execution_timeout=300, deberta=deployment))
    return out / 'request.json'


def main():
    from partd.c_executor import execute_via_c
    from partd.common import read_json, write_json
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = create_fixture(args.output)
    out = path.parent
    def execute(arguments, name):
        response = execute_via_c(arguments, partc_root=ROOT / 'partc', workdir=out / name,
            task_id='pair_demo', run_id='acceptance', timeout_seconds=300)
        if response['status'] != 'success':
            raise RuntimeError(response)
        return response['partd_result']
    result = execute(['train', '--request', str(path)], 'c-train')
    artifact = Path(result['artifact']['directory'])
    portable = out / 'portable'
    shutil.copytree(artifact, portable)
    # The exported prediction model no longer has its original source weights or train/val files.
    (out / 'weights').rename(out / 'initial-not-used')
    (out / 'train.csv').rename(out / 'train-not-used.csv')
    (out / 'val.csv').rename(out / 'val-not-used.csv')
    prediction = execute(['predict', '--artifact', str(portable), '--data-root', str(out),
        '--partb-root', str(ROOT / 'partb'), '--output', str(out / 'predictions.csv'), '--include-probabilities'], 'c-predict')
    proof = dict(status='success', fixture_only=True, teacher_task_accuracy_claimed=False,
        test_data_used=False, real_c_train_and_new_process_predict=True,
        training_result=result, prediction_result=prediction)
    write_json(out / 'verification.json', proof)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
