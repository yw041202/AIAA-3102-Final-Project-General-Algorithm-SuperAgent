"""Offline evidence and budget verification; no model calls or training."""
import hashlib
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))


def main():
    manifest=read('manifest.json')
    for name, expected in manifest.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected, name
    before, after = read('ledger-before.json'), read('ledger-after.json')
    assert before['tasks'].keys()==after['tasks'].keys()
    calls=[]
    for task, old in before['tasks'].items():
        new=after['tasks'][task]
        assert new['entries'][:len(old['entries'])]==old['entries']
        assert old['budget_rmb']==new['budget_rmb']
        ids=[e['call_id'] for e in new['entries']]
        assert len(ids)==len(set(ids))
        delta=new['entries'][len(old['entries']):]
        if task!='headlines': assert not delta
        calls.extend(delta)
    assert len(calls)==10
    for e in calls:
        assert e['status']=='settled' and Decimal(e['reserved_rmb'])==0
        assert e['model']=='DeepSeek-V4.1-Flash'
        assert Decimal(e['cost_rmb'])==(Decimal(e['input_tokens'])+4*e['output_tokens'])/1_000_000
    assert sum(Decimal(e['cost_rmb']) for e in calls)==Decimal('0.069088')
    proof=read('headlines-full-proof.json')
    assert hashlib.sha256((ROOT/'headlines/predictions.csv').read_bytes()).hexdigest()==proof['predictions_sha256']
    assert proof['independent_predictions_identical']
    assert proof['final_evaluation']['value']==read('headlines/final_evaluation.json')['value']
    assert read('coupon-reference/verification.json')['validation_accuracy']==1567/2030
    assert read('deberta-base-proof.json')['validation_correct']==735
    print(f'Verified {len(manifest)} files and ten appended calls / RMB 0.069088.')


if __name__=='__main__':
    main()
