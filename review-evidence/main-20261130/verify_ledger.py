"""Verify this integration's appended calls against immutable archived evidence."""
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify():
    before, after = [read(ROOT / name)['tasks'] for name in ('ledger-before.json', 'ledger-after.json')]
    assert set(before) == set(after)
    report = {}
    for task in before:
        old, current = before[task], after[task]
        for key in ('task_id', 'budget_rmb', 'created_at'):
            assert old[key] == current[key]
        assert current['entries'][:len(old['entries'])] == old['entries']
        added = current['entries'][len(old['entries']):]
        log = ROOT / task / 'llm_logs/llm.jsonl'
        rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
        assert len(rows) == len({r['call_id'] for r in rows})
        indexed = {r['call_id']: r for r in rows}
        assert set(indexed) == {e['call_id'] for e in added}
        spent, held = Decimal(0), Decimal(0)
        for entry in added:
            assert entry['status'] == 'settled', 'No uncertain calls expected in main30'
            row = indexed[entry['call_id']]
            assert row['task_id'] == task and row['run_id'] == 'main30'
            assert row['pricing_version'] == entry['pricing_version'] == 'course_off_peak_20261021'
            assert row['requested_model_id'] == entry['model'] == 'DeepSeek-V4.1-Flash'
            if entry['status'] == 'settled':
                assert row['prompt_tokens'] == entry['input_tokens']
                assert row['completion_tokens'] == entry['output_tokens']
                cost = (Decimal(entry['input_tokens']) + 4 * Decimal(entry['output_tokens'])) / 1000000
                assert cost == Decimal(entry['cost_rmb']) == Decimal(row['calculated_cost'])
                spent += cost
            else:
                assert entry['status'] == 'uncertain' and entry['cost_rmb'] is None
                held += Decimal(entry['reserved_rmb'])
        report[task] = {'historical_entries_unchanged': True, 'new_calls': len(added),
                        'new_spent_rmb': str(spent), 'new_held_rmb': str(held),
                        'cumulative_spent_rmb': str(sum((Decimal(e['cost_rmb'] or 0) for e in current['entries']), Decimal(0))),
                        'cumulative_held_rmb': str(sum((Decimal(e['reserved_rmb']) for e in current['entries']), Decimal(0)))}
    return report


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
