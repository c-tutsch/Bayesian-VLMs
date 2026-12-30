#!/usr/bin/env python3
"""Export paired gold labels from the original heldout flight.json.

The repository's summarize_flight_ada.py uses user_idxs[user]['idxs'][set]
as the zero-based target flight. `n_obs` does not affect the gold label.
"""
import argparse
import json
from pathlib import Path
from compare_sft import load_jsonl, KEYS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flight-json', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True, help='One model predictions JSONL with user,n_obs,set,rec')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    payload = json.loads(a.flight_json.read_text(encoding='utf-8'))
    labels = [r['idxs'] for r in payload['user_idxs']]
    cases = load_jsonl(a.cases, 'rec', allow_null=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('w', encoding='utf-8') as f:
        for (user, n_obs, idx) in sorted(cases):
            if any(type(x) is not int or x < 0 for x in (user, n_obs, idx)):
                raise ValueError(f'Invalid case ID {(user,n_obs,idx)}')
            try:
                label = labels[user][idx]
            except IndexError as e:
                raise ValueError(f'Out-of-range case ID {(user,n_obs,idx)}') from e
            if type(label) is not int or label not in (0,1,2):
                raise ValueError(f'Invalid target for {(user,n_obs,idx)}: {label!r}')
            f.write(json.dumps(dict(zip(KEYS, (user,n_obs,idx)), label=label))+'\n')
    print(f'Wrote {len(cases)} labels to {a.out}')

if __name__ == '__main__':
    main()
