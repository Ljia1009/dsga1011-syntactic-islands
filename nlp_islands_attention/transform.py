"""Deterministically front the adjunct in BLiMP adjunct_island pairs."""
import argparse
import json
from pathlib import Path

ADJUNCTS = {'after', 'before', 'while', 'without'}


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def transform_pair(row):
    good, bad = row['sentence_good'], row['sentence_bad']
    if not (good.endswith('?') and bad.endswith('?')):
        raise ValueError('Expected two questions')
    g, b = good[:-1].split(), bad[:-1].split()
    if not g or g[0] not in {'Who', 'What'} or b[:1] != g[:1]:
        raise ValueError('Expected matching initial wh-words')
    # good = matrix + adjunct-head + object; bad = matrix + object + adjunct-head.
    # Recover the boundary of the object by exact equality with the bad sentence.
    matches = [(i, j) for i in range(2, len(g)) if g[i] in ADJUNCTS
               for j in range(i+1, len(g)) if g[:i] + g[j:] + g[i:j] == b]
    if len(matches) != 1:
        raise ValueError(f"pairID={row.get('pairID')}: {len(matches)} valid splits")
    i, j = matches[0]
    def front(clause, matrix):
        return f"{g[0]}, {' '.join(clause)}, {' '.join(matrix)}?"
    result = dict(row)
    result['sentence_good'] = front(g[i:], g[1:i])
    result['sentence_bad'] = front(g[i:j], g[1:i] + g[j:])
    return result


def transform_file(source, destination):
    rows = read_jsonl(source)
    if not rows:
        raise ValueError('Empty dataset')
    if len({r['pairID'] for r in rows}) != len(rows):
        raise ValueError('Duplicate pairID')
    transformed = [transform_pair(row) for row in rows]
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(transformed, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return transformed


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='data/adjunct_island.jsonl')
    p.add_argument('--output', default='data/adjunct_island_fronted.json')
    args = p.parse_args()
    rows = transform_file(args.input, args.output)
    print(f'Transformed {len(rows)} pairs into {args.output}')
