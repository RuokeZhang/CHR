"""Score complete, non-overlapping shards of one 250-episode replication."""
import json
from pathlib import Path
import sys

for directory in map(Path, sys.argv[1:]):
    rows = [json.loads(path.read_text()) for path in directory.glob('[0-9]*.json')]
    assert rows and len({(r['dataset'], r['step']) for r in rows}) == 1
    assert {r['rank'] for r in rows} == set(range(len(rows)))
    assert len({r['seed'] for r in rows}) == len(rows)
    scores = []
    for task in range(1, 6):
        group = [r for r in rows if r['task'] == task]
        assert sum(r['episodes'] for r in group) == 50
        scores.append(sum(r['successes'] for r in group) / 50)
    print(rows[0]['dataset'], rows[0]['step'], scores, f"mean={sum(scores)/5:.2%}",
          f"slowest_shard_s={max(r['seconds'] for r in rows):.1f}")
