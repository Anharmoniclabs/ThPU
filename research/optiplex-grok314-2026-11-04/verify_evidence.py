"""Check this recorded inference without downloading weights or running a model."""
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent

def main():
    manifest = json.loads((ROOT / 'SHA256SUMS.json').read_text())
    for row in manifest['files']:
        path = (ROOT / row['path']).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError('Manifest path outside evidence directory')
        data = path.read_bytes()
        assert len(data) == row['bytes'], row['path']
        assert hashlib.sha256(data).hexdigest() == row['sha256'], row['path']
    status = json.loads((ROOT / 'status.json').read_text())
    assert status['state'] == 'completed' and set(status['runs']) == {'thpu'}
    run = status['runs']['thpu']
    assert run['exit_code'] == 0 and run['summary']['mode'] == 'L'
    assert run['summary']['parameters'] == 315684820992
    assert (ROOT / 'thpu/generation.txt').read_text() == run['text'] == ' World!'
    with (ROOT / 'thpu/steps.tsv').open() as stream:
        steps = list(csv.DictReader(stream, delimiter='\t'))
    with (ROOT / 'thpu/coverage.tsv').open() as stream:
        coverage = list(csv.DictReader(stream, delimiter='\t'))
    assert len(steps) == 2 and len(coverage) == 256
    raw = (ROOT / 'thpu/scores.f32').read_bytes()
    assert len(raw) == 2 * 131072 * 4
    logits = struct.unpack('<' + 'f' * (len(raw) // 4), raw)
    assert all(math.isfinite(value) for value in logits)
    for index, step in enumerate(steps):
        rows = [row for row in coverage if int(row['step']) == index]
        assert len(rows) == 128
        assert {(int(r['layer']), r['kind']) for r in rows} == {
            (layer, kind) for layer in range(64) for kind in ('Q', 'K')}
        for row in rows:
            assert int(row['calls']) > 0
            assert int(row['pairs']) == int(step['input_tokens']) * (512 if row['kind'] == 'K' else 3072)
        assert sum(int(r['pairs']) for r in rows) == int(step['rotated_pairs'])
        tiles = [int(step['tile' + str(tile)]) for tile in range(4)]
        assert all(value > 0 for value in tiles)
        assert sum(tiles) == int(step['tile_instructions'])
        vector = logits[index * 131072:(index + 1) * 131072]
        assert max(range(len(vector)), key=vector.__getitem__) == int(step['next_token'])
    print('PASS: hashes, two decoded tokens, all-layer Q/K coverage, four tiles and 262144 finite logits')

if __name__ == '__main__':
    main()
