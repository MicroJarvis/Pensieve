"""Replay controls against one real round without modifying the saved evidence."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile

from allocation import verify


def controls(path):
    verify(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp) / 'mutation.jsonl'

        def reject(name, changed, reason):
            copy.write_text(''.join(json.dumps(r) + '\n' for r in changed))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    verify(copy)
            except ValueError as error:
                if reason not in str(error):
                    raise
                print('rejected', name, reason)
            else:
                raise AssertionError(f'accepted {name}')

        for stage in ('warmup', 'hold'):
            first = next(i for i, r in enumerate(rows) if r['stage'] == stage)
            reject(stage + ' single sample', [r for i, r in enumerate(rows)
                   if i == first or r['stage'] != stage], 'sampling gap')
            reject(stage + ' missing sample', rows[:first + 2] + rows[first + 3:], 'sampling gap')
            for field in ('peak_active', 'peak_reserved', 'peak_total'):
                for value in (0, rows[first][field] + 1):
                    changed = rows.copy()
                    changed[first] = {**rows[first], field: value}
                    reject(f'{stage} {field}={value}', changed, 'high water marks differ')
            changed = rows.copy()
            changed[first + 1] = {**rows[first + 1], 'utc_ns': rows[first]['utc_ns']}
            reject(stage + ' repeated UTC', changed, 'non-monotone')
        reject('truncated', rows[:-1], 'invalid stages')


if __name__ == '__main__':
    controls(Path(sys.argv[1]))
