#!/usr/bin/env python3
"""Run the release gate against independent temporary mutations of the real inventory."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from attribution import CANDIDATE, ROOT, digest, line, read_toml, require
from check_attribution import coverage, read_rows


def snapshot(folder):
    return {item.name: digest(item.read_bytes()) for item in folder.iterdir()}


def run(folder, reason=None):
    cmd = [sys.executable, '-B', 'tools/check_attribution.py', '--candidate', str(folder)]
    if reason:
        cmd.append('--release')
    before = snapshot(folder)
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    require(before == snapshot(folder), 'verification mutated the inventory')
    if reason:
        require(result.returncode == 1 and 'attribution denied: ' in result.stderr
                and reason in result.stderr, f'expected {reason!r}, got {result}')
        print(f'exit=1 unchanged | {result.stderr.strip()}', flush=True)
    else:
        require(result.returncode == 0 and '860 packages individually matched' in result.stdout,
                f'positive control failed: {result}')
        print('exit=0 unchanged', result.stdout, flush=True)


def reject(reason, filename, edit=None):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / 'candidate'
        shutil.copytree(CANDIDATE, folder)
        path = folder / filename
        if edit is None:
            path.unlink()
        elif filename.endswith('.jsonl'):
            key = 'sha256' if filename == 'texts.jsonl' else 'id'
            rows = read_rows(path, key)
            edit(rows)
            path.write_text(''.join(map(line, rows.values())), encoding='utf-8')
        else:
            path.write_bytes(edit(path.read_bytes()))
        print(f'{filename} expected {reason!r}', end=' | ', flush=True)
        run(folder, reason)


def main():
    run(CANDIDATE)
    run(CANDIDATE, 'S4 internal only')
    packages = read_rows(CANDIDATE / 'packages.jsonl', 'id')
    lock = {p['name'] + '@' + p['version']: p for p in read_toml(ROOT / 'Cargo.lock')['package']}
    require(packages.keys() == lock.keys(), 'positive identity mismatch')
    # Exercise every single external omission against the same coverage check as the CLI.
    count = 0
    for i, p in lock.items():
        if 'source' in p:
            copy = packages.copy()
            del copy[i]
            try:
                coverage('packages', copy, lock)
            except ValueError as error:
                require(f"missing ['{i}']" in str(error), str(error))
                count += 1
            else:
                raise ValueError(f'accepted missing {i}')
    require(count == 846, 'incomplete omission coverage')
    print(f'OK: {count} individual external package omissions rejected in memory')
    for name in ('Brush-LICENSE', 'Brush-ATTRIBUTION', 'Brush-CHANGES'):
        reject('missing or invalid ' + name, name)
        reject(name + ': incomplete or changed', name, lambda data: data[:80])
    file = 'packages.jsonl'
    reject("missing ['zip@6.0.0']", file, lambda rows: rows.pop('zip@6.0.0'))
    reject('zlib-rs@0.6.10: missing or changed checksum', file,
           lambda rows: rows['zlib-rs@0.6.10'].update(checksum='0'*64))
    sha = packages['zopfli@0.8.3']['materials']['CONTRIBUTORS']
    reject('license text changed', 'texts.jsonl', lambda rows: rows[sha].update(text='short'))
    reject('materials', file, lambda rows: rows['derive_arbitrary@1.4.2']['materials'].pop('LICENSE-MIT'))
    i = 'unicode-ident@1.0.24'
    reject(f"missing ['{i}']", file, lambda rows: rows.pop(i))
    reject('missing or changed source', file, lambda rows: rows[i].update(source='registry+other'))
    reject('missing or changed source', file,
           lambda rows: rows['burn@0.23.0-pre.2'].update(source='git+https://github.com/tracel-ai/burn'))
    for field, value in [('version', '1.0.23'), ('checksum', '0'*64), ('license', 'MIT'),
                         ('cargo_license', 'MIT'), ('features', ['fake']), ('obligations', []),
                         ('materials', {}), ('terms', [])]:
        reject(field, file, lambda rows: rows[i].update({field: value}))
    reject('targets', file, lambda rows: rows[i]['targets']['x86_64-pc-windows-msvc']
           .update({'normal,build': [['fake']]}))
    reject('dependencies', file, lambda rows: rows['brush-render@1.0.0'].update(dependencies=[]))
    reject('targets', file, lambda rows: rows['lpips@1.0.0'].update(targets={}))
    reject('materials', file, lambda rows: rows['ball-tree@0.5.2'].update(materials={}))
    reject('obligation', 'terms.jsonl', lambda rows: rows['Apache-2.0'].update(obligation=''))
    sha = packages['cfg_block@0.1.1']['materials']['LICENSE']
    reject('cfg_block@0.1.1: missing license text LICENSE', 'texts.jsonl', lambda rows: rows.pop(sha))
    reject('license text changed', 'texts.jsonl', lambda rows: rows[sha].update(text='short'))
    standard = read_rows(CANDIDATE / 'terms.jsonl', 'id')['MIT']['sha256']
    reject('MIT: missing standard license text', 'texts.jsonl', lambda rows: rows.pop(standard))
    print('OK: all independent negative controls failed closed without repair.')


if __name__ == '__main__':
    main()
