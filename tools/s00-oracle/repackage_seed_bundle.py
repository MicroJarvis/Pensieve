#!/usr/bin/env python3
"""Offline, deterministic repackaging. Never generates expected numerical values.

Input quality capture comes from strategy-golden/build.sh --qualities. All prior
seed/step observations retain their original provenance; this is not an Engine
or TrainerSession capture. Normal Rust verification never executes this script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

PIN = '9a24f09927944a795e7ba1bd8243a625bf419479'
ROOT = Path(__file__).resolve().parents[2]

def dump(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()

def normalize_config(text):
    # json's token callback only sees numeric constants, never strings.
    def constant(token):
        if token != 'Infinity':
            raise ValueError('unsupported nonfinite token: ' + token)
        return {'$float': 'positive-infinity'}
    value = json.loads(text, parse_constant=constant)
    for name, item in value.items():
        if isinstance(item, dict) and name not in ('outlier_threshold', 'max_world_size'):
            raise ValueError('nonfinite field: ' + name)
    return value

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qualities', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path,
                        help='new empty directory; existing files are never overwritten')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error('--out must be empty')
    files = []
    def add(ident, path, data, kind='json', tensor=None):
        target = args.out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as out:
            out.write(data)
        record = dict(id=ident, path=path, bytes=len(data),
                      sha256=hashlib.sha256(data).hexdigest(), kind=kind)
        if tensor is not None:
            record['tensor'] = tensor
        files.append(record)
        return ident
    seed_bytes = (ROOT / 'fixtures/train-init/seed-splats.json').read_bytes()
    step_bytes = (ROOT / 'fixtures/train-optim/native-step-schedule.json').read_bytes()
    quality_bytes = args.qualities.read_bytes()
    seed = json.loads(seed_bytes)
    step = json.loads(step_bytes)
    quality = json.loads(quality_bytes)
    assert seed['reference_commit'] == quality['reference_commit'] == PIN
    assert step['provenance']['reference_commit'] == PIN
    origins = dict(seed=add('seed-origin', 'raw/seed.json', seed_bytes),
                   step=add('step-origin', 'raw/step.json', step_bytes),
                   quality=add('quality-origin', 'raw/quality.json', quality_bytes))
    qualities = []
    for case in quality['cases']:
        name = case['quality']
        raw = case['effective_json'].encode()
        qualities.append(dict(id=name,
            raw=add('quality-' + name + '-raw', f'quality/{name}.reference-json', raw, 'reference-config'),
            normalized=add('quality-' + name, f'quality/{name}.json', dump(normalize_config(case['effective_json'])))))
    units = dict(means='scene', quats_wxyz='unit-quaternion', scales_log='log-scene',
                 opacities_logit='logit', features_dc='sh-dc', features_sh='sh-sb')
    seeds = []
    for case in seed['cases']:
        name = case['name']
        inputs = {k: v for k, v in case.items() if k != 'tensors_f32_bits'}
        record = dict(id=name, input=add(name + '-input', f'seed/{name}/input.json', dump(inputs)),
                      source_count=len(case['xyz']) // 3, outcome='rejected-empty' if 'error' in case else 'finite')
        if 'error' not in case:
            record.update(valid_count=case['num'], capacity=case['cap'],
                          distinct_count=min(case['num'], len(case['xyz']) // 3),
                          sh_degree=case['config']['sh_degree'], sb_lobes=case['config']['sb_lobes'],
                          quaternion_order='WXYZ', tensors={})
            for name_t, bits in case['tensors_f32_bits'].items():
                width = 4 if name_t == 'quats_wxyz' else 1 if name_t == 'opacities_logit' else 3
                shape = [case['cap'], case['K'], 3] if name_t == 'features_sh' else [case['cap'], width]
                stride, offset = [], 4
                for size in reversed(shape):
                    stride.insert(0, offset)
                    offset *= size
                data = b''.join(struct.pack('<I', b) for b in bits)
                tensor = dict(dtype='f32', endian='little', shape=shape, stride_bytes=stride,
                              order='C', units=units[name_t])
                record['tensors'][name_t] = add(name + '-' + name_t,
                    f'seed/{name}/{name_t}.bin', data, 'tensor', tensor)
        seeds.append(record)
    steps = []
    for i, case in enumerate(step['capture']['cases']):
        ident = f'step-{i:02}'
        steps.append(dict(id=ident, ordinal=i, label=case['name'],
                          record=add(ident, f'step/{ident}.json', dump(case))))
    manifest = dict(schema='spirula.oracle.seed-config-step', version=1,
        reference_commit=PIN, profile='repackaged-host-observations-v1',
        origins=origins, qualities=qualities, seeds=seeds, steps=steps,
        quaternion_sample=dict(wxyz=[1, 0, 0, 0], rotation_rows=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        files=files)
    with (args.out / 'manifest.json').open('xb') as out:
        out.write(dump(manifest))
    print(f'{len(files)} payload files, {sum(f["bytes"] for f in files)} bytes')

if __name__ == '__main__':
    main()
