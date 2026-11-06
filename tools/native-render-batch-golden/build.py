#!/usr/bin/env python3
"""Fresh pinned private frustum estimator and exact batch-policy source observer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / 'native-step-schedule-golden/build.py'))
sha = BASE['sha']
PIN = BASE['PIN']


def source_identity(repo):
    # Shared source gate used by verify and the baseline shell entry. The
    # archive/build receipt below remains a separate identity layer.
    command = [os.environ.get('CARGO', 'cargo'), 'run', '--quiet', '--manifest-path',
               str(HERE.parents[1] / 'Cargo.toml'), '-p', 'spirula-xtask', '--',
               'baseline', '--repo', str(repo), '--json']
    identity = json.loads(subprocess.check_output(command, text=True))
    if identity.get('scope') != 'source_only' or identity.get('commit') != PIN:
        raise RuntimeError('shared source gate did not certify the pin')
    return identity


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    repo = Path(os.environ['SPIRULA_REFERENCE_REPO']).resolve(strict=True)
    root = args.root.resolve()
    if root.is_relative_to(repo) or root.is_relative_to(HERE.parents[1]):
        ap.error('fresh external root required')
    assert subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() == PIN
    assert not subprocess.check_output(['git', '-C', str(repo), 'diff', 'HEAD', '--'])
    identity = source_identity(repo)
    root.mkdir(parents=True, exist_ok=False)
    source, archive_hash, count = BASE['archive_source'](repo, root, False)
    text = (source / 'src/app/TrainerCore.cpp').read_text()
    begin = '    // ---- DataManager ---------------------------------------------------\n    const int64_t N = ds.num_cameras;\n'
    end = '    DataManagerConfig dm;\n    dm.cache_mode  = (cfg.cache_images == "disk") ? CacheMode::DISK : CacheMode::CPU;\n'
    assert text.count(begin) == 1
    at = text.index(begin)
    body = text[at:text.index(end, at)]
    assert 'Batch-size policy.' in body and 'int val_bs = 1;' in body
    (root / 'policy-body.h').write_text(body)
    observer = root / 'observe.cpp'
    observer.write_bytes((HERE / 'main.cpp').read_bytes())
    binary = root / 'observe'
    cmd = ['c++', '-std=gnu++17', '-O3', '-DNDEBUG', '-DSS_BACKEND_VULKAN', '-DSS_DEFAULT_LANG=en',
           '-ffunction-sections', '-fdata-sections', '-I'+str(source/'src'), '-I'+str(root),
           str(observer), '-Wl,-dead_strip', '-o', str(binary)]
    with (root / 'compile.log').open('w') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    raw = subprocess.check_output([str(binary)])
    (root / 'capture.json').write_bytes(raw)
    BASE['archive_source'](repo, root, True)
    if source_identity(repo) != identity:
        raise RuntimeError('reference source identity changed during capture')
    (root / 'source-identity.json').write_text(json.dumps(identity, indent=2) + '\n')
    prov = {'reference_commit': PIN, 'source_identity': {key: value for key, value in identity.items() if key not in ('root', 'git_dir')}, 'archive_sha256': archive_hash, 'verified_source_files': count,
            'trainer_source_sha256': sha(source/'src/app/TrainerCore.cpp'),
            'policy_body_sha256': sha(root/'policy-body.h'), 'observer_sha256': sha(observer),
            'build_script_sha256': sha(Path(__file__)), 'binary_sha256': sha(binary),
            'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
            'command': [a.replace(str(root), '<root>') for a in cmd],
            'profile': 'exact production TU; actual private estimator; byte-exact setup batch-policy slice; only diagnostic log suppressed; no backend runtime'}
    result = {'schema': 'spirula.native_render_batch.v1', 'provenance': prov, 'capture': json.loads(raw)}
    args.out.write_text(json.dumps(result, separators=(',', ':'))+'\n')
    print(json.dumps({'sha256': sha(args.out), 'datasets': len(result['capture']['datasets'])}))


if __name__ == '__main__':
    main()
