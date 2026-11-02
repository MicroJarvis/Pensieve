#!/usr/bin/env python3
"""Observe pinned DataManager next_train_step issue order (CPU + DISK configs)."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

PIN = '9a24f09927944a795e7ba1bd8243a625bf419479'
HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def archive_source(repo, root, reuse):
    archive = subprocess.check_output(['git', '-C', str(repo), 'archive', PIN])
    (root / 'source.tar').write_bytes(archive)
    source = root / 'source'
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        members = tar.getmembers()
        for m in members:
            p = Path(m.name)
            if p.is_absolute() or '..' in p.parts or not (m.isfile() or m.isdir()):
                raise RuntimeError('unexpected pinned archive entry: ' + m.name)
        if not reuse:
            if source.exists():
                raise RuntimeError('source exists; pass --reuse')
            source.mkdir()
            for m in members:
                target = source / m.name
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(tar.extractfile(m).read())
                    target.chmod(m.mode & 0o777)
        expected = {m.name for m in members if m.isfile()}
        actual = {str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
        if expected != actual or any(p.is_symlink() for p in source.rglob('*')):
            raise RuntimeError('archived source tree contains missing/extra files or links')
        for m in members:
            if m.isfile() and (source / m.name).read_bytes() != tar.extractfile(m).read():
                raise RuntimeError('archived source differs from pin: ' + m.name)
    return source, hashlib.sha256(archive).hexdigest(), len(expected)


def prefixes_to_events(prefixes, policy):
    events = []
    cursor = 0
    epoch = 0
    for pref in prefixes:
        logical = pref['logical']
        issued = pref['issued']
        completed = pref['completed']
        consumed = pref['consumed']
        divisor = pref['divisor']
        events.append({
            'kind': 'issued',
            'logical_step': logical,
            'epoch': epoch,
            'cursor_before': cursor,
            'frame_ids': issued,
            'slot': 0,
            'divisor': divisor,
        })
        for seq, fid in enumerate(completed):
            events.append({
                'kind': 'completed',
                'logical_step': logical,
                'frame_id': fid,
                'completion_seq': seq,
            })
        for seq, fid in enumerate(consumed):
            events.append({
                'kind': 'consumed',
                'logical_step': logical,
                'frame_id': fid,
                'consume_seq': seq,
            })
        cursor += len(issued)
        events.append({
            'kind': 'committed_success',
            'logical_step': logical,
            'epoch': epoch,
            'cursor_after': cursor,
            'frame_ids': issued,
        })
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--compile-build', type=Path, required=True)
    parser.add_argument('--portable-archive', type=Path, required=True,
                        help='static archive of pinned csrc_portable objects')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('macOS required')
    build = args.compile_build.resolve(strict=True)
    lib = args.portable_archive.resolve(strict=True)
    root = args.root.resolve()
    repo = Path(os.environ['SPIRULA_REFERENCE_REPO']).resolve()
    if root.is_relative_to(repo) or root.is_relative_to(HERE.parents[1]):
        parser.error('--root must be outside both repositories')
    root.mkdir(parents=True, exist_ok=args.reuse)
    source, archive_hash, count = archive_source(repo, root, args.reuse)
    mvk = Path(os.environ['MOLTENVK_DIR']).resolve(strict=True)
    libmvk = mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a'
    obj = root / 'observer.o'
    compile_cmd = [
        'c++', '-std=gnu++17', '-O3', '-DNDEBUG', '-DSS_BACKEND_VULKAN',
        '-DSS_DEFAULT_LANG=en',
        '-I' + str(source / 'src'), '-I' + str(build),
        '-c', str(HERE / 'main.cpp'), '-o', str(obj),
    ]
    with (root / 'observer-compile.log').open('w') as log:
        subprocess.run(compile_cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    binary = root / 'sampler-oracle'
    link = ['c++', '-O3', str(obj), str(lib), str(build / 'libss_backend_vulkan.a'),
            str(build / 'libss_i18n.a'), str(libmvk)]
    for name in ['Metal', 'Foundation', 'QuartzCore', 'IOSurface', 'IOKit',
                 'CoreGraphics', 'AppKit', 'CoreFoundation']:
        link += ['-framework', name]
    link += ['-o', str(binary)]
    with (root / 'observer-link.log').open('w') as log:
        subprocess.run(link, stdout=log, stderr=subprocess.STDOUT, check=True)
    media = root / 'media'
    media.mkdir(exist_ok=True)
    with (root / 'capture.log').open('w') as log:
        raw = subprocess.check_output([str(binary), str(media)], stderr=log)
    if archive_source(repo, root, True)[1:] != (archive_hash, count):
        raise RuntimeError('archive changed during capture')
    (root / 'capture.json').write_bytes(raw)
    capture = json.loads(raw)
    cases = []
    for case in capture['cases']:
        policy = case['completion_policy']
        cases.append({
            'name': case['name'],
            'completion_policy': policy,
            'seed': case['seed'],
            'train_batch_size': case['train_batch_size'],
            'events': prefixes_to_events(case['prefixes'], policy),
            'prefixes': case['prefixes'],
        })
    sources = [
        'src/data/DataManager.cpp',
        'src/data/DataManager.h',
        'src/engine/EngineDataManager.cpp',
        'src/data/ResolutionSchedule.h',
    ]
    prov = {
        'reference_commit': PIN,
        'archive_sha256': archive_hash,
        'verified_archived_source_files': count,
        'source_sha256': {n: sha(source / n) for n in sources},
        'observer_sha256': sha(HERE / 'main.cpp'),
        'build_script_sha256': sha(Path(__file__)),
        'observer_object_sha256': sha(obj),
        'binary_sha256': sha(binary),
        'portable_archive_sha256': sha(lib),
        'shared_compile_commands_sha256': sha(build / 'compile_commands.json'),
        'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
        'profile': (
            'exact DataManager::next_train_step issue order for CPU and DISK configs; '
            'DISK case annotates controlled ready-queue OOO complete/consume on the '
            'same issued frames (publish_if_done semantics); not full session EngineDataManager'
        ),
    }
    args.out.write_text(json.dumps({
        'schema': 'spirula.native_sampler_trace.v1',
        'provenance': prov,
        'cases': cases,
    }, separators=(',', ':')) + '\n')
    print(json.dumps({
        'out': str(args.out),
        'sha256': sha(args.out),
        'cases': len(cases),
    }, indent=2))


if __name__ == '__main__':
    main()
