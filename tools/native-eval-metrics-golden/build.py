#!/usr/bin/env python3
"""Observe unmodified pinned EvalMetrics::image_psnr + TrainerCore float avg seam."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'native-optim-golden'))
from build import PIN, archive_source, run


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument(
        '--repo',
        type=Path,
        default=os.environ.get('SPIRULA_REFERENCE_REPO'),
    )
    parser.add_argument('--replace-output', action='store_true',
                        help='explicitly replace an existing JSON output atomically')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('this capture profile requires macOS')
    if args.repo is None:
        parser.error('provide --repo or SPIRULA_REFERENCE_REPO')
    try:
        args.repo = Path(args.repo).resolve(strict=True)
    except OSError as error:
        parser.error(str(error))
    args.root = args.root.resolve()
    output = args.out
    if output.is_symlink():
        parser.error('output must not be a symlink')
    args.out = output.resolve()
    if args.root.is_relative_to(args.repo) or args.root.is_relative_to(HERE.parents[1]):
        parser.error('root must be outside reference and Rust repositories')
    if args.out.is_relative_to(args.repo) or args.out.is_relative_to(args.root / 'source'):
        parser.error('output must be outside reference and archived source trees')
    if args.out.suffix != '.json' or not args.out.parent.is_dir():
        parser.error('output requires an existing parent directory and .json suffix')
    if args.out.exists() and not args.replace_output:
        parser.error('output exists; use --replace-output for intentional replacement')
    owner = args.root / 'eval-oracle-owner.json'
    owner_value = {'schema': 'spirula-native-eval-oracle-root-v1', 'reference_commit': PIN}
    if args.reuse:
        try:
            owned = owner.is_file() and not owner.is_symlink() and json.loads(owner.read_text()) == owner_value
        except (OSError, ValueError):
            owned = False
        if not owned:
            parser.error("reuse requires this tool's owned capture root")
        if any(p.is_symlink() for p in args.root.rglob('*')):
            parser.error('capture root must not contain symlinks')
    elif args.root.exists():
        parser.error('root exists; choose a new root or explicitly reuse an owned capture')
    else:
        args.root.mkdir(parents=True, exist_ok=False)
        owner.write_text(json.dumps(owner_value, indent=2) + '\n')
    source, archive_sha, n_files = archive_source(args.repo, args.root, args.reuse)
    eval_cpp = source / 'src/app/EvalMetrics.cpp'
    eval_h = source / 'src/app/EvalMetrics.h'
    if not eval_cpp.is_file() or not eval_h.is_file():
        raise SystemExit('pinned archive missing EvalMetrics sources')

    gen = args.root / 'eval-metrics-observer.cpp'
    text = (HERE / 'main.cpp').read_text().replace(
        '#include "EVAL_METRICS_CPP_INCLUDE"',
        '#include "' + str(eval_cpp) + '"',
    )
    gen.write_text(text)
    obj = args.root / 'eval-metrics-observer.o'
    binary = args.root / 'eval-metrics-oracle'
    compile_log = args.root / 'eval-metrics-compile.log'
    link_log = args.root / 'eval-metrics-link.log'
    # Exact unmodified translation unit + observer; dead-strip unused SSIM/cc paths.
    run(
        [
            'c++',
            '-std=gnu++17',
            '-O3',
            '-DNDEBUG',
            '-ffunction-sections',
            '-fdata-sections',
            '-I' + str(source / 'src'),
            '-c',
            str(gen),
            '-o',
            str(obj),
        ],
        compile_log,
    )
    run(
        [
            'c++',
            '-O3',
            '-Wl,-dead_strip',
            str(obj),
            '-o',
            str(binary),
        ],
        link_log,
    )
    raw = subprocess.check_output([str(binary)], stderr=subprocess.STDOUT)
    payload = json.loads(raw)
    payload['provenance'] = {
        'reference_commit': PIN,
        'archive_sha256': archive_sha,
        'archived_source_files': n_files,
        'eval_metrics_cpp_sha256': sha_file(eval_cpp),
        'eval_metrics_h_sha256': sha_file(eval_h),
        'trainer_core_cpp_sha256': sha_file(source / 'src/app/TrainerCore.cpp'),
        'build_helper_sha256': sha_file(HERE / 'build.py'),
        'observer_cpp_sha256': sha_file(HERE / 'main.cpp'),
        'observer_gen_sha256': sha_file(gen),
        'observer_obj_sha256': sha_file(obj),
        'observer_bin_sha256': sha_file(binary),
        'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
        'sdk_version': subprocess.check_output(['xcrun', '--show-sdk-version'], text=True).strip(),
        'openmp': False,
    }
    # Re-verify archive bytes after capture.
    archive_source(args.repo, args.root, reuse=True)
    # Publish only a complete capture; an error preserves an existing output.
    descriptor, temporary = tempfile.mkstemp(prefix='.eval-oracle-', dir=args.out.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(json.dumps(payload, indent=2) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        if args.replace_output:
            os.replace(temporary, args.out)
        else:
            # Exclusive publish: do not replace a file created during capture.
            os.link(temporary, args.out)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(json.dumps({'out': str(args.out), 'cases': len(payload['cases']),
                      'archive_sha256': archive_sha}, indent=2))


if __name__ == '__main__':
    main()
