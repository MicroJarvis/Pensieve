#!/usr/bin/env python3
"""Observe original increment_int32_inplace + fused update APIs in engine order."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile

PIN = '9a24f09927944a795e7ba1bd8243a625bf419479'
HERE = Path(__file__).resolve().parent


def sha(data):
    if isinstance(data, (bytes, bytearray)):
        return hashlib.sha256(data).hexdigest()
    return hashlib.sha256(Path(data).read_bytes()).hexdigest()


def run(command, log, env=None):
    with log.open('w') as out:
        subprocess.run(list(map(str, command)), stdout=out, stderr=subprocess.STDOUT,
                       env=env, check=True)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--compile-build', type=Path, required=True,
                        help='read-only pinned CMake build providing backend libs/shaders')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('macOS required')
    build = args.compile_build.resolve(strict=True)
    root = args.root.resolve()
    repo = Path(os.environ['SPIRULA_REFERENCE_REPO']).resolve()
    if root.is_relative_to(repo) or root.is_relative_to(HERE.parents[1]):
        parser.error('--root must be outside both reference and Rust repositories')
    if build.is_relative_to(root):
        parser.error('--compile-build must be outside --root')
    root.mkdir(parents=True, exist_ok=args.reuse)
    source, archive_hash, file_count = archive_source(repo, root, args.reuse)
    lib_backend = build / 'libss_backend_vulkan.a'
    lib_i18n = build / 'libss_i18n.a'
    if not lib_backend.is_file() or not lib_i18n.is_file():
        raise RuntimeError('compile-build missing backend libraries')
    mvk = Path(os.environ['MOLTENVK_DIR']).resolve(strict=True)
    libmvk = mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a'
    obj = root / 'observer.o'
    compile_command = ['c++', '-std=gnu++17', '-O3', '-DNDEBUG',
                       '-DSS_BACKEND_VULKAN', '-DSS_DEFAULT_LANG=en',
                       '-I' + str(source / 'src'), '-I' + str(build),
                       '-c', str(HERE / 'main.cpp'), '-o', str(obj)]
    run(compile_command, root / 'observer-compile.log')
    libraries = [lib_backend, lib_i18n, libmvk]
    link = ['c++', '-O3', str(obj), *map(str, libraries)]
    for name in ['Metal', 'Foundation', 'QuartzCore', 'IOSurface', 'IOKit',
                 'CoreGraphics', 'AppKit', 'CoreFoundation']:
        link += ['-framework', name]
    binary = root / 'oracle'
    run(link + ['-o', str(binary)], root / 'observer-link.log')
    dump = Path(tempfile.mkdtemp(prefix='shader-observation-', dir=root))
    env = os.environ.copy()
    env['MVK_CONFIG_SHADER_DUMP_DIR'] = str(dump)
    env['SS_VK_VERBOSE'] = '1'
    with (root / 'capture.log').open('w') as log:
        raw = subprocess.check_output([str(binary)], stderr=log, env=env)
    if archive_source(repo, root, True)[1:] != (archive_hash, file_count):
        raise RuntimeError('reference archive identity changed during capture')
    (root / 'capture.json').write_bytes(raw)
    data = json.loads(raw)
    if data.get('schema') != 'spirula.native_step_counters.v1':
        raise RuntimeError('unexpected capture schema')
    if len(data.get('prefixes', [])) < 3:
        raise RuntimeError('need at least 3 prefixes')
    shaders = {p.name: sha(p) for p in sorted((build / 'spirv').glob('*.spv'))
               if p.name.startswith(('optim_geometry.', 'optim_color.', 'optimizer.'))}
    dumps = {p.name: sha(p) for p in sorted(dump.iterdir()) if p.is_file()}
    if not any(p.endswith('.metal') for p in dumps):
        raise RuntimeError('actual MoltenVK shader dump was not observed')
    for name, digest in dumps.items():
        if name.endswith('.spv') and digest not in shaders.values():
            raise RuntimeError('runtime shader does not match fresh build: ' + name)
    sources = [
        'src/engine/EngineOptim.cpp',
        'src/backend/vulkan/kernels/Optimizer.cpp',
        'src/backend/vulkan/shaders/optimizer.slang',
        'src/backend/vulkan/shaders/optim_geometry.slang',
        'src/backend/vulkan/shaders/optim_color.slang',
        'src/kernels/optim/Optimizer.cuh',
    ]
    compile_db = build / 'compile_commands.json'
    cache = build / 'CMakeCache.txt'
    provenance = {
        'reference_commit': PIN,
        'archive_sha256': archive_hash,
        'verified_archived_source_files': file_count,
        'source_sha256': {s: sha(source / s) for s in sources},
        'observer_sha256': sha(HERE / 'main.cpp'),
        'build_script_sha256': sha(Path(__file__)),
        'observer_object_sha256': sha(obj),
        'binary_sha256': sha(binary),
        'library_sha256': {p.name: sha(p) for p in libraries},
        'shared_compile_commands_sha256': sha(compile_db),
        'cmake_cache_sha256': sha(cache),
        'shader_modules_sha256': shaders,
        'runtime_shader_dumps_sha256': dumps,
        'runtime_log': (root / 'capture.log').read_text().splitlines(),
        'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
        'host': {'system': platform.system(), 'release': platform.release(),
                 'machine': platform.machine()},
        'profile': (
            'exact increment_int32_inplace then fused_optim_3dgs_geometry / '
            'fused_adam_step in EngineOptim order over full capacity ages; '
            'shared backend build used read-only'
        ),
    }
    # Counter decisions must be exact across the three prefixes.
    for prefix in data['prefixes']:
        if prefix['steps_after_increment'] != prefix['steps_after_update']:
            raise RuntimeError('kernel must not rewrite ages; post != after_increment')
        if prefix['steps_kernel_input'] != prefix['steps_after_increment'][:data['count']]:
            raise RuntimeError('kernel-input ages must match capacity prefix')
        expected = [v + 1 for v in prefix['steps_initial']]
        if prefix['steps_after_increment'] != expected:
            raise RuntimeError('increment_int32_inplace did not age full capacity by 1')
    result = {
        'schema': 'spirula.native_step_counters.v1',
        'provenance': provenance,
        'capture': data,
    }
    args.out.write_text(json.dumps(result, separators=(',', ':')) + '\n')
    print(json.dumps({
        'out': str(args.out),
        'sha256': sha(args.out),
        'prefixes': len(data['prefixes']),
        'bytes': args.out.stat().st_size,
    }, indent=2))


if __name__ == '__main__':
    main()
