#!/usr/bin/env python3
"""Build/observe the unmodified pinned Vulkan optimizer offline on macOS."""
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

from audit import audit

PIN = '9a24f09927944a795e7ba1bd8243a625bf419479'
HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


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
        # This pin contains only directories and regular files. Refuse an
        # unexpected archive shape before extraction or inspecting a reuse.
        for m in members:
            p = Path(m.name)
            if p.is_absolute() or '..' in p.parts or not (m.isfile() or m.isdir()):
                raise RuntimeError('unexpected pinned archive entry: ' + m.name)
        if not reuse:
            source.mkdir()
            # All entries above are verified regular files/directories, with
            # relative paths and no links. Write them explicitly rather than
            # depending on Python-version-specific tar extraction filters.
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
    return source, sha(archive), len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True,
                        help='external artifact directory; must be new unless --reuse is given')
    parser.add_argument('--reuse', action='store_true',
                        help='verify all archived source bytes, reconfigure and rebuild existing root')
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--out', type=Path, required=True)
    trajectory = parser.add_mutually_exclusive_group()
    trajectory.add_argument('--trajectory-100', action='store_true',
                            help='100 updates per case; controlled scale-LR diagnostic pair stays one step')
    trajectory.add_argument('--trajectory-steps', type=int,
                            help='1..1000 updates per case; controlled scale-LR pair stays one step')
    args = parser.parse_args()
    if sys.platform != 'darwin' or args.jobs < 1:
        parser.error('this capture profile requires macOS and positive build parallelism')
    if args.trajectory_steps is not None and not 1 <= args.trajectory_steps <= 1000:
        parser.error('--trajectory-steps must be 1..1000')
    root = args.root.resolve()
    repo = Path(os.environ['SPIRULA_REFERENCE_REPO']).resolve()
    if root.is_relative_to(repo) or root.is_relative_to(HERE.parents[1]):
        parser.error('--root must be outside both reference and Rust repositories')
    root.mkdir(parents=True, exist_ok=args.reuse)
    slang = Path(os.environ['SLANGC']).resolve(strict=True)
    mvk = Path(os.environ['MOLTENVK_DIR']).resolve(strict=True)
    ninja = Path(os.environ['NINJA']).resolve(strict=True)
    source, archive_hash, file_count = archive_source(repo, root, args.reuse)
    build = root / 'build'
    options = {'CMAKE_BUILD_TYPE': 'Release', 'SS_BACKEND': 'vulkan',
               'SS_BUILD_GUI': 'OFF', 'SS_BUILD_SAM': 'OFF', 'SS_BUILD_SFM': 'OFF',
               'SS_BUILD_BACKEND_TESTS': 'OFF', 'SS_FONT_CJK': 'none',
               'SS_MACOS_VULKAN': 'static'}
    configure = ['cmake', '-S', source, '-B', build, '-G', 'Ninja',
                 '-DCMAKE_MAKE_PROGRAM=' + str(ninja), '-DSS_MOLTENVK_DIR=' + str(mvk),
                 '-DSS_SLANGC=' + str(slang), '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']
    configure += ['-D' + k + '=' + v for k, v in options.items()]
    run(configure, root / 'configure.log')
    run(['cmake', '--build', build, '--target', 'ss_backend_vulkan', 'ss_i18n',
         '-j', args.jobs], root / 'build.log')
    obj = root / 'observer.o'
    compile_command = ['c++', '-std=gnu++17', '-O3', '-DNDEBUG',
                       '-DSS_BACKEND_VULKAN', '-DSS_DEFAULT_LANG=en',
                       '-I' + str(source / 'src'), '-I' + str(build),
                       '-c', HERE / 'main.cpp', '-o', obj]
    run(compile_command, root / 'observer-compile.log')
    libmvk = mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a'
    libraries = [build / 'libss_backend_vulkan.a', build / 'libss_i18n.a', libmvk]
    link = ['c++', '-O3', obj, *libraries]
    for name in ['Metal', 'Foundation', 'QuartzCore', 'IOSurface', 'IOKit',
                 'CoreGraphics', 'AppKit', 'CoreFoundation']:
        link += ['-framework', name]
    binary = root / 'oracle'
    run(link + ['-o', binary], root / 'observer-link.log')
    # A new dump directory prevents stale files from masquerading as this run.
    import tempfile
    dump = Path(tempfile.mkdtemp(prefix='shader-observation-', dir=root))
    env = os.environ.copy()
    # Process-local observation only; no system/driver settings are changed.
    env['MVK_CONFIG_SHADER_DUMP_DIR'] = str(dump)
    env['SS_VK_VERBOSE'] = '1'
    with (root / 'capture.log').open('w') as log:
        trajectory_args = (['--trajectory-100'] if args.trajectory_100 else
                           ['--trajectory-steps', str(args.trajectory_steps)] if args.trajectory_steps else [])
        raw = subprocess.check_output([str(binary)] + trajectory_args, stderr=log, env=env)
    # Recheck after CMake/build/execution as well: evidence must not conceal a
    # configure-time or observer-time mutation of the archived algorithm.
    if archive_source(repo, root, True)[1:] != (archive_hash, file_count):
        raise RuntimeError('reference archive identity changed during capture')
    (root / 'capture.json').write_bytes(raw)
    data = json.loads(raw)
    report = audit(data)
    shaders = {p.name: sha(p.read_bytes()) for p in sorted((build / 'spirv').glob('*.spv'))
               if p.name.startswith(('optim_geometry.', 'optim_color.', 'optimizer.'))}
    dumps = {p.name: sha(p.read_bytes()) for p in sorted(dump.iterdir()) if p.is_file()}
    if not any(p.endswith('.metal') for p in dumps):
        raise RuntimeError('actual MoltenVK shader dump was not observed')
    # Actual selected module bytes must match a freshly built embedded module.
    for name, digest in dumps.items():
        if name.endswith('.spv') and digest not in shaders.values():
            raise RuntimeError('runtime shader does not match fresh build: ' + name)
    sources = ['src/backend/vulkan/shaders/optim_geometry.slang',
               'src/backend/vulkan/shaders/optim_color.slang',
               'src/backend/vulkan/shaders/optimizer.slang',
               'src/backend/vulkan/shaders/optim_quant.slang',
               'src/backend/vulkan/kernels/Optimizer.cpp',
               'src/shaders/per_splat_losses.slang', 'src/shaders/projection_utils.slang']
    commands = (build / 'compile_commands.json').read_text()
    normalized_commands = commands.replace(str(source), '<source>').replace(str(build), '<build>')
    provenance = {
        'reference_commit': PIN, 'archive_sha256': archive_hash,
        'verified_archived_source_files': file_count,
        'source_sha256': {s: sha((source / s).read_bytes()) for s in sources},
        'observer_sha256': sha((HERE / 'main.cpp').read_bytes()),
        'build_script_sha256': sha((HERE / 'build.py').read_bytes()),
        'audit_script_sha256': sha((HERE / 'audit.py').read_bytes()),
        'slangc_sha256': sha(slang.read_bytes()),
        'slang_version': subprocess.check_output([str(slang), '-version'], stderr=subprocess.STDOUT, text=True).strip(),
        'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
        'cmake_version': subprocess.check_output(['cmake', '--version'], text=True).splitlines()[0],
        'ninja_sha256': sha(ninja.read_bytes()), 'cmake_options': options,
        'normalized_compile_commands_sha256': sha(normalized_commands.encode()),
        'backend_objects_sha256': {str(p.relative_to(build)): sha(p.read_bytes())
                                   for p in sorted(build.rglob('*.o'))},
        'library_sha256': {p.name: sha(p.read_bytes()) for p in libraries},
        'observer_object_sha256': sha(obj.read_bytes()), 'binary_sha256': sha(binary.read_bytes()),
        'shader_modules_sha256': shaders, 'runtime_shader_dumps_sha256': dumps,
        'runtime_log': (root / 'capture.log').read_text().splitlines(),
        'host': {'system': platform.system(), 'release': platform.release(), 'machine': platform.machine()},
        'profile': 'original native Vulkan fp32 geometry then separate DC then SH/SB; no quantization; actual MoltenVK runtime observations',
        'trajectory_100': args.trajectory_100,
        'trajectory_steps': 100 if args.trajectory_100 else args.trajectory_steps,
        'scope': 'controlled kernel inputs; not EngineOptim session, loss/backward, full training or timing acceptance',
    }
    result = {'schema': 'spirula.native_optimizer_fp32.v1', 'provenance': provenance,
              'observation_audit': report, 'cases': data['cases']}
    args.out.write_text(json.dumps(result, separators=(',', ':')) + '\n')
    (root / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'cases': len(data['cases']), 'out': str(args.out),
                      'bytes': args.out.stat().st_size, 'sha256': sha(args.out.read_bytes()),
                      'shader_dump_directory': str(dump)}, indent=2))


if __name__ == '__main__':
    main()
