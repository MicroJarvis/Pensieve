#!/usr/bin/env python3
"""Observe the original pinned Vulkan projection forward/backward offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'native-optim-golden'))
from build import PIN, archive_source, run


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--radius-cases', action='store_true')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('this profile requires macOS')
    root = args.root.resolve()
    repo = Path(os.environ['SPIRULA_REFERENCE_REPO']).resolve()
    if root.is_relative_to(repo) or root.is_relative_to(HERE.parents[1]):
        parser.error('root must be outside both repositories')
    root.mkdir(parents=True, exist_ok=args.reuse)
    slang = Path(os.environ['SLANGC']).resolve(strict=True)
    mvk = Path(os.environ['MOLTENVK_DIR']).resolve(strict=True)
    ninja = Path(os.environ['NINJA']).resolve(strict=True)
    source, archive_hash, count = archive_source(repo, root, args.reuse)
    build = root / 'build'
    options = {'CMAKE_BUILD_TYPE': 'Release', 'SS_BACKEND': 'vulkan',
               'SS_BUILD_GUI': 'OFF', 'SS_BUILD_SAM': 'OFF', 'SS_BUILD_SFM': 'OFF',
               'SS_BUILD_BACKEND_TESTS': 'OFF', 'SS_FONT_CJK': 'none',
               'SS_MACOS_VULKAN': 'static'}
    configure = ['cmake', '-S', source, '-B', build, '-G', 'Ninja',
                 '-DCMAKE_MAKE_PROGRAM=' + str(ninja), '-DSS_MOLTENVK_DIR=' + str(mvk),
                 '-DSS_SLANGC=' + str(slang), '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']
    run(configure + ['-D' + k + '=' + v for k, v in options.items()], root / 'projection-configure.log')
    run(['cmake', '--build', build, '--target', 'ss_backend_vulkan', 'ss_i18n', '-j', '6'], root / 'projection-build.log')
    obj = root / 'projection-observer.o'
    run(['c++', '-std=gnu++17', '-O3', '-DNDEBUG', '-DSS_BACKEND_VULKAN',
         '-DSS_DEFAULT_LANG=en', '-I' + str(source / 'src'), '-I' + str(build),
         '-c', HERE / 'main.cpp', '-o', obj], root / 'projection-compile.log')
    libraries = [build / 'libss_backend_vulkan.a', build / 'libss_i18n.a',
                 mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a']
    binary = root / 'projection-oracle'
    link = ['c++', '-O3', obj] + libraries
    for framework in ['Metal', 'Foundation', 'QuartzCore', 'IOSurface', 'IOKit', 'CoreGraphics', 'AppKit', 'CoreFoundation']:
        link += ['-framework', framework]
    run(link + ['-o', binary], root / 'projection-link.log')
    dump = Path(tempfile.mkdtemp(prefix='projection-shaders-', dir=root))
    env = os.environ.copy()
    env['MVK_CONFIG_SHADER_DUMP_DIR'] = str(dump)
    env['SS_VK_VERBOSE'] = '1'
    with (root / 'projection-capture.log').open('w') as log:
        raw = subprocess.check_output([str(binary)] + (['--radius-cases'] if args.radius_cases else []), stderr=log, env=env)
    (root / 'projection-raw.json').write_bytes(raw)
    if archive_source(repo, root, True)[1:] != (archive_hash, count):
        raise RuntimeError('reference source archive changed during observation')
    modules = {p.name: sha(p) for p in sorted((build / 'spirv').glob('projection*.spv'))}
    dumps = {p.name: sha(p) for p in sorted(dump.iterdir()) if p.is_file()}
    if not any(n.endswith('.metal') for n in dumps):
        raise RuntimeError('missing actual Metal shader output')
    for name, digest in dumps.items():
        if name.endswith('.spv') and digest not in modules.values():
            raise RuntimeError('runtime module differs from archived source build')
    paths = ['src/shaders/primitive_3dgs.slang', 'src/shaders/projection_utils.slang',
             'src/backend/vulkan/shaders/projection_fwd.slang',
             'src/backend/vulkan/shaders/projection_bwd.slang',
             'src/backend/vulkan/shaders/proj_bwd_common.slang',
             'src/backend/vulkan/kernels/ProjectionFwd.cpp',
             'src/backend/vulkan/kernels/ProjectionBwd.cpp']
    provenance = {'reference_commit': PIN, 'archive_sha256': archive_hash,
                  'verified_archived_source_files': count,
                  'source_sha256': {n: sha(source / n) for n in paths},
                  'observer_sha256': sha(HERE / 'main.cpp'), 'build_script_sha256': sha(Path(__file__)),
                  'shared_build_helper_sha256': sha(HERE.parent / 'native-optim-golden/build.py'),
                  'binary_sha256': sha(binary), 'observer_object_sha256': sha(obj),
                  'library_sha256': {p.name: sha(p) for p in libraries},
                  'shader_modules_sha256': modules, 'runtime_shader_dumps_sha256': dumps,
                  'slangc_sha256': sha(slang), 'ninja_sha256': sha(ninja),
                  'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
                  'slang_version': subprocess.check_output([str(slang), '-version'], stderr=subprocess.STDOUT, text=True).strip(),
                  'normalized_compile_commands_sha256': hashlib.sha256((build / 'compile_commands.json').read_text().replace(str(source), '<source>').replace(str(build), '<build>').encode()).hexdigest(),
                  'cmake_options': options, 'runtime_log': (root / 'projection-capture.log').read_text().splitlines(),
                  'profile': ('original Vulkan projection_3dgs_forward; multicamera and independent per-camera radii; backward not executed' if args.radius_cases else 'original Vulkan projection_3dgs_forward/backward; scaled stored WXYZ') + '; pinhole no distortion SH0 fp32; not full training',
                  'mode': 'radius-multicamera' if args.radius_cases else 'scaled-quaternion'}
    args.out.write_text(json.dumps({'schema': 'spirula.native_view_radius.v1' if args.radius_cases else 'spirula.native_projection_normalization.v1',
                                    'provenance': provenance, 'capture': json.loads(raw)}, separators=(',', ':')) + '\n')
    print(json.dumps({'out': str(args.out), 'sha256': sha(args.out), 'shader_dump': str(dump)}))


if __name__ == '__main__':
    main()
