#!/usr/bin/env python3
"""Observe original pinned raster bwd accum_weight → per-splat scores."""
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
                 '-DCMAKE_MAKE_PROGRAM=' + str(ninja),
                 '-DSS_MOLTENVK_DIR=' + str(mvk),
                 '-DSS_SLANGC=' + str(slang),
                 '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']
    run(configure + ['-D' + k + '=' + v for k, v in options.items()],
        root / 'raster-score-configure.log')
    run(['cmake', '--build', build, '--target', 'ss_backend_vulkan', 'ss_i18n',
         '-j', '6'], root / 'raster-score-build.log')
    obj = root / 'raster-score-observer.o'
    run(['c++', '-std=gnu++17', '-O3', '-DNDEBUG', '-DSS_BACKEND_VULKAN',
         '-DSS_DEFAULT_LANG=en', '-I' + str(source / 'src'), '-I' + str(build),
         '-c', str(HERE / 'main.cpp'), '-o', str(obj)],
        root / 'raster-score-compile.log')
    libraries = [build / 'libss_backend_vulkan.a', build / 'libss_i18n.a',
                 mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a']
    binary = root / 'raster-score-oracle'
    link = ['c++', '-O3', str(obj)] + [str(p) for p in libraries]
    for framework in ['Metal', 'Foundation', 'QuartzCore', 'IOSurface', 'IOKit',
                      'CoreGraphics', 'AppKit', 'CoreFoundation']:
        link += ['-framework', framework]
    run(link + ['-o', str(binary)], root / 'raster-score-link.log')
    dump = Path(tempfile.mkdtemp(prefix='raster-score-shaders-', dir=root))
    env = os.environ.copy()
    env['MVK_CONFIG_SHADER_DUMP_DIR'] = str(dump)
    env['SS_VK_VERBOSE'] = '1'
    with (root / 'raster-score-capture.log').open('w') as log:
        raw = subprocess.check_output([str(binary)], stderr=log, env=env)
    (root / 'raster-score-raw.json').write_bytes(raw)
    if archive_source(repo, root, True)[1:] != (archive_hash, count):
        raise RuntimeError('reference source archive changed during observation')
    payload = json.loads(raw)
    payload['provenance'] = {
        'reference_commit': PIN,
        'archive_sha256': archive_hash,
        'verified_archived_source_files': count,
        'observer_sha256': sha(HERE / 'main.cpp'),
    }
    args.out.write_text(json.dumps(payload, indent=2) + '\n')
    print('wrote', args.out, 'cases', len(payload['cases']))


if __name__ == '__main__':
    main()
