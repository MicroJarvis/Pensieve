#!/usr/bin/env python3
"""Observe original pinned plain one-scale SSIM (isolated + composition)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'native-optim-golden'))
from build import PIN, archive_source, run


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frameworks():
    out = []
    for name in ['Metal', 'Foundation', 'QuartzCore', 'IOSurface', 'IOKit',
                 'CoreGraphics', 'AppKit', 'CoreFoundation']:
        out += ['-framework', name]
    return out


def link_oracle(obj, binary, libraries, log):
    cmd = ['c++', '-O3', str(obj)] + [str(p) for p in libraries] + frameworks()
    run(cmd + ['-o', str(binary)], log)


def compile_isolated(source, build, root, mvk):
    """Include archived PerPixelLoss.cpp so anonymous-namespace fused_ssim_inplace_vk is callable."""
    cc = json.loads((build / 'compile_commands.json').read_text())
    entry = next(c for c in cc if c['file'].endswith('/PerPixelLoss.cpp'))
    inc = source / 'src/backend/vulkan/kernels/PerPixelLoss.cpp'
    gen = root / 'ssim-observer-isolated.cpp'
    text = (HERE / 'main.cpp').read_text().replace(
        '#include "PERPIXEL_LOSS_CPP_INCLUDE"',
        '#include "' + str(inc) + '"',
    )
    gen.write_text(text)
    obj = root / 'ssim-observer-isolated.o'
    cmd = shlex.split(entry['command'])
    cmd[cmd.index('-c') + 1] = str(gen)
    cmd[cmd.index('-o') + 1] = str(obj)
    subprocess.run(cmd, cwd=entry['directory'], check=True)
    libraries = [
        build / 'libss_backend_vulkan.a',
        build / 'libss_i18n.a',
        mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a',
    ]
    binary = root / 'ssim-oracle-isolated'
    link_oracle(obj, binary, libraries, root / 'ssim-isolated-link.log')
    return binary, obj, libraries


def compile_composition(source, build, root, mvk):
    gen = root / 'ssim-observer-composition.cpp'
    text = (HERE / 'main.cpp').read_text().replace(
        '#include "PERPIXEL_LOSS_CPP_INCLUDE"',
        '// composition uses archive compute_multi_scale_per_pixel_losses',
    )
    gen.write_text(text)
    obj = root / 'ssim-observer-composition.o'
    run(['c++', '-std=gnu++17', '-O3', '-DNDEBUG', '-DSS_BACKEND_VULKAN',
         '-DSS_DEFAULT_LANG=en', '-DSPIRULA_SSIM_COMPOSITION',
         '-I' + str(source / 'src'), '-I' + str(build),
         '-c', str(gen), '-o', str(obj)], root / 'ssim-composition-compile.log')
    libraries = [
        build / 'libss_backend_vulkan.a',
        build / 'libss_i18n.a',
        mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a',
    ]
    binary = root / 'ssim-oracle-composition'
    link_oracle(obj, binary, libraries, root / 'ssim-composition-link.log')
    return binary, obj


def capture(binary, root, prefix, extra=None):
    dump = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    env = os.environ.copy()
    env['MVK_CONFIG_SHADER_DUMP_DIR'] = str(dump)
    env['SS_VK_VERBOSE'] = '1'
    log = root / (prefix.rstrip('-') + '-capture.log')
    with log.open('w') as err:
        raw = subprocess.check_output([str(binary)] + (extra or []), stderr=err, env=env)
    return json.loads(raw), dump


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
                 '-DCMAKE_MAKE_PROGRAM=' + str(ninja), '-DSS_MOLTENVK_DIR=' + str(mvk),
                 '-DSS_SLANGC=' + str(slang), '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']
    run(configure + ['-D' + k + '=' + v for k, v in options.items()],
        root / 'ssim-configure.log')
    run(['cmake', '--build', build, '--target', 'ss_backend_vulkan', 'ss_i18n', '-j', '6'],
        root / 'ssim-build.log')

    iso_bin, iso_obj, libraries = compile_isolated(source, build, root, mvk)
    comp_bin, comp_obj = compile_composition(source, build, root, mvk)
    isolated, iso_dump = capture(iso_bin, root, 'ssim-iso-')
    composition, comp_dump = capture(comp_bin, root, 'ssim-comp-', ['--composition'])
    if archive_source(repo, root, True)[1:] != (archive_hash, count):
        raise RuntimeError('reference source archive changed during observation')

    modules = {p.name: sha(p) for p in sorted((build / 'spirv').glob('*.spv'))}
    dumps = {}
    for dump in (iso_dump, comp_dump):
        for p in sorted(dump.iterdir()):
            if p.is_file():
                dumps[dump.name + '/' + p.name] = sha(p)
    if not any(n.endswith('.metal') for n in dumps):
        raise RuntimeError('missing actual Metal shader output')
    for name, digest in dumps.items():
        if name.endswith('.spv') and digest not in modules.values():
            raise RuntimeError('runtime module differs from archived source build')

    paths = ['src/kernels/loss/FusedSSIM.cuh', 'src/kernels/loss/FusedSSIM.cu',
             'src/backend/vulkan/shaders/fused_ssim.slang',
             'src/backend/vulkan/kernels/PerPixelLoss.cpp',
             'src/kernels/loss/PerPixelLoss.cuh']
    provenance = {
        'reference_commit': PIN,
        'archive_sha256': archive_hash,
        'verified_archived_source_files': count,
        'source_sha256': {n: sha(source / n) for n in paths},
        'observer_sha256': sha(HERE / 'main.cpp'),
        'build_script_sha256': sha(Path(__file__)),
        'shared_build_helper_sha256': sha(HERE.parent / 'native-optim-golden' / 'build.py'),
        'isolated_binary_sha256': sha(iso_bin),
        'composition_binary_sha256': sha(comp_bin),
        'isolated_object_sha256': sha(iso_obj),
        'composition_object_sha256': sha(comp_obj),
        'library_sha256': {p.name: sha(p) for p in libraries},
        'shader_modules_sha256': modules,
        'runtime_shader_dumps_sha256': dumps,
        'slangc_sha256': sha(slang),
        'ninja_sha256': sha(ninja),
        'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
        'slang_version': subprocess.check_output(
            [str(slang), '-version'], stderr=subprocess.STDOUT, text=True).strip(),
        'normalized_compile_commands_sha256': hashlib.sha256(
            (build / 'compile_commands.json').read_text()
            .replace(str(source), '<source>').replace(str(build), '<build>')
            .encode()).hexdigest(),
        'cmake_options': options,
        'profile': (
            'isolated=fused_ssim_inplace_vk via archived PerPixelLoss.cpp include + '
            'exact compile_commands; composition=compute_multi_scale with RGB weights '
            'zero (NaNs on exact/black/all-mask are RGB zero-MSE evidence only)'
        ),
    }
    args.out.write_text(json.dumps({
        'schema': 'spirula.native_ssim.v1',
        'provenance': provenance,
        'capture': {
            'isolated': isolated,
            'full_composition': composition,
            'note': (
                'Primary contract is isolated fused SSIM. full_composition may show '
                'NaN adjoints on exact/black/all-mask from RGB zero-MSE reduction, '
                'not from the SSIM primitive.'
            ),
        },
    }, separators=(',', ':')) + '\n')
    print(json.dumps({'out': str(args.out), 'sha256': sha(args.out)}))


if __name__ == '__main__':
    main()
