#!/usr/bin/env python3
"""Observe original pinned blur-tolerant SSIM (isolated multi-tol + default composition).

Uses only checked-in observers under this directory. Independent /private/tmp
probes are evidence only and are never runtime inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'native-optim-golden'))
from build import PIN, archive_source, run


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frameworks():
    out = []
    for name in ['Metal', 'Foundation', 'QuartzCore', 'IOSurface', 'IOKit',
                 'CoreGraphics', 'AppKit', 'CoreFoundation']:
        out += ['-framework', name]
    return out


def link_oracle(obj, binary, libraries, log):
    cmd = ['c++', '-O3', str(obj)] + [str(p) for p in libraries] + frameworks()
    run(cmd + ['-o', str(binary)], log)


AR_MAGIC = b'!<arch>\n'
SPIRV_MAGIC = 0x07230203


def validate_ar_archive(path, required_members):
    """Reject text forgeries: real ar magic + required object membership."""
    data = path.read_bytes()
    if len(data) < 8 or not data.startswith(AR_MAGIC):
        raise RuntimeError(f'{path} is not a real ar archive (forged/text rejected)')
    # Minimum plausible static lib size; text stubs are tiny.
    if len(data) < 1024:
        raise RuntimeError(f'{path} ar archive too small to be a linked backend ({len(data)} B)')
    listed = subprocess.check_output(['ar', 't', str(path)], text=True).splitlines()
    members = {m.strip() for m in listed if m.strip()}
    missing = [m for m in required_members if m not in members]
    if missing:
        raise RuntimeError(f'{path} missing required members {missing}; have {sorted(members)[:20]}')
    return sorted(members)


def validate_spirv_modules(spirv_dir):
    """Every .spv must carry the SPIR-V magic; reject empty/text stubs."""
    files = sorted(spirv_dir.glob('*.spv'))
    if len(files) < 8:
        raise RuntimeError(f'{spirv_dir} has too few SPIR-V modules ({len(files)})')
    digests = {}
    for path in files:
        raw = path.read_bytes()
        if len(raw) < 20:
            raise RuntimeError(f'{path.name} SPIR-V too small ({len(raw)} B)')
        magic = struct.unpack_from('<I', raw, 0)[0]
        if magic != SPIRV_MAGIC:
            raise RuntimeError(
                f'{path.name} missing SPIR-V magic (got 0x{magic:08x}; forged/text rejected)')
        digests[path.name] = hashlib.sha256(raw).hexdigest()
    return digests


def write_build_manifest(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')


def load_build_manifest(path):
    return json.loads(path.read_text())


def require_build_artifacts(source, build, root, ninja, slang, mvk, options, reuse):
    """Prove archived source ↔ CMake ↔ libraries ↔ SPIR-V linkage.

    Existence of lib*.a / *.spv is insufficient: forged text files with a
    fabricated compile_commands path must be rejected. Always (re)run the
    archived-source CMake build, then validate ar/SPIR-V structure and a
    recorded build manifest tied to source/config/toolchain hashes.
    """
    cache = build / 'CMakeCache.txt'
    if reuse and cache.is_file():
        home = next((line.split('=', 1)[1] for line in cache.read_text().splitlines()
                     if line.startswith('CMAKE_HOME_DIRECTORY:INTERNAL=')), None)
        if home is None or Path(home).resolve() != source.resolve():
            raise RuntimeError('reuse CMake source root differs from verified archive')
    configure = ['cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja',
                 '-DCMAKE_MAKE_PROGRAM=' + str(ninja),
                 '-DSS_MOLTENVK_DIR=' + str(mvk),
                 '-DSS_SLANGC=' + str(slang),
                 '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']
    run(configure + ['-D' + k + '=' + v for k, v in options.items()],
        root / 'ssim-bt-configure.log')
    backend = build / 'libss_backend_vulkan.a'
    i18n = build / 'libss_i18n.a'
    # Pre-build structural gate: forged text .a/.spv fail here without deleting
    # or relinking anything (dedicated BT root only; never mutate shared oracles).
    if reuse and backend.is_file():
        validate_ar_archive(backend, ['PerPixelLoss.cpp.o'])
        validate_ar_archive(i18n, ['Locale.cpp.o'])
        validate_spirv_modules(build / 'spirv')
    # Incremental refresh against the archived source tree inside this root.
    run(['cmake', '--build', str(build), '--target', 'ss_backend_vulkan', 'ss_i18n', '-j', '6'],
        root / 'ssim-bt-build.log')

    cc_path = build / 'compile_commands.json'
    for path in (backend, i18n, cc_path):
        if not path.is_file():
            raise RuntimeError(f'build missing required artifact after cmake --build: {path}')

    backend_members = validate_ar_archive(backend, ['PerPixelLoss.cpp.o'])
    i18n_members = validate_ar_archive(i18n, ['Locale.cpp.o'])
    spirv_digests = validate_spirv_modules(build / 'spirv')

    cc = json.loads(cc_path.read_text())
    entry = next((c for c in cc if c.get('file', '').endswith('/PerPixelLoss.cpp')), None)
    if entry is None:
        raise RuntimeError('compile_commands missing PerPixelLoss.cpp entry')
    cmd = entry.get('command', '')
    if str(source) not in cmd:
        raise RuntimeError('compile_commands PerPixelLoss entry does not reference archived source')
    # The compile unit path itself must resolve under the archived tree.
    src_file = Path(entry['file'])
    if not src_file.is_file() or not src_file.resolve().is_relative_to(source.resolve()):
        raise RuntimeError(f'PerPixelLoss compile unit escapes archived source: {src_file}')
    # Key headers/shaders consumed by the loss path must exist in the archive.
    for rel in [
        'src/kernels/loss/FusedSSIM.cuh',
        'src/kernels/loss/FusedSSIM.cu',
        'src/backend/vulkan/shaders/fused_ssim.slang',
        'src/backend/vulkan/kernels/PerPixelLoss.cpp',
        'src/kernels/loss/PerPixelLoss.cuh',
    ]:
        if not (source / rel).is_file():
            raise RuntimeError(f'archived source missing {rel}')

    manifest_path = root / 'ssim-bt-build-manifest.json'
    manifest = {
        'archive_source': str(source),
        'cmake_options': options,
        'slangc_sha256': sha(slang),
        'ninja_sha256': sha(ninja),
        'library_sha256': {
            'libss_backend_vulkan.a': sha(backend),
            'libss_i18n.a': sha(i18n),
        },
        'library_members': {
            'libss_backend_vulkan.a': backend_members,
            'libss_i18n.a': i18n_members,
        },
        'shader_modules_sha256': spirv_digests,
        'per_pixel_loss_source_sha256': sha(src_file),
        'normalized_compile_commands_sha256': hashlib.sha256(
            cc_path.read_text().replace(str(source), '<source>').replace(str(build), '<build>')
            .encode()).hexdigest(),
    }
    if reuse and manifest_path.is_file():
        prior = load_build_manifest(manifest_path)
        # Toolchain / options / source identity must match the trusted capture.
        for key in ('cmake_options', 'slangc_sha256', 'ninja_sha256',
                    'per_pixel_loss_source_sha256'):
            if prior.get(key) != manifest[key]:
                raise RuntimeError(
                    f'reuse build manifest drift on {key}: prior={prior.get(key)!r} now={manifest[key]!r}')
        # After cmake --build, library/SPIR-V digests must match the trusted
        # recorded set (or the rebuild must have restored them).
        if prior.get('library_sha256') != manifest['library_sha256']:
            raise RuntimeError(
                'reuse library digests differ from recorded build manifest after cmake --build')
        if prior.get('shader_modules_sha256') != manifest['shader_modules_sha256']:
            raise RuntimeError(
                'reuse SPIR-V digests differ from recorded build manifest after cmake --build')
        for lib, members in prior.get('library_members', {}).items():
            if set(members) != set(manifest['library_members'].get(lib, [])):
                raise RuntimeError(f'reuse ar membership drifted for {lib}')
    write_build_manifest(manifest_path, manifest)
    return entry


def compile_isolated(source, build, root, mvk, tol, entry):
    inc = source / 'src/backend/vulkan/kernels/PerPixelLoss.cpp'
    gen = root / f'ssim-bt-observer-isolated-{tol}.cpp'
    text = (HERE / 'main.cpp').read_text().replace(
        '#include "PERPIXEL_LOSS_CPP_INCLUDE"',
        '#include "' + str(inc) + '"',
    )
    gen.write_text(text)
    obj = root / f'ssim-bt-observer-isolated-{tol}.o'
    cmd = shlex.split(entry['command'])
    cmd[cmd.index('-c') + 1] = str(gen)
    cmd[cmd.index('-o') + 1] = str(obj)
    cmd.insert(cmd.index('-c'), f'-DBLUR_TOL={tol}')
    subprocess.run(cmd, cwd=entry['directory'], check=True)
    libraries = [
        build / 'libss_backend_vulkan.a',
        build / 'libss_i18n.a',
        mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a',
    ]
    binary = root / f'ssim-bt-oracle-isolated-{tol}'
    link_oracle(obj, binary, libraries, root / f'ssim-bt-isolated-{tol}-link.log')
    return binary, obj, libraries


def compile_composition(source, build, root, mvk):
    """Default L1+.2 blur-tolerant composition from checked-in composition.cpp."""
    gen = root / 'ssim-bt-observer-composition.cpp'
    text = (HERE / 'composition.cpp').read_text().replace(
        '#include "PERPIXEL_LOSS_CPP_INCLUDE"',
        '// composition uses archive compute_multi_scale_per_pixel_losses',
    )
    gen.write_text(text)
    obj = root / 'ssim-bt-observer-composition.o'
    run(['c++', '-std=gnu++17', '-O3', '-DNDEBUG', '-DSS_BACKEND_VULKAN',
         '-DSS_DEFAULT_LANG=en', '-DSPIRULA_SSIM_COMPOSITION',
         '-I' + str(source / 'src'), '-I' + str(build),
         '-c', str(gen), '-o', str(obj)], root / 'ssim-bt-composition-compile.log')
    libraries = [
        build / 'libss_backend_vulkan.a',
        build / 'libss_i18n.a',
        mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a',
    ]
    binary = root / 'ssim-bt-oracle-composition'
    link_oracle(obj, binary, libraries, root / 'ssim-bt-composition-link.log')
    return binary, obj, libraries


def capture(binary, root, prefix, extra=None):
    dump = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    env = os.environ.copy()
    env['MVK_CONFIG_SHADER_DUMP_DIR'] = str(dump)
    env['SS_VK_VERBOSE'] = '1'
    log = root / (prefix.rstrip('-') + '-capture.log')
    with log.open('w') as err:
        raw = subprocess.check_output([str(binary)] + (extra or []), stderr=err, env=env)
    return json.loads(raw), dump


def capture_scale_count(source, build, root):
    entry = next(c for c in json.loads((build / 'compile_commands.json').read_text())
                 if c['file'].endswith('/EngineLoss.cpp'))
    obj = root / 'scale-count-engine.o'
    cmd = shlex.split(entry['command'])
    cmd[cmd.index('-o') + 1] = str(obj)
    cmd += ['-ffunction-sections', '-fdata-sections']
    with (root / 'scale-count-compile.log').open('w') as log:
        subprocess.run(cmd, cwd=entry['directory'], stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    binary = root / 'scale-count-oracle'
    link = ['c++', '-O3', '-std=gnu++17', '-DSS_BACKEND_VULKAN',
            '-I' + str(source / 'src'), '-I' + str(build),
            str(HERE / 'scale-count.cpp'), str(obj), '-Wl,-dead_strip',
            '-o', str(binary)]
    run(link, root / 'scale-count-link.log')
    raw = subprocess.check_output([str(binary)])
    (root / 'scale-count-capture.json').write_bytes(raw)
    (root / 'scale-count-commands.json').write_text(json.dumps({
        'compile_command': cmd, 'compile_cwd': entry['directory'],
        'link_command': link,
    }, indent=2) + '\n')
    def normalized(value):
        return str(value).replace(str(source), '<source>').replace(str(build), '<build>') \
            .replace(str(HERE), '<observer>').replace(str(root), '<artifacts>')
    return json.loads(raw), {
        'observer_sha256': sha(HERE / 'scale-count.cpp'),
        'object_sha256': sha(obj), 'binary_sha256': sha(binary),
        'compile_command': [normalized(v) for v in cmd],
        'compile_cwd': normalized(entry['directory']),
        'link_command': [normalized(v) for v in link],
    }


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
    entry = require_build_artifacts(
        source, build, root, ninja, slang, mvk, options, args.reuse)

    # Include radius-cap tol=3.0 (ceil(3·tol)=9 → clamp 6) alongside production 1.5.
    tols = ['0.0', '0.5', '0.75', '1.5', '3.0']
    isolated = {}
    dumps = {}
    libraries = None
    iso_objs = {}
    iso_bins = {}
    for tol in tols:
        iso_bin, iso_obj, libraries = compile_isolated(source, build, root, mvk, tol, entry)
        iso_bins[tol] = iso_bin
        iso_objs[tol] = iso_obj
        cap, dump = capture(iso_bin, root, f'ssim-bt-iso-{tol}-')
        isolated[tol] = cap
        for p in sorted(dump.iterdir()):
            if p.is_file():
                dumps[dump.name + '/' + p.name] = sha(p)

    comp_bin, comp_obj, _ = compile_composition(source, build, root, mvk)
    composition, comp_dump = capture(comp_bin, root, 'ssim-bt-comp-')
    for p in sorted(comp_dump.iterdir()):
        if p.is_file():
            dumps[comp_dump.name + '/' + p.name] = sha(p)

    scale_count, scale_provenance = capture_scale_count(source, build, root)

    if archive_source(repo, root, True)[1:] != (archive_hash, count):
        raise RuntimeError('reference source archive changed during observation')

    modules = {p.name: sha(p) for p in sorted((build / 'spirv').glob('*.spv'))}
    if not any(n.endswith('.metal') for n in dumps):
        raise RuntimeError('missing actual Metal shader output')
    for name, digest in dumps.items():
        if name.endswith('.spv') and digest not in modules.values():
            raise RuntimeError('runtime module differs from archived source build')

    paths = ['src/kernels/loss/FusedSSIM.cuh', 'src/kernels/loss/FusedSSIM.cu',
             'src/backend/vulkan/shaders/fused_ssim.slang',
             'src/backend/vulkan/kernels/PerPixelLoss.cpp',
             'src/kernels/loss/PerPixelLoss.cuh', 'src/engine/EngineLoss.cpp']
    provenance = {
        'reference_commit': PIN,
        'archive_sha256': archive_hash,
        'verified_archived_source_files': count,
        'source_sha256': {n: sha(source / n) for n in paths},
        'observer_sha256': sha(HERE / 'main.cpp'),
        'composition_observer_sha256': sha(HERE / 'composition.cpp'),
        'build_script_sha256': sha(Path(__file__)),
        'shared_build_helper_sha256': sha(HERE.parent / 'native-optim-golden' / 'build.py'),
        'build_manifest_sha256': sha(root / 'ssim-bt-build-manifest.json'),
        'isolated_binary_sha256': {t: sha(iso_bins[t]) for t in tols},
        'isolated_object_sha256': {t: sha(iso_objs[t]) for t in tols},
        'composition_binary_sha256': sha(comp_bin),
        'composition_object_sha256': sha(comp_obj),
        'scale_count': scale_provenance,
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
        'blur_tolerances': [0.0, 0.5, 0.75, 1.5, 3.0],
        'profile': (
            'isolated=fused_ssim_inplace_vk blur_tolerance in {0,0.5,0.75,1.5,3.0} via '
            'checked-in main.cpp (includes 1x97/97x1 skinny + 49x25 cross-tile + '
            'radius-cap tol=3); composition=checked-in composition.cpp calling '
            'compute_multi_scale with RGB L1=.8 + ssim_blur_tolerant=.2 (NaNs on '
            'exact/black/all-mask are RGB zero-MSE, not SSIM primitive); '
            'reuse validates ar/SPIR-V magic+membership and recorded build manifest'
        ),
    }
    args.out.write_text(json.dumps({
        'schema': 'spirula.native_ssim_bt.v1',
        'provenance': provenance,
        'capture': {
            'isolated_by_tolerance': isolated,
            'default_composition': composition,
            'effective_scale_count': scale_count,
            'note': (
                'Primary contract is isolated fused blur-tolerant SSIM at tol=1.5. '
                'tol=0 matches plain SSIM. default_composition may show NaN adjoints '
                'on exact/black/all-mask from RGB zero-MSE reduction.'
            ),
        },
    }, separators=(',', ':')) + '\n')
    print(json.dumps({'out': str(args.out), 'sha256': sha(args.out)}))


if __name__ == '__main__':
    main()
