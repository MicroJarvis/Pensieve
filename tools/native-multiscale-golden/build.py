#!/usr/bin/env python3
"""Observe original pinned compute_multi_scale_per_pixel_losses into fixtures.

Checked-in observer (main.cpp) includes archived PerPixelLoss.cpp — no cloned
C++ algorithm and no manager /private/tmp capture fallback as runtime input.
Dedicated --root only; accepted shared backends may be read-only linked with
full identity proof (never configure/relink/delete/write them).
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
from build import PIN, archive_source, run  # noqa: E402

import importlib.util

_spec = importlib.util.spec_from_file_location(
    'ssim_bt_golden_build', HERE.parent / 'native-ssim-bt-golden' / 'build.py')
_ssim_bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ssim_bt)
link_oracle = _ssim_bt.link_oracle
require_build_artifacts = _ssim_bt.require_build_artifacts
validate_ar_archive = _ssim_bt.validate_ar_archive
validate_spirv_modules = _ssim_bt.validate_spirv_modules
write_build_manifest = _ssim_bt.write_build_manifest
load_build_manifest = _ssim_bt.load_build_manifest
frameworks = _ssim_bt.frameworks


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_bytes(data: bytes):
    return hashlib.sha256(data).hexdigest()


REFUSED_ROOT_MARKERS = (
    'spirula-multiscale-default-expanded-reference',
    'spirula-multiscale-default-mask-boundary-reference',
    'spirula-multiscale-independent',
    'spirula-native-multiscale-independent',
    'spirula-multiscale-independent-rust',
)

# Paths required for multiscale loss provenance (canonical slang + headers).
REQUIRED_SOURCE_RELS = (
    'src/backend/vulkan/kernels/PerPixelLoss.cpp',
    'src/kernels/loss/PerPixelLoss.cuh',
    'src/backend/vulkan/shaders/multi_scale_loss.slang',
    'src/backend/vulkan/shaders/fused_ssim.slang',
    'src/kernels/loss/FusedSSIM.cuh',
    'src/kernels/loss/FusedSSIM.cu',
    'src/engine/EngineLoss.cpp',
)


def refuse_manager_root(root: Path):
    text = str(root)
    for marker in REFUSED_ROOT_MARKERS:
        if marker in text:
            raise SystemExit(
                f'refusing manager evidence tree as --root ({marker}); '
                'use a dedicated oracle root')


def refuse_manager_inputs(*paths: Path):
    for p in paths:
        text = str(p)
        for marker in REFUSED_ROOT_MARKERS:
            if marker in text:
                raise SystemExit(
                    f'refusing manager path as runtime input: {p}')


def normalize_compile_commands_text(text: str, source: Path, build: Path) -> str:
    return text.replace(str(source), '<source>').replace(str(build), '<build>')


def normalize_path_list(values, source: Path, build: Path, root: Path, observer: Path):
    out = []
    for v in values:
        s = str(v)
        s = s.replace(str(source), '<source>').replace(str(build), '<build>')
        s = s.replace(str(root), '<artifacts>').replace(str(observer), '<observer>')
        out.append(s)
    return out


def assert_source_trees_identical(trusted: Path, candidate: Path, label: str):
    """Byte/file-set/link-free compare. Read-only; never writes candidate."""
    if any(p.is_symlink() for p in candidate.rglob('*')):
        raise RuntimeError(f'{label} source contains symlinks')
    trusted_files = {
        str(p.relative_to(trusted)): p for p in trusted.rglob('*') if p.is_file()
    }
    candidate_files = {
        str(p.relative_to(candidate)): p for p in candidate.rglob('*') if p.is_file()
    }
    if set(trusted_files) != set(candidate_files):
        missing = sorted(set(trusted_files) - set(candidate_files))[:8]
        extra = sorted(set(candidate_files) - set(trusted_files))[:8]
        raise RuntimeError(
            f'{label} source file-set differs from verified archive '
            f'(trusted={len(trusted_files)} candidate={len(candidate_files)} '
            f'missing={missing} extra={extra})')
    for rel, tp in trusted_files.items():
        if tp.read_bytes() != candidate_files[rel].read_bytes():
            raise RuntimeError(f'{label} source byte mismatch on {rel}')
    return len(trusted_files)


def read_cmake_home(cache: Path) -> Path:
    for line in cache.read_text().splitlines():
        if line.startswith('CMAKE_HOME_DIRECTORY:INTERNAL='):
            return Path(line.split('=', 1)[1]).resolve()
    raise RuntimeError(f'{cache} missing CMAKE_HOME_DIRECTORY')


def compile_observer(source, build, root, mvk, entry, with_fd):
    """Compile checked-in main.cpp including archived PerPixelLoss.cpp."""
    inc = source / 'src/backend/vulkan/kernels/PerPixelLoss.cpp'
    if not inc.is_file():
        raise RuntimeError(f'archived PerPixelLoss missing: {inc}')
    gen = root / 'multiscale-observer.cpp'
    text = (HERE / 'main.cpp').read_text().replace(
        '#include "PERPIXEL_LOSS_CPP_INCLUDE"',
        '#include "' + str(inc) + '"',
    )
    gen.write_text(text)
    obj = root / 'multiscale-observer.o'
    cmd = shlex.split(entry['command'])
    cmd[cmd.index('-c') + 1] = str(gen)
    cmd[cmd.index('-o') + 1] = str(obj)
    # Force the archived source include path ahead of any stale -I.
    cmd.insert(cmd.index('-c'), '-I' + str(source / 'src'))
    cmd.insert(cmd.index('-c'), '-I' + str(build))
    if with_fd:
        cmd.insert(cmd.index('-c'), '-DMS_ORACLE_WITH_FD=1')
    compile_cwd = entry['directory']
    subprocess.run(cmd, cwd=compile_cwd, check=True)
    libraries = [
        build / 'libss_backend_vulkan.a',
        build / 'libss_i18n.a',
        mvk / 'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a',
    ]
    for lib in libraries:
        if not lib.is_file():
            raise RuntimeError(f'missing link library: {lib}')
    binary = root / 'multiscale-oracle'
    link_cmd = ['c++', '-O3', str(obj)] + [str(p) for p in libraries] + frameworks() + [
        '-o', str(binary),
    ]
    run(link_cmd, root / 'multiscale-link.log')
    return {
        'binary': binary,
        'obj': obj,
        'libraries': libraries,
        'gen': gen,
        'compile_command': cmd,
        'compile_cwd': compile_cwd,
        'link_command': link_cmd,
    }


def capture(binary, root, mode, with_fd):
    dump = Path(tempfile.mkdtemp(prefix=f'ms-{mode}-runtime-', dir=root))
    env = os.environ.copy()
    env['MVK_CONFIG_SHADER_DUMP_DIR'] = str(dump)
    env['SS_VK_VERBOSE'] = '1'
    cmd = [str(binary), '--mode', mode]
    if with_fd and mode == 'rgbl2':
        cmd.append('--fd')
    log = root / f'multiscale-{mode}-capture.log'
    with log.open('w') as err:
        raw = subprocess.check_output(cmd, stderr=err, env=env)
    data = json.loads(raw)
    if 'cases' not in data or not data['cases']:
        raise RuntimeError(f'{mode} capture produced no cases')
    return data, dump


def wrap_fixture(mode, capture_data, provenance):
    cases = capture_data['cases']
    if mode == 'rgbl2':
        expected = 10
        schema = 'spirula-native-multiscale-rgbl2-v1'
    elif mode == 'default':
        expected = 128
        schema = 'spirula-native-multiscale-default-v1'
    elif mode == 'underflow':
        expected = 16
        schema = 'spirula-native-multiscale-underflow-v1'
    elif mode == 'sparse-underflow':
        expected = 16
        schema = 'spirula-native-multiscale-sparse-underflow-v1'
    elif mode == 'score-map':
        expected = 304
        schema = 'spirula-native-score-map-v1'
    else:
        expected = 32
        schema = 'spirula-native-multiscale-allmask-v1'
    if len(cases) != expected:
        raise RuntimeError(f'{mode} expected {expected} cases, got {len(cases)}')
    payload = {
        'schema': schema,
        'pin': PIN,
        'scope': capture_data['scope'],
        'case_count': len(cases),
        'source': (
            'original compute_multi_scale_per_pixel_losses '
            '(unmodified PerPixelLoss.cpp via checked-in observer)'
        ),
        'notes': [
            'Checked-in oracle fixture; tests must not read /private/tmp manager paths.',
            'Production VJP is not generally the exact adjoint of masked mean pooling.',
            'Classify nonfinite cases explicitly; do not globally whitelist NaN.',
            'rgb_loss is current synchronous DevicePool PplTotalLosses RgbLoss only.',
            'Capture is current RGB scalar only; do not claim whole-capture bit identity '
            'vs independent (scalar rows may differ by 1 ULP).',
        ],
        'cases': cases,
        'provenance': provenance,
    }
    if mode == 'default':
        payload['composition'] = {
            'rgb_l1': 0.8,
            'ssim_blur_tolerant': 0.2,
            'perceptual': 'SsimBlurTolerant',
        }
    if mode == 'allmask':
        payload['mask_policy'] = 'all_false_per_pixel'
    if mode == 'underflow':
        payload['notes'].append(
            'FP32 raw RGBL2 denormal flush-to-zero: 1e-15 finite; '
            '1e-20/1e-23/1e-25 exact-zero raw → nonfinite grads. No epsilon gate.'
        )
        payload['composition'] = {
            'rgb_l1': 0.8,
            'ssim_blur_tolerant': 0.2,
            'perceptual': 'SsimBlurTolerant',
        }
    if mode == 'sparse-underflow':
        payload['notes'].append(
            'Sparse whole-reduce witness: 2x2 render=0, only target pixel0 R '
            'nonzero (deltas 2e-18/2e-19/3e-19/1e-19 × levels 1..4). '
            '4 finite (2e-18 all levels); 12 reject. Two rejects (2e-19/3e-19 '
            'at scale 1) keep positive normal raw RGBL2 but /mask_count FTZ. '
            'current_raw_rgb_l2 from same original call. Dense underflow '
            'unchanged. No epsilon gate.'
        )
        payload['composition'] = {
            'rgb_l1': 0.8,
            'ssim_blur_tolerant': 0.2,
            'perceptual': 'SsimBlurTolerant',
        }
    if mode == 'score-map':
        payload['notes'].append(
            'Raw densify/score maps from original API: plain+BT × '
            '{none,loss_full,ssim_full,ssim_cs,ssim_structure} × λ∈{0.2,0}. '
            'Maps are kernel raw (EngineLoss power/normalize NOT applied). '
            'Training VJP independent of map mode. Existing 5 multiscale '
            'fixtures unchanged.'
        )
        payload['composition'] = {
            'rgb_l1': 0.8,
            'map_modes': [
                'none', 'loss_full', 'ssim_full', 'ssim_cs', 'ssim_structure'
            ],
            'perceptual': ['ssim', 'ssim_blur_tolerant'],
            'raw_unprocessed': True,
        }
    return payload


def readonly_backend_entry(backend_root: Path, trusted_source: Path, slang: Path, ninja: Path,
                           options: dict):
    """Prove an immutable accepted backend matches the dedicated PIN archive.

    Never writes into backend_root. Never calls archive_source on the backend
    (that helper would write source.tar). Requires prior ssim-bt-build-manifest
    and CMakeCache identity — incomplete 3-file trees are rejected.
    """
    refuse_manager_inputs(backend_root)
    backend_root = backend_root.resolve()
    if any(p.is_symlink() for p in backend_root.rglob('*')
           if p.name in ('libss_backend_vulkan.a', 'libss_i18n.a') or p.suffix == '.spv'):
        # Symlinked libs/SPIR-V alone are insufficient proof when source is incomplete;
        # still allow only after full identity below, but refuse if the whole tree is a
        # stub that only symlinks artifacts.
        pass

    build = backend_root / 'build'
    backend_source = backend_root / 'source'
    backend = build / 'libss_backend_vulkan.a'
    i18n = build / 'libss_i18n.a'
    cc_path = build / 'compile_commands.json'
    cache = build / 'CMakeCache.txt'
    prior_manifest_path = backend_root / 'ssim-bt-build-manifest.json'

    for path in (backend, i18n, cc_path, cache, prior_manifest_path, backend_source):
        if not path.exists():
            raise RuntimeError(
                f'readonly backend missing required identity artifact: {path}')

    # 1) Complete source tree vs already-verified dedicated archive (read-only).
    file_count = assert_source_trees_identical(
        trusted_source, backend_source, 'readonly backend')
    for rel in REQUIRED_SOURCE_RELS:
        if not (backend_source / rel).is_file():
            raise RuntimeError(f'readonly backend source missing {rel}')

    # 2) CMake home must be the backend archive itself.
    home = read_cmake_home(cache)
    if home != backend_source.resolve():
        raise RuntimeError(
            f'CMAKE_HOME_DIRECTORY {home} != backend source {backend_source.resolve()}')

    # 3) Structural library / SPIR-V gates.
    backend_members = validate_ar_archive(backend, ['PerPixelLoss.cpp.o'])
    i18n_members = validate_ar_archive(i18n, ['Locale.cpp.o'])
    spirv_digests = validate_spirv_modules(build / 'spirv')

    # 4) compile_commands entry must live UNDER the backend archive (not an
    # external real tree leaked through a fake stub).
    cc_text = cc_path.read_text()
    cc = json.loads(cc_text)
    entry = next((c for c in cc if c.get('file', '').endswith('/PerPixelLoss.cpp')), None)
    if entry is None:
        raise RuntimeError('readonly backend compile_commands missing PerPixelLoss.cpp')
    src_file = Path(entry['file']).resolve()
    if not src_file.is_file() or not src_file.is_relative_to(backend_source.resolve()):
        raise RuntimeError(
            f'PerPixelLoss compile unit escapes backend archive: {src_file}')
    cmd = entry.get('command', '')
    if str(backend_source.resolve()) not in cmd and str(backend_source) not in cmd:
        raise RuntimeError(
            'compile_commands PerPixelLoss entry does not reference backend archive source')
    cwd = Path(entry.get('directory', '')).resolve()
    if not cwd.is_dir():
        raise RuntimeError(f'compile_commands cwd missing: {cwd}')

    normalized = normalize_compile_commands_text(
        cc_text, backend_source.resolve(), build.resolve())
    normalized_digest = sha_bytes(normalized.encode())

    # 5) Recompute identity and match the backend's prior ssim-bt-build-manifest.
    prior = load_build_manifest(prior_manifest_path)
    current = {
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
        'normalized_compile_commands_sha256': normalized_digest,
    }
    for key in ('cmake_options', 'slangc_sha256', 'ninja_sha256',
                'per_pixel_loss_source_sha256', 'normalized_compile_commands_sha256'):
        if prior.get(key) != current[key]:
            raise RuntimeError(
                f'readonly backend manifest drift on {key}: '
                f'prior={prior.get(key)!r} now={current[key]!r}')
    if prior.get('library_sha256') != current['library_sha256']:
        raise RuntimeError('readonly backend library digests differ from prior manifest')
    if prior.get('shader_modules_sha256') != current['shader_modules_sha256']:
        raise RuntimeError('readonly backend SPIR-V digests differ from prior manifest')
    for lib, members in prior.get('library_members', {}).items():
        if set(members) != set(current['library_members'].get(lib, [])):
            raise RuntimeError(f'readonly backend ar membership drifted for {lib}')

    # Dedicated archive PerPixelLoss must match backend unit.
    if sha(trusted_source / 'src/backend/vulkan/kernels/PerPixelLoss.cpp') != sha(src_file):
        raise RuntimeError('dedicated archive PerPixelLoss digest differs from backend unit')

    return {
        'entry': entry,
        'build': build,
        'backend_source': backend_source,
        'backend_members': backend_members,
        'i18n_members': i18n_members,
        'spirv_digests': spirv_digests,
        'backend_root': str(backend_root),
        'library_sha256': current['library_sha256'],
        'prior_manifest_path': str(prior_manifest_path),
        'prior_manifest_sha256': sha(prior_manifest_path),
        'normalized_compile_commands_sha256': normalized_digest,
        'verified_source_files': file_count,
        'per_pixel_loss_source_sha256': current['per_pixel_loss_source_sha256'],
    }


def compare_reuse_manifest(prior: dict, current: dict):
    for key in (
        'mode', 'linked_backend_root', 'archive_sha256', 'cmake_options',
        'slangc_sha256', 'ninja_sha256', 'library_sha256', 'library_members',
        'shader_modules_sha256', 'per_pixel_loss_source_sha256',
        'normalized_compile_commands_sha256', 'linked_build_manifest_sha256',
    ):
        if key in prior and prior.get(key) != current.get(key):
            raise RuntimeError(
                f'dedicated --reuse identity drift on {key}: '
                f'prior={prior.get(key)!r} now={current.get(key)!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True,
                        help='dedicated oracle artifact root (never a manager tree)')
    parser.add_argument('--out', type=Path, required=True,
                        help='fixtures/.../native-multiscale-<mode>.json')
    parser.add_argument('--mode', choices=('rgbl2', 'default', 'allmask',
                                           'underflow', 'sparse-underflow',
                                           'score-map'),
                        required=True)
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--link-backend', type=Path, default=None,
                        help='read-only accepted backend root with matching pin identity')
    parser.add_argument('--fd', action='store_true',
                        help='include finite-difference fields (rgbl2 only)')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('this profile requires macOS')

    root = args.root.resolve()
    refuse_manager_root(root)
    repo = Path(os.environ.get('SPIRULA_REFERENCE_REPO', '')).resolve()
    if not repo.is_dir():
        raise SystemExit('SPIRULA_REFERENCE_REPO must point at the pinned reference checkout')
    if root.is_relative_to(repo) or root.is_relative_to(HERE.parents[1]):
        raise SystemExit('root must be outside both repositories')
    if not args.reuse and root.exists() and any(root.iterdir()):
        raise SystemExit(f'refusing non-empty root without --reuse: {root}')
    if args.reuse and not root.is_dir():
        raise SystemExit(f'--reuse requires existing root directory: {root}')

    out_existed = args.out.is_file()
    out_prior = args.out.read_bytes() if out_existed else None

    try:
        # Root may already exist empty (caller created it); refuse only when
        # non-empty without --reuse (checked above).
        root.mkdir(parents=True, exist_ok=True)
        slang = Path(os.environ['SLANGC']).resolve(strict=True)
        mvk = Path(os.environ['MOLTENVK_DIR']).resolve(strict=True)
        ninja = Path(os.environ['NINJA']).resolve(strict=True)
        # Archive into dedicated root only — never into a linked accepted backend.
        source, archive_hash, count = archive_source(repo, root, args.reuse)
        options = {
            'CMAKE_BUILD_TYPE': 'Release',
            'SS_BACKEND': 'vulkan',
            'SS_BUILD_GUI': 'OFF',
            'SS_BUILD_SAM': 'OFF',
            'SS_BUILD_SFM': 'OFF',
            'SS_BUILD_BACKEND_TESTS': 'OFF',
            'SS_FONT_CJK': 'none',
            'SS_MACOS_VULKAN': 'static',
        }

        linked = None
        if args.link_backend is not None:
            linked = readonly_backend_entry(
                args.link_backend, source, slang, ninja, options)
            entry = linked['entry']
            build = linked['build']
            # Observer must include OUR dedicated archive unit, not a foreign path.
            # compile_commands still comes from the linked backend for flags/cwd.
            manifest_body = {
                'mode': 'readonly-link',
                'linked_backend_root': linked['backend_root'],
                'archive_source': str(source),
                'archive_sha256': archive_hash,
                'cmake_options': options,
                'slangc_sha256': sha(slang),
                'ninja_sha256': sha(ninja),
                'library_sha256': linked['library_sha256'],
                'library_members': {
                    'libss_backend_vulkan.a': linked['backend_members'],
                    'libss_i18n.a': linked['i18n_members'],
                },
                'shader_modules_sha256': linked['spirv_digests'],
                'per_pixel_loss_source_sha256': linked['per_pixel_loss_source_sha256'],
                'normalized_compile_commands_sha256':
                    linked['normalized_compile_commands_sha256'],
                'linked_build_manifest_sha256': linked['prior_manifest_sha256'],
                'verified_backend_source_files': linked['verified_source_files'],
            }
            prior_path = root / 'multiscale-build-manifest.json'
            if args.reuse and prior_path.is_file():
                compare_reuse_manifest(load_build_manifest(prior_path), manifest_body)
            write_build_manifest(prior_path, manifest_body)
        else:
            build = root / 'build'
            entry = require_build_artifacts(
                source, build, root, ninja, slang, mvk, options, args.reuse)
            if (root / 'ssim-bt-build-manifest.json').is_file():
                (root / 'multiscale-build-manifest.json').write_text(
                    (root / 'ssim-bt-build-manifest.json').read_text())

        compiled = compile_observer(source, build, root, mvk, entry, args.fd)
        binary = compiled['binary']
        obj = compiled['obj']
        libraries = compiled['libraries']
        gen = compiled['gen']
        cap, dump = capture(binary, root, args.mode, args.fd)

        if archive_source(repo, root, True)[1:] != (archive_hash, count):
            raise RuntimeError('reference source archive changed during observation')

        modules = {p.name: sha(p) for p in sorted((build / 'spirv').glob('*.spv'))}
        dumps = {p.name: sha(p) for p in sorted(dump.iterdir()) if p.is_file()}
        if not any(n.endswith('.metal') for n in dumps):
            raise RuntimeError('missing actual Metal shader dump from capture')
        for name, digest in dumps.items():
            if name.endswith('.spv') and digest not in modules.values():
                raise RuntimeError(f'runtime SPIR-V {name} not in archived build modules')

        source_sha = {n: sha(source / n) for n in REQUIRED_SOURCE_RELS}
        provenance = {
            'reference_commit': PIN,
            'archive_sha256': archive_hash,
            'verified_archived_source_files': count,
            'source_sha256': source_sha,
            'multi_scale_loss_slang_sha256':
                source_sha['src/backend/vulkan/shaders/multi_scale_loss.slang'],
            'fused_ssim_slang_sha256':
                source_sha['src/backend/vulkan/shaders/fused_ssim.slang'],
            'observer_sha256': sha(HERE / 'main.cpp'),
            'generated_observer_sha256': sha(gen),
            'object_sha256': sha(obj),
            'binary_sha256': sha(binary),
            'build_script_sha256': sha(Path(__file__)),
            'library_sha256': {p.name: sha(p) for p in libraries},
            'shader_modules_sha256': modules,
            'runtime_shader_dumps_sha256': dumps,
            'slangc_sha256': sha(slang),
            'ninja_sha256': sha(ninja),
            'compiler': subprocess.check_output(
                ['c++', '--version'], text=True).splitlines()[0],
            'mode': args.mode,
            'link_backend': str(args.link_backend.resolve()) if args.link_backend else None,
            'linked_build_manifest_sha256':
                linked['prior_manifest_sha256'] if linked else None,
            'normalized_compile_commands_sha256':
                linked['normalized_compile_commands_sha256'] if linked else None,
            'observer_compile_command': normalize_path_list(
                compiled['compile_command'], source, build, root, HERE),
            'observer_compile_cwd': normalize_path_list(
                [compiled['compile_cwd']], source, build, root, HERE)[0],
            'observer_link_command': normalize_path_list(
                compiled['link_command'], source, build, root, HERE),
            'scalar_semantics': (
                'current synchronous DevicePool.lookup PplTotalLosses RgbLoss; '
                'not previous async display'
            ),
        }
        fixture = wrap_fixture(args.mode, cap, provenance)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + '.tmp')
        tmp.write_text(json.dumps(fixture, separators=(',', ':')) + '\n')
        tmp.replace(args.out)
        print(json.dumps({
            'out': str(args.out),
            'sha256': sha(args.out),
            'case_count': fixture['case_count'],
            'mode': args.mode,
            'archive_sha256': archive_hash,
        }))
    except Exception:
        # Do not leave a newly published fixture on failure; restore prior bytes.
        if out_prior is not None:
            args.out.write_bytes(out_prior)
        elif args.out.is_file() and not out_existed:
            args.out.unlink()
        raise


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.returncode or 1) from e
    except RuntimeError as e:
        print(f'native-multiscale-golden error: {e}', file=sys.stderr)
        raise SystemExit(1) from e
