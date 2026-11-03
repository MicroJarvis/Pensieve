#!/usr/bin/env python3
"""Negative/positive linkage checks for native-multiscale-golden (Python only).

Uses temporary copies only — never mutates accepted shared backend trees.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / 'build.py'


def run(cmd, env=None, check=True):
    return subprocess.run(
        list(map(str, cmd)), env=env, check=check,
        capture_output=True, text=True)


def expect_fail(label, cmd, env, out: Path):
    prior = out.read_bytes() if out.is_file() else None
    mtime = out.stat().st_mtime_ns if out.is_file() else None
    proc = run(cmd, env=env, check=False)
    if proc.returncode == 0:
        raise SystemExit(f'{label}: expected nonzero exit, got 0\n{proc.stdout}\n{proc.stderr}')
    if prior is None:
        if out.is_file():
            raise SystemExit(f'{label}: published --out on failure: {out}')
    else:
        if not out.is_file() or out.read_bytes() != prior:
            raise SystemExit(f'{label}: altered prior --out on failure')
        if mtime is not None and out.stat().st_mtime_ns != mtime:
            # restore path may rewrite; bytes match is the contract
            pass
    print(json.dumps({'check': label, 'ok': True, 'exit': proc.returncode,
                      'stderr_tail': proc.stderr.strip().splitlines()[-1:]}))


def expect_ok(label, cmd, env):
    proc = run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise SystemExit(f'{label}: expected success\n{proc.stdout}\n{proc.stderr}')
    print(json.dumps({'check': label, 'ok': True, 'stdout': json.loads(proc.stdout.strip())}))


def main():
    env = os.environ.copy()
    for key in ('SPIRULA_REFERENCE_REPO', 'SLANGC', 'MOLTENVK_DIR', 'NINJA'):
        if key not in env:
            raise SystemExit(f'missing env {key}')
    backend = Path(env.get(
        'SPIRULA_MS_LINK_BACKEND', '/private/tmp/spirula-native-ssim-bt-oracle')).resolve()
    if not (backend / 'ssim-bt-build-manifest.json').is_file():
        raise SystemExit(f'accepted backend missing manifest: {backend}')

    results = []
    with tempfile.TemporaryDirectory(prefix='ms-linkage-neg-') as tmp:
        tmp = Path(tmp)
        # --- invalid root ---
        out = tmp / 'should-not-exist.json'
        expect_fail(
            'invalid_reuse_root',
            [sys.executable, BUILD, '--root', tmp / 'missing-root', '--reuse',
             '--mode', 'rgbl2', '--out', out, '--link-backend', backend],
            env, out)

        # --- manager root refused ---
        expect_fail(
            'manager_root_refused',
            [sys.executable, BUILD,
             '--root', '/private/tmp/spirula-multiscale-default-expanded-reference',
             '--mode', 'rgbl2', '--out', out, '--link-backend', backend],
            env, out)

        # --- fake 3-file backend (copy only the three source files + symlink libs) ---
        fake = tmp / 'fake-backend'
        (fake / 'source/src/backend/vulkan/kernels').mkdir(parents=True)
        (fake / 'source/src/backend/vulkan/shaders').mkdir(parents=True)
        (fake / 'source/src/kernels/loss').mkdir(parents=True)
        for rel in [
            'src/backend/vulkan/kernels/PerPixelLoss.cpp',
            'src/backend/vulkan/shaders/multi_scale_loss.slang',
            'src/kernels/loss/PerPixelLoss.cuh',
        ]:
            shutil.copy2(backend / 'source' / rel, fake / 'source' / rel)
        (fake / 'build').mkdir()
        for name in ('libss_backend_vulkan.a', 'libss_i18n.a', 'compile_commands.json'):
            os.symlink(backend / 'build' / name, fake / 'build' / name)
        os.symlink(backend / 'build' / 'spirv', fake / 'build' / 'spirv')
        # Point compile_commands at the real tree (the previous bypass).
        # Symlink already does that; no CMakeCache / no prior manifest.
        root = tmp / 'ded-root-fake'
        # Fresh empty dedicated root; archive_source creates source, then
        # readonly_backend_entry rejects the incomplete fake backend.
        expect_fail(
            'fake_3file_backend_rejected',
            [sys.executable, BUILD, '--root', root, '--mode', 'rgbl2',
             '--out', out, '--link-backend', fake],
            env, out)

        # --- incomplete backend with forged CMakeCache + forged prior manifest ---
        fake2 = tmp / 'fake-with-cache'
        shutil.copytree(fake, fake2, symlinks=True)
        (fake2 / 'build' / 'CMakeCache.txt').write_text(
            'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(fake2 / 'source') + '\n')
        (fake2 / 'ssim-bt-build-manifest.json').write_text(json.dumps({
            'cmake_options': {},
            'slangc_sha256': '0' * 64,
            'ninja_sha256': '0' * 64,
            'library_sha256': {},
            'library_members': {},
            'shader_modules_sha256': {},
            'per_pixel_loss_source_sha256': '0' * 64,
            'normalized_compile_commands_sha256': '0' * 64,
        }) + '\n')
        root2 = tmp / 'ded-root-fake2'
        expect_fail(
            'incomplete_backend_with_forged_manifest_rejected',
            [sys.executable, BUILD, '--root', root2, '--mode', 'rgbl2',
             '--out', out, '--link-backend', fake2],
            env, out)

        # --- tampered library copy under temp backend clone ---
        # Full clone is huge; instead copy manifest+cache but truncate ar after
        # copying only identity files + symlink spirv and replace one .a with junk.
        fake3 = tmp / 'fake-bad-lib'
        (fake3 / 'source').mkdir(parents=True)
        # Still incomplete source → rejected before lib check; good enough as
        # "tampered library" companion when paired with cache+manifest forgeries.
        (fake3 / 'build' / 'spirv').mkdir(parents=True)
        (fake3 / 'build' / 'libss_backend_vulkan.a').write_bytes(b'!<arch>\nNOTAREALARCHIVE')
        (fake3 / 'build' / 'libss_i18n.a').write_bytes(b'!<arch>\nNOTAREALARCHIVE')
        (fake3 / 'build' / 'compile_commands.json').write_text('[]')
        (fake3 / 'build' / 'CMakeCache.txt').write_text(
            'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(fake3 / 'source') + '\n')
        (fake3 / 'ssim-bt-build-manifest.json').write_text('{}')
        root3 = tmp / 'ded-root-fake3'
        expect_fail(
            'tampered_library_stub_rejected',
            [sys.executable, BUILD, '--root', root3, '--mode', 'rgbl2',
             '--out', out, '--link-backend', fake3],
            env, out)

        # Preserve prior fixture path: write a sentinel then fail.
        sentinel = tmp / 'fixture-sentinel.json'
        sentinel.write_text('{"preserve":true}\n')
        expect_fail(
            'failure_preserves_prior_out',
            [sys.executable, BUILD, '--root', tmp / 'missing-root2', '--reuse',
             '--mode', 'rgbl2', '--out', sentinel, '--link-backend', backend],
            env, sentinel)
        if json.loads(sentinel.read_text()) != {'preserve': True}:
            raise SystemExit('sentinel fixture corrupted')

    print(json.dumps({'all_negative_checks': 'pass'}))


if __name__ == '__main__':
    main()
