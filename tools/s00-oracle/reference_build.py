#!/usr/bin/env python3
"""Fresh pinned macOS CMake CLI + existing production step-config observer.

Development-only provenance, never a Rust runtime dependency. No build reuse.
This records a build receipt; safe tensor publication and replay are later S00 gates.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
PIN = '9a24f09927944a795e7ba1bd8243a625bf419479'
ORIGIN = 'https://github.com/harry7557558/spirula-studio.git'
SCHEMA = 'spirula.reference_build.v1'
MAX_FILE = 2 << 30
MAX_TOTAL = 8 << 30
MAX_JSON = 16 << 20
VERSION = '2026.10.16 (9a24f09)'


def clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    for key in ('CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS',
                'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH',
                'CMAKE_PREFIX_PATH', 'CMAKE_TOOLCHAIN_FILE', 'CMAKE_GENERATOR',
                'DYLD_INSERT_LIBRARIES', 'DYLD_LIBRARY_PATH'):
        env.pop(key, None)
    env['GIT_OPTIONAL_LOCKS'] = '0'
    return env


def read_json(path):
    if path.stat().st_size > MAX_JSON:
        raise ValueError('JSON exceeds budget: ' + str(path))
    return json.loads(path.read_text())


def fingerprint(path):
    before = path.stat()
    if not path.is_file() or before.st_size > MAX_FILE:
        raise ValueError('missing file or file exceeds budget: ' + str(path))
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('file changed while hashing: ' + str(path))
    return {'bytes': before.st_size, 'sha256': digest.hexdigest()}


def bounded_files(paths):
    paths = sorted(set(paths))
    total = 0
    for path in paths:
        size = path.stat().st_size
        total += size
        if size > MAX_FILE or total > MAX_TOTAL:
            raise ValueError('inventory exceeds byte budget')
    return {str(path): fingerprint(path) for path in paths}


def source_identity(repo):
    command = [os.environ.get('CARGO', 'cargo'), 'run', '--quiet', '--manifest-path',
               str(WORKSPACE / 'Cargo.toml'), '-p', 'spirula-xtask', '--',
               'baseline', '--repo', str(repo), '--json']
    result = json.loads(subprocess.check_output(command, env=clean_env(), text=True))
    if result.get('scope') != 'source_only' or result.get('commit') != PIN:
        raise ValueError('source gate did not admit the reference pin')
    return result


def save_json(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def run(command, log, *, cwd, commands):
    command = [str(a) for a in command]
    commands.append({'argv': command, 'cwd': str(cwd), 'log': str(log)})
    with log.open('xb') as stream:
        subprocess.run(command, cwd=cwd, env=clean_env(), stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def cache_values(build):
    result = {}
    for row in (build / 'CMakeCache.txt').read_text().splitlines():
        if row and not row.startswith(('#', '//')) and '=' in row:
            key, value = row.split('=', 1)
            result[key.split(':', 1)[0]] = value
    return result


def bound_path(path, parent):
    # Owned source/build payloads may not escape through a symlink component.
    if not path.is_absolute():
        path = parent / path
    resolved = path.resolve(strict=True)
    if resolved != path or not resolved.is_relative_to(parent):
        raise ValueError('path escapes owned tree or uses links: ' + str(path))
    return resolved


def compile_entries(build, source):
    entries = read_json(build / 'compile_commands.json')
    if not isinstance(entries, list) or not entries:
        raise ValueError('missing CMake compilation entries')
    outputs = set()
    for entry in entries:
        if Path(entry['directory']).resolve(strict=True) != build:
            raise ValueError('compile directory differs from selected build')
        file = Path(entry['file'])
        if not file.is_absolute():
            file = build / file
        canonical_file = file.resolve(strict=True)
        bound_path(canonical_file, source if canonical_file.is_relative_to(source) else build)
        args = entry.get('arguments') or shlex.split(entry['command'])
        if args.count('-o') != 1 or args.count('-c') != 1:
            raise ValueError('unsupported CMake compiler command')
        if Path(args[args.index('-c') + 1]) != file:
            raise ValueError('compile command source differs from database')
        output = Path(args[args.index('-o') + 1])
        if not output.is_absolute():
            output = build / output
        # The database also lists tests not built by this target. Do not claim
        # they ran; every actual object below must have its own database entry.
        if output.exists():
            outputs.add(bound_path(output, build))
    actual = set(build.rglob('*.o'))
    # try_compile's host spirv tool has its separate CMake build, outside the
    # top-level compile DB, and is retained in the complete build inventory.
    actual = {p for p in actual if 'spirv_tool_build' not in p.parts
              and 'CompilerId' not in str(p)}
    if actual != outputs:
        raise ValueError('actual object set differs from CMake compile database')
    if not outputs:
        raise ValueError('no actual production objects')
    return entries, outputs


def production_link(text, build):
    candidates = []
    for line in text.splitlines():
        args = shlex.split(line)
        # CMake's supported macOS Ninja linker rule has no post-link mutation.
        if args[:2] == [':', '&&'] and args[-2:] == ['&&', ':']:
            args = args[2:-2]
            if args.count('-o') == 1 and args[args.index('-o') + 1] == 'spirula':
                if any(a in ('&&', ';', '|') or a.startswith('@') for a in args):
                    raise ValueError('unsupported shell/response-file link rule')
                candidates.append(args)
    if len(candidates) != 1:
        raise ValueError('expected one unambiguous production CLI link rule')
    args = candidates[0]
    for token in args:
        if token.endswith(('.o', '.a')) and not Path(token).is_absolute():
            bound_path(Path(token), build)
    return args


def owned_inventory(root):
    paths = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        directory = Path(directory)
        if directory == root / 'source':
            dirs[:] = [d for d in dirs if d != '.git']
        for name in dirs:
            if (directory / name).is_symlink():
                raise ValueError('linked inventory directory')
        for name in files:
            path = directory / name
            if path == root / 'receipt.json':
                continue
            bound_path(path, root)
            paths.append(path)
    return {str(Path(k).relative_to(root)): v for k, v in bounded_files(paths).items()}


def inspect_build(root):
    source, build = root / 'source', root / 'source/build'
    cache = cache_values(build)
    if Path(cache['CMAKE_HOME_DIRECTORY']).resolve(strict=True) != source:
        raise ValueError('CMake cache source root differs from selected source')
    if cache.get('SS_BACKEND') != 'vulkan' or cache.get('CMAKE_BUILD_TYPE') != 'Release':
        raise ValueError('CMake profile differs from admitted profile')
    entries, objects = compile_entries(build, source)
    main = [e for e in entries if Path(e['file']).resolve(strict=True) == source / 'src/app/Main.cpp']
    if len(main) != 1:
        raise ValueError('missing or ambiguous production main entry')
    shaders = list(build.rglob('*.spv'))
    generated = list(build.glob('vk_shaders_embedded.cpp'))
    if not shaders or not generated:
        raise ValueError('missing generated shader payload or embedding TU')
    return main[0], {'objects': len(objects), 'spirv_blobs': len(shaders),
                     'shader_embedding_tus': len(generated)}


def external_files(roots):
    files = set()
    for root in roots:
        root = root.resolve(strict=True)
        if root.is_file():
            files.add(root)
            continue
        for directory, _, names in os.walk(root, followlinks=False):
            for name in names:
                path = (Path(directory) / name).resolve(strict=True)
                if not path.is_relative_to(root):
                    raise ValueError('dependency link escapes declared root')
                if path.is_file():
                    files.add(path)
    return bounded_files(files)


def consumed_dependencies(root, allowed):
    """Ninja's actual compiler dependency closure and target's static inputs."""
    build = root / 'source/build'
    paths = set()
    for line in (root / 'ninja-deps.log').read_text().splitlines():
        if line.startswith('    '):
            paths.add(Path(line[4:]))
        elif line and not line.endswith('(VALID)'):
            raise ValueError('invalid/stale Ninja compiler dependency record')
    for line in (root / 'ninja-inputs.log').read_text().splitlines():
        if line:
            # SsChecks.cmake's two always-run source lints intentionally have
            # no stamp file. Only these pinned custom-command nodes may lack
            # a file; an arbitrary missing compiler/link input still fails.
            if line in ('CMakeFiles/ss_check_comment_length', 'CMakeFiles/ss_check_winmacro'):
                if (build / line).exists():
                    raise ValueError('unexpected file for stamp-less source lint')
                continue
            paths.add(Path(line))
    depfile = (root / 'observer.d').read_text().replace('\\\n', ' ')
    if not depfile.startswith('observer:'):
        raise ValueError('invalid observer dependency target')
    paths.update(Path(name) for name in shlex.split(depfile.split(':', 1)[1]))
    if not paths:
        raise ValueError('empty actual compiler dependency closure')
    external = set()
    for path in paths:
        if not path.is_absolute():
            path = build / path
        resolved = path.resolve(strict=True)
        if not resolved.is_file():
            raise ValueError('compiler input is not a regular file')
        if resolved.is_relative_to(root):
            bound_path(resolved, root)
        elif not any(resolved.is_relative_to(p) for p in allowed):
            raise ValueError('undeclared compiler/link dependency: ' + str(resolved))
        else:
            external.add(resolved)
    return bounded_files(external)


def check_receipt(root, selected=None):
    root = root.resolve(strict=True)
    record = read_json(root / 'receipt.json')
    if record.get('schema') != SCHEMA or record.get('root') != str(root):
        raise ValueError('wrong receipt schema or canonical bundle root')
    alias = Path(record['source_alias'])
    if not alias.is_symlink() or alias.resolve(strict=True) != root / 'source':
        raise ValueError('CMake source alias no longer identifies selected source')
    if source_identity(root / 'source') != record['source_identity']:
        raise ValueError('source identity changed since build')
    _, counts = inspect_build(root)
    if counts != record['counts']:
        raise ValueError('object/shader set changed since build')
    for key in ('cli', 'observer'):
        binary = bound_path(root / record[key], root)
        if selected is not None and key == 'observer' and selected.resolve(strict=True) != binary:
            raise ValueError('selected binary differs from built observer')
    # Re-derive the linkage from the retained Ninja graph and require exactly
    # the recorded entry-object substitution, never a self-reported version.
    build = root / 'source/build'
    link = production_link((root / 'ninja-commands.log').read_text(), build)
    if link != record['production_link']:
        raise ValueError('production link differs from build graph')
    expected = link.copy()
    main_object = 'CMakeFiles/spirula.dir/src/app/Main.cpp.o'
    if expected.count(main_object) != 1:
        raise ValueError('missing production main object')
    expected[expected.index(main_object)] = str(root / 'observer.o')
    expected[expected.index('-o') + 1] = str(root / 'observer')
    if expected != record['observer_link']:
        raise ValueError('observer linkage differs from production object substitution')
    if not record['inventory'] or owned_inventory(root) != record['inventory']:
        raise ValueError('owned source/build/object/shader/binary inventory changed')
    external = record['external']
    if not external or bounded_files([Path(k) for k in external]) != external:
        raise ValueError('toolchain or dependency bytes changed')
    if consumed_dependencies(root, [Path(p) for p in record['allowed_dependency_roots']]) != record['consumed_external']:
        raise ValueError('actual compiler/link dependency closure changed')
    return record


def build_bundle(args):
    if sys.platform != 'darwin':
        raise ValueError('this initial build profile requires macOS')
    repo = Path(os.environ['SPIRULA_REFERENCE_REPO']).resolve(strict=True)
    admitted = source_identity(repo)
    root = args.root.parent.resolve(strict=True) / args.root.name
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in (repo, WORKSPACE)):
        raise ValueError('fresh root must be outside both repositories')
    ninja = args.ninja.resolve(strict=True)
    slang = args.slangc.resolve(strict=True)
    mvk = args.moltenvk_dir.resolve(strict=True)
    omp = args.openmp_root.resolve(strict=True)
    cmake = Path(shutil.which('cmake')).resolve(strict=True)
    sdk = Path(subprocess.check_output(['xcrun', '--show-sdk-path'], text=True).strip()).resolve(strict=True)
    clang = Path(subprocess.check_output(['xcrun', '--find', 'clang++'], text=True).strip()).resolve(strict=True)
    linker = Path(subprocess.check_output(['xcrun', '--find', 'ld'], text=True).strip()).resolve(strict=True)
    # Snapshot dependency payloads before configure; fresh CMake can only use
    # these explicitly selected external packages plus the recorded system SDK.
    external_roots = [ninja, cmake.parent.parent, Path('/usr/bin/c++'), Path('/usr/bin/cc'),
                      clang, linker, slang.parent.parent, mvk, omp]
    allowed = [sdk, clang.parents[1], cmake.parent.parent, slang.parent.parent, mvk, omp]
    external = external_files(external_roots)
    root.mkdir(mode=0o700, exist_ok=False)
    shutil.copyfile(Path(__file__), root / 'build-driver.py')
    commands = []
    source, build = root / 'source', root / 'source/build'
    run(['git', 'clone', '--shared', '--no-checkout', '--', repo, source],
        root / 'clone.log', cwd=root, commands=commands)
    run(['git', '-C', source, 'remote', 'set-url', 'origin', ORIGIN],
        root / 'origin.log', cwd=root, commands=commands)
    run(['git', '-C', source, 'checkout', '--detach', PIN],
        root / 'checkout.log', cwd=root, commands=commands)
    identity = source_identity(source)
    save_json(root / 'source-identity.json', identity)
    # Pinned spirv_tool's discover text splits dependency paths on whitespace.
    # Keep its production source untouched and give CMake an explicit alias to
    # this same canonical checkout. Record and revalidate that binding.
    alias = Path(tempfile.mkdtemp(prefix='spirula-reference-build-', dir='/private/tmp')).resolve() / 'source'
    alias.symlink_to(source, target_is_directory=True)
    build_alias = alias / 'build'
    options = {'CMAKE_BUILD_TYPE': 'Release', 'CMAKE_CXX_COMPILER': '/usr/bin/c++',
               'SS_BACKEND': 'vulkan', 'SS_BUILD_GUI': 'OFF', 'SS_BUILD_SAM': 'OFF',
               'SS_BUILD_SFM': 'OFF', 'SS_BUILD_BACKEND_TESTS': 'OFF',
               'SS_FONT_CJK': 'none', 'SS_MACOS_VULKAN': 'static',
               'CMAKE_EXPORT_COMPILE_COMMANDS': 'ON', 'CMAKE_MAKE_PROGRAM': ninja,
               'SS_SLANGC': slang, 'SS_MOLTENVK_DIR': mvk, 'OpenMP_ROOT': omp,
               'CMAKE_OSX_SYSROOT': sdk}
    run([cmake, '-S', alias, '-B', build_alias, '-G', 'Ninja'] +
        ['-D' + k + '=' + str(v) for k, v in options.items()],
        root / 'configure.log', cwd=root, commands=commands)
    run([cmake, '--build', build_alias, '--target', 'spirula', '--verbose', '-j', args.jobs],
        root / 'build.log', cwd=root, commands=commands)
    main, counts = inspect_build(root)
    run([ninja, '-C', build, '-t', 'commands', 'spirula'],
        root / 'ninja-commands.log', cwd=root, commands=commands)
    run([ninja, '-C', build, '-t', 'deps'],
        root / 'ninja-deps.log', cwd=root, commands=commands)
    run([ninja, '-C', build, '-t', 'inputs', 'spirula'],
        root / 'ninja-inputs.log', cwd=root, commands=commands)
    observer = root / 'observer.cpp'
    shutil.copyfile(HERE.parent / 'native-step-schedule-golden/main.cpp', observer)
    compile_command = main.get('arguments') or shlex.split(main['command'])
    compile_command[compile_command.index('-c') + 1] = str(observer)
    compile_command[compile_command.index('-o') + 1] = str(root / 'observer.o')
    compile_command += ['-MD', '-MF', str(root / 'observer.d'), '-MT', 'observer']
    run(compile_command, root / 'observer-compile.log', cwd=build, commands=commands)
    link = production_link((root / 'ninja-commands.log').read_text(), build)
    observer_link = link.copy()
    main_object = 'CMakeFiles/spirula.dir/src/app/Main.cpp.o'
    if observer_link.count(main_object) != 1:
        raise ValueError('missing production main object')
    observer_link[observer_link.index(main_object)] = str(root / 'observer.o')
    observer_link[observer_link.index('-o') + 1] = str(root / 'observer')
    run(observer_link, root / 'observer-link.log', cwd=build, commands=commands)
    consumed = consumed_dependencies(root, allowed)
    run([build / 'spirula', '--version'], root / 'version.log', cwd=root, commands=commands)
    if (root / 'version.log').read_text().strip() != VERSION:
        raise ValueError('CLI version differs from fixed pin')
    run([root / 'observer'], root / 'capture.json', cwd=root, commands=commands)
    capture = read_json(root / 'capture.json')
    original = read_json(WORKSPACE / 'fixtures/train-optim/native-step-schedule.json')['capture']
    if capture != original:
        raise ValueError('same production step-config observer differs from existing fixture')
    if source_identity(source) != identity or source_identity(repo) != admitted:
        raise ValueError('source changed during build/capture')
    if external_files(external_roots) != external:
        raise ValueError('toolchain/dependencies changed during build')
    for name, command in [('compiler', [clang, '--version']), ('linker', [linker, '-v']),
                          ('slang', [slang, '-v']), ('cmake', [cmake, '--version']),
                          ('ninja', [ninja, '--version']), ('os', ['sw_vers'])]:
        run(command, root / (name + '-version.log'), cwd=root, commands=commands)
    save_json(root / 'commands.json', commands)
    save_json(root / 'recipe.json', {k: str(v) for k, v in options.items()})
    record = {'schema': SCHEMA, 'root': str(root), 'source_identity': identity, 'source_alias': str(alias),
              'profile': 'fresh macOS Release headless Vulkan static; production CLI + entry-object observer',
              'cli': 'source/build/spirula', 'observer': 'observer', 'version': VERSION,
              'production_link': link, 'observer_link': observer_link,
              'counts': counts, 'external': external, 'consumed_external': consumed,
              'allowed_dependency_roots': [str(p) for p in allowed],
              'inventory': owned_inventory(root)}
    save_json(root / 'receipt.json', record)
    check_receipt(root)
    print(json.dumps({'root': str(root), 'receipt': fingerprint(root / 'receipt.json'),
                      'counts': counts, 'cases': len(capture['cases'])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build')
    build.add_argument('--root', type=Path, required=True)
    build.add_argument('--ninja', type=Path, required=True)
    build.add_argument('--slangc', type=Path, required=True)
    build.add_argument('--moltenvk-dir', type=Path, required=True)
    build.add_argument('--openmp-root', type=Path, required=True)
    build.add_argument('--jobs', type=str, default='6', choices=[str(i) for i in range(1, 33)])
    check = sub.add_parser('check')
    check.add_argument('--root', type=Path, required=True)
    check.add_argument('--binary', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'build':
            build_bundle(args)
        else:
            record = check_receipt(args.root, args.binary)
            print(json.dumps({'schema': SCHEMA, 'status': 'verified', 'counts': record['counts']}))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, 'reference build identity: ' + str(error) + '\n')


if __name__ == '__main__':
    main()
