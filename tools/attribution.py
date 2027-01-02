"""Read locked P0-E3-S1 facts. No writes to the candidate or the Cargo cache."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

from check_admission import (POLICY, TARGET, TRAIN_BRUSH as BRUSH, check_lock_names,
                             check_policy, digest, local_inputs)
from check_deps import (GIT, REGISTRY, ROOT, TRAIN_FEATURE, check_manifest, check_packages, key, metadata,
                        read_toml, require)
from check_upstream import LEDGER, check_boundary, check_ledger

TARGETS = (TARGET, "x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc")
MODES = ("normal,build", "normal,build,dev")
RAW = "https://raw.githubusercontent.com/"
SPDX = RAW + "spdx/license-list-data/31ba1a50e5397e00a304dbadc76531740e89ee48/text/"
SOURCES = ROOT / "tools/attribution_sources.jsonl"
REFERENCE_SHA = "3f58a746886f6232b37227476a97accab6d9e1add7865899fa6937021aa9e32b"
BRUSH_REV = GIT["brush"][1]
CANDIDATE = ROOT / "docs/attribution"


def line(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"


def identifier(p):
    return p['name'] + '@' + p['version']


def target_facts(packages):
    facts = {i: {} for i in packages}
    for target in (*TARGETS, TARGET + "/internal-training"):
        platform, _, profile = target.partition("/")
        opt = ["--features", TRAIN_FEATURE] if profile else []
        cmd = ['cargo', 'metadata', '--format-version', '1', '--locked', '--offline',
               '--filter-platform', platform, *opt]
        graph = json.loads(subprocess.check_output(cmd, cwd=ROOT))
        ids = {p['id']: identifier(p) for p in graph['packages']}
        for p in graph['packages']:
            require(key(p) == key(packages[identifier(p)]), f'{target}: metadata source drift')
        for node in graph['resolve']['nodes']:
            facts[ids[node['id']]][target] = {'metadata': sorted(node['features'])}
        counts = []
        for mode in MODES:
            cmd = ['cargo', 'tree', '--workspace', '--locked', '--offline', '--target', platform, *opt,
                   '--edges', mode, '--prefix', 'none', '--format', '{p}|{f}']
            tree = subprocess.check_output(cmd, cwd=ROOT, text=True)
            for row in tree.splitlines():
                if not row:
                    continue
                package, features = row.removesuffix(' (*)').split('|')
                name, version, *_ = package.split()
                i = name + '@' + version.removeprefix('v')
                resolved = facts[i][target]
                group = sorted(features.split(',')) if features else []
                require(set(group) <= set(resolved['metadata']), f'{target} {i}: unknown features')
                groups = resolved.setdefault(mode, [])
                if group not in groups:
                    groups.append(group)
                    groups.sort()
            counts.append(sum(mode in f.get(target, {}) for f in facts.values()))
        print(f'{target} metadata={len(ids)} normal+build={counts[0]} with-dev={counts[1]}')
    # Preserve the three default inventories and store only differences for
    # the fourth resolution. An absent override inherits the macOS facts.
    profile = TARGET + "/internal-training"
    for targets in facts.values():
        if profile in targets and targets[profile] == targets.get(TARGET):
            del targets[profile]
    return facts


def audit_inputs():
    policy = read_toml(POLICY)
    check_policy(policy, 'mock-11', 'internal')
    ledger = read_toml(LEDGER)
    check_ledger(ledger)
    require(ledger['head'] == BRUSH_REV and not ledger['patches'], 'Brush changes need review')
    require(digest((ROOT / 'Cargo.lock').read_bytes()) == policy['lock_sha256'], 'lock drift')
    inputs = ''.join(json.dumps(row) + '\n' for row in sorted(local_inputs(ROOT)))
    require(digest(inputs.encode()) == policy['inputs_sha256'], 'workspace changes need review')
    lock = read_toml(ROOT / 'Cargo.lock')['package']
    check_manifest(read_toml(ROOT / 'Cargo.toml'))
    check_lock_names(lock)
    check_packages(lock, locked=True)
    graph = metadata()
    check_boundary(graph, lock)
    packages = {identifier(p): p for p in graph['packages']}
    # cargo tree abbreviates sources. Refuse ambiguous name+version keys before joining.
    require(len(packages) == len(lock) == 860, 'ambiguous or unreviewed lock identity')
    ids = {p['id']: identifier(p) for p in packages.values()}
    nodes = {ids[n['id']]: n for n in graph['resolve']['nodes']}
    require(nodes.keys() == packages.keys(), 'incomplete resolution')
    return packages, {identifier(p): p for p in lock}, ids, nodes, target_facts(packages)


def legal(path):
    if path.parent.name.lower() in ('licenses', 'licences'):
        return True
    return path.suffix not in ('.a', '.rs', '.sh') and re.search(
        r'licen[cs]e|notice|copying|authors|copyright|patents|credits|third.party|'
        r'^(ofl|ufl|hack-regular)\.txt$', path.name, re.I)


def git_files(root, revision):
    def git(*args):
        return subprocess.check_output(['git', '-C', root, *args])

    require(git('rev-parse', 'HEAD').decode().strip() == revision, f'{root}: Git HEAD drift')
    blobs = {}
    for entry in git('ls-tree', '-rz', revision).split(b'\0')[:-1]:
        info, path = entry.split(b'\t', 1)
        mode, _, oid = info.split()
        blobs[path.decode()] = (mode, oid.decode())
    return blobs


def read_blob(root, blobs, name):
    path = root / name
    mode, expected = blobs[name]
    link = mode == b'120000'
    require(path.is_symlink() == link, f'Git file type drift: {path}')
    data = str(path.readlink()).encode() if link else path.read_bytes()
    oid = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
    require(oid == expected, f'Git blob drift: {path}')
    if link:
        return read_blob(root, blobs, str(path.resolve(strict=True).relative_to(root)))
    return data


def brush_documents(root, blobs):
    def read(name):
        return read_blob(root, blobs, name)

    require(not any(Path(n).name.lower().startswith('notice') for n in blobs),
            'new Brush NOTICE needs review')
    for name in sorted(BRUSH):
        folder = root / 'crates' / name
        actual = {str(p.relative_to(root)) for p in folder.rglob('*') if p.is_file()}
        expected = {n for n in blobs if n.startswith(f'crates/{name}/')}
        require(actual == expected, f'{name}: unreviewed file set')
        for n in actual:
            read(n)
    license_text = read('LICENSE')
    require(digest(license_text) == read_toml(POLICY)['code']['apache_sha256'], 'Brush LICENSE drift')
    credits = read('README.md').decode().split('# Acknowledgements\n', 1)[1].strip()
    sort = read('crates/brush-sort/README.md').decode().splitlines()[0]
    sh = read('crates/brush-render/src/kernels/sh.rs').decode().splitlines()[7:9]
    camera = read('crates/brush-render/src/camera.rs').decode().splitlines()[317:319]
    notice = f"""Pensieve attribution for Brush 1.0.0 (Apache-2.0)
Arthur Brussee and the Brush contributors
https://github.com/ArthurBrussee/brush/tree/{BRUSH_REV}
Default: brush-async, brush-cube, brush-loss, brush-render, brush-scan,
brush-serde, brush-serde-macros, brush-sort
Local synthetic validation adds: brush-dataset, brush-train,
brush-vfs, colmap-reader, lpips, rrfd
The code license does not establish rights to bundled weights.

No separate upstream NOTICE at this revision. Preserve the following credits.
From README.md, Acknowledgements and Disclaimer

{credits}

From crates/brush-sort/README.md
{sort}

From crates/brush-render/src/kernels/sh.rs and camera.rs
{chr(10).join(sh + camera).rstrip()}
"""
    changes = f"""Pensieve integration changes relative to Brush {BRUSH_REV}

No upstream Brush files modified. No maintenance patches (docs/brush-maintenance.toml).
Pensieve uses brush-cube, brush-loss, brush-render and brush-serde with
transitive brush-async, brush-scan, brush-serde-macros and brush-sort.
Cargo.toml pins the upstream wgpu/naga and CubeCL patch branches to their locked
commits. Cargo.lock fixes the transitive Burn main branch. These are dependency
selections in Pensieve. The engine port, adapter and shared-device integration
live in crates/pensieve-engine, crates/pensieve-brush, crates/pensieve-gpu and
apps/studio. The default graph excludes brush-train and lpips. The separate
internal-training feature includes both only for local synthetic validation.
No distribution of the embedded weights is authorized.

Before distributing any future modifications, mark each changed file prominently,
retain applicable copyright, patent, trademark and attribution notices and update
the maintenance record, this statement and any applicable NOTICE.
"""
    return {'Brush-LICENSE': license_text, 'Brush-ATTRIBUTION': notice.encode(),
            'Brush-CHANGES': changes.encode()}


# Additional notices in specific files of these locked archives. Keep source
# headers verbatim, without copying implementations into the license corpus.
HEADERS = {
    'winapi-i686-pc-windows-gnu': {'src/lib.rs': 6},
    'winapi-x86_64-pc-windows-gnu': {'src/lib.rs': 6},
    'buildid': {'src/constparse.rs': 17, 'README.md': None},
    'void': {'README.md': None},
    'zune-inflate': {'src/lib.rs': 11},
}


def registry_files(p, checksum, references):
    root = Path(p['manifest_path']).parent
    archive = root.parents[2] / 'cache' / root.parent.name / (root.name + '.crate')
    require(digest(archive.read_bytes()) == checksum, f'{archive}: registry checksum mismatch')
    found = {}
    headers = HEADERS.get(p['name'], {})
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            if not member.isfile():
                continue
            path = Path(member.name).relative_to(root.name)
            if not (legal(path) or str(path) in ('Cargo.toml', '.cargo_vcs_info.json', p['license_file'])
                    or str(path) in headers or (p['name'] == 'zopfli' and str(path) == 'CONTRIBUTORS')):
                continue
            data = source.extractfile(member).read()
            require((root / path).read_bytes() == data, f'{root}/{path}: extracted file drift')
            length = headers.get(str(path))
            if length:
                found[f'{path}#L1-L{length}'] = b''.join(data.splitlines(keepends=True)[:length])
            else:
                found[str(path)] = data
    manifest = found.pop('Cargo.toml')
    vcs = json.loads(found.pop('.cargo_vcs_info.json', b'{}')).get('git', {})
    rev = vcs.get('sha1')
    repo = (p['repository'] or '').split('github.com/')[-1].split('/')[:2]
    if rev and not vcs.get('dirty'):
        prefix = RAW + '/'.join(repo) + '/' + rev + '/'
        found.update({url: data for url, data in references.items() if url.startswith(prefix)})
    return manifest, found


def evidence(packages, lock):
    raw = SOURCES.read_bytes()
    require(digest(raw) == REFERENCE_SHA, 'pinned supplemental or SPDX texts changed')
    references = {url: text.encode() for url, text in map(json.loads, raw.splitlines())}
    checkouts, records, texts, documents = {}, {}, {}, {}

    def store(data):
        sha = digest(data)
        try:
            texts[sha] = ['utf-8', data.decode()]
        except UnicodeDecodeError:
            texts[sha] = ['cp1252', data.decode('cp1252')]
        return sha

    standards = {url.split('/')[-1][:-4]: {'url': url, 'sha256': store(data)}
                 for url, data in references.items() if url.startswith(SPDX)}
    for i, p in sorted(packages.items()):
        source = p['source']
        path = Path(p['manifest_path'])
        files = {}
        if source == REGISTRY:
            manifest, files = registry_files(p, lock[i]['checksum'], references)
            origin = path.parent.name + '.crate/Cargo.toml'
        elif source:
            rev = source.split('#')[1]
            root = next(folder for folder in path.parents if (folder / '.git').is_dir())
            if root not in checkouts:
                checkouts[root] = git_files(root, rev)
                if rev == BRUSH_REV:
                    documents = brush_documents(root, checkouts[root])
            blobs = checkouts[root]
            origin = str(path.relative_to(root))
            manifest = read_blob(root, blobs, origin)
            read_blob(root, blobs, 'Cargo.toml')  # workspace inheritance
            for name in blobs:
                if ('/' not in name or name.startswith(str(path.parent.relative_to(root)) + '/')) \
                        and legal(Path(name)):
                    files[name] = read_blob(root, blobs, name)
        else:
            origin = str(path.relative_to(ROOT))
            manifest = path.read_bytes()
        license_id = p['license']
        if not license_id and source:
            require(i == 'cfg_block@0.1.1' and b'Apache License, Version 2.0' in files['LICENSE'],
                    f'{i}: unknown license')
            license_id = 'Apache-2.0'
        terms = sorted(set(re.findall(r'[A-Za-z0-9.\-]+', license_id or '')) - {'AND', 'OR', 'WITH'})
        require(set(terms) <= standards.keys(), f'{i}: missing license text')
        records[i] = {'manifest': origin, 'manifest_sha256': digest(manifest),
                      'license': license_id, 'terms': terms,
                      'materials': {name: store(data) for name, data in files.items()}}
    require(documents and all(digest(data) in texts for data in references.values()),
            'missing Brush or unused supplemental evidence')
    return records, standards, texts, documents


# These apply per selected branch of the original expression. No automatic OR choice.
DUTIES = {
    'Apache-2.0': '附完整许可。修改文件显著标明变更。源码保留适用版权、专利、商标与归属，按 §4(d) 展示适用 NOTICE，不授予商标权。',
    'MIT': '在所有副本或实质部分保留版权、授权声明与免责原文。',
    'ISC': '所有副本带版权和许可声明并保留免责声明。',
    'BSD-2-Clause': '源码保留版权、条件和免责，二进制在文档或随附材料重现三者。',
    'BSD-3-Clause': '源码保留版权、条件和免责，二进制随附重现。未经书面许可不得借权利人或贡献者名义背书。',
    'NCSA': '源码与二进制随附材料保留版权、条件和免责。未经许可不得用机构或贡献者名称背书。',
    '0BSD': '无强制署名条件，项目保留许可与免责。',
    'Zlib': '不歪曲原作者身份，修改源码明确标记，源码不得删除或修改原声明。',
    'BSL-1.0': '副本和衍生作品保留版权及含免责的完整声明，纯机器可执行目标代码例外需复核。',
    'MPL-2.0': '覆盖文件及修改以 MPL 分发，保留声明并告知许可取得方式。分发可执行文件须提供对应覆盖源码取得途径并保障源码权利。',
    'LGPL-2.1-or-later': '保留声明、许可及修改日期，审查库源码、可重新链接材料和允许修改及为调试逆向的条件，选版后复核。',
    'GPL-2.0-only': '保留声明与许可，标注修改和日期，整体授权范围及完整对应源码交付或有效书面要约按 §§2–3 专审。',
    'LLVM-exception': '与 Apache-2.0 成对保留，仅对符合条件的嵌入目标代码或 GPLv2 冲突情形审查豁免。',
    'Unicode-3.0': '副本或相关文档保留版权和许可声明，未经许可不得以权利人名义推广。',
    'OFL-1.1': '字体保留版权和许可并沿用 OFL，不得单卖，修改审查保留字体名，禁止未经许可背书。',
    'Ubuntu-font-1.0': '每份字体保留版权及许可并沿用原许可，原版保留名，修改按程度依 §2 改名，限制背书。',
    'CDLA-Permissive-2.0': '共享数据或其修改版须提供本协议全文，另区分计算结果。',
    'CC0-1.0': '核对放弃及后备许可适用性，保留原声明，不推定取得商标或专利。',
    'Unlicense': '核对公有领域声明适用性，项目保留声明和免责。',
}


def obligations(p, record):
    if not p['source']:
        return ['项目发行许可与归属待定，禁止分发']
    actions = ['核对原作者署名并保留适用声明和许可原文，逐文件记录修改，分发待审', *record['terms']]
    if not record['materials']:
        actions.append('缺包专属许可材料，仅有声明与标准文本')
    if p['name'] in BRUSH:
        actions.extend(['Brush-LICENSE', 'Brush-ATTRIBUTION', 'Brush-CHANGES'])
    if p['name'] == 'lpips':
        actions.append('BPK 仅按事项 173 用于本机合成验证构建，权重来源和使用许可待核，禁止外发')
    if p['name'] == 'epaint_default_fonts':
        actions.append('逐字体复核 Hack、DejaVu、Bitstream Vera 保留名及 emoji 字体声明')
    if 'github.com/madsmtm/objc2' in (p['repository'] or ''):
        actions.append('复核 Apple SDK 派生条款和逐包版权')
    if p['name'] in HEADERS:
        actions.append('仅有说明或源码头，缺包专属完整许可，补核适用范围')
    if p['name'] == 'buildid':
        actions.append('另核 src/constparse.rs 的 Apache-2.0 OR MIT 及改编署名')
    if p['name'] == 'wayland-protocols-plasma':
        actions.append('另核嵌套协议声明，按文件复核 MIT-CMU 署名、随附声明、宣传限制及 LGPL 等条款')
    return actions
