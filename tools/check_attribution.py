#!/usr/bin/env python3
"""Read-only attribution audit. --release also requires distribution clearance."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from attribution import (BRUSH, CANDIDATE, DUTIES, REGISTRY, audit_inputs, digest, evidence,
                         line, obligations, require)


def read_rows(path, key):
    result = {}
    for number, raw in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        row = json.loads(raw)
        label = f'{path.name}:{number}'
        require(raw == line(row).encode(), f'{label}: noncanonical or duplicate fields')
        require(row[key] not in result, f'{label}: duplicate {row[key]}')
        result[row[key]] = row
    return result


def coverage(name, rows, expected):
    missing = sorted(expected.keys() - rows.keys())
    extra = sorted(rows.keys() - expected.keys())
    require(not missing and not extra, f'{name}: missing {missing}, unexpected {extra}')
    require(list(rows) == sorted(rows), f'{name}: order changed')


def compare(label, row, fields):
    for field, value in fields.items():
        require(field in row and row[field] == value, f'{label}: missing or changed {field}')
    require(row.keys() == fields.keys(), f'{label}: unexpected fields {row.keys() - fields.keys()}')


def verify(candidate):
    names = {'Brush-LICENSE', 'Brush-ATTRIBUTION', 'Brush-CHANGES', 'packages.jsonl',
             'terms.jsonl', 'texts.jsonl'}
    for name in sorted(names):
        path = candidate / name
        require(path.is_file() and not path.is_symlink(), f'missing or invalid {name}')
    require({p.name for p in candidate.iterdir()} == names, 'unexpected candidate files')
    packages = read_rows(candidate / 'packages.jsonl', 'id')
    terms = read_rows(candidate / 'terms.jsonl', 'id')
    texts = read_rows(candidate / 'texts.jsonl', 'sha256')
    coverage('license terms', terms, DUTIES)
    for sha, row in texts.items():
        require(row['encoding'] in ('utf-8', 'cp1252') and
                digest(row['text'].encode(row['encoding'])) == sha, f'license text changed: {sha}')
    for label, term in terms.items():
        require(term['sha256'] in texts, f'{label}: missing standard license text')
    for i, row in packages.items():
        for path, sha in row['materials'].items():
            require(sha in texts, f'{i}: missing license text {path} ({sha})')

    # Independent of the exporter and its output layout. Use lock identity, Cargo's
    # resolved package ids and the reviewed source blobs as the authorities.
    cargo, lock, ids, nodes, targets = audit_inputs()
    coverage('packages', packages, lock)
    for i, row in packages.items():
        p, node = cargo[i], nodes[i]
        for field in ('name', 'version', 'authors', 'repository', 'license_file'):
            require(row.get(field) == p[field], f'{i}: changed {field}')
        for field, expected in [('source', lock[i].get('source', 'workspace')),
                                ('checksum', lock[i].get('checksum')), ('cargo_license', p['license']),
                                ('features', sorted(node['features'])), ('targets', targets[i]),
                                ('dependencies', sorted(ids[d] for d in node['dependencies']))]:
            require(field in row and row[field] == expected, f'{i}: missing or changed {field}')
    records, standards, originals, documents = evidence(cargo, lock)
    for name, data in documents.items():
        require((candidate / name).read_bytes() == data, f'{name}: incomplete or changed')
    coverage('license texts', texts, originals)
    for sha, (encoding, text) in originals.items():
        compare(sha, texts[sha], {'sha256': sha, 'encoding': encoding, 'text': text})
    coverage('standard licenses', terms, standards)
    for label, ref in standards.items():
        compare(label, terms[label], {'id': label, 'obligation': DUTIES[label], **ref})
    base = {'id', 'name', 'version', 'authors', 'repository', 'license_file', 'source',
            'checksum', 'cargo_license', 'features', 'targets', 'dependencies'}
    gaps = []
    for i, row in packages.items():
        require(base <= row.keys(), f'{i}: missing {base - row.keys()}')
        expected = records[i]
        compare(i, {k: v for k, v in row.items() if k not in base},
                {**expected, 'obligations': obligations(cargo[i], expected)})
        if row['source'] != 'workspace':
            require(row['terms'] and set(row['terms']) <= terms.keys(), f'{i}: unresolved license')
            if not row['materials']:
                gaps.append(i)
        if row['name'] in BRUSH:
            require(row['materials']['LICENSE'] == digest(documents['Brush-LICENSE']),
                    f'{i}: Brush license link changed')
    registry = sum(p['source'] == REGISTRY for p in packages.values())
    git = sum(p['source'].startswith('git+') for p in packages.values())
    print(f'OK: {len(packages)} packages individually matched ({registry} registry, {git} git, '
          f'{len(packages)-registry-git} workspace), {len(terms)} terms, {len(texts)} texts.')
    print('BLOCKED: no package-specific materials:', ', '.join(gaps))
    print('BLOCKED: review authors, notices, license choices, SDK, fonts, payloads and project terms.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=CANDIDATE)
    parser.add_argument('--release', action='store_true')
    args = parser.parse_args()
    verify(args.candidate)
    # audit_inputs requires S4 bundle=false. This story cannot authorize a release.
    require(not args.release, 'S4 internal only (bundle=false), distribution evidence incomplete')


if __name__ == '__main__':
    try:
        main()
    except (AttributeError, KeyError, TypeError, ValueError, OSError, tarfile.TarError,
            subprocess.CalledProcessError) as error:
        sys.exit(f'attribution denied: {error}')
