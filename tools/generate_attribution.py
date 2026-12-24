#!/usr/bin/env python3
"""Export an offline review candidate to a NEW directory. Never edit a reviewed inventory."""
import argparse
from pathlib import Path

from attribution import DUTIES, audit_inputs, evidence, line, obligations


def generate(output):
    packages, lock, ids, nodes, targets = audit_inputs()
    records, standards, texts, documents = evidence(packages, lock)
    output.mkdir(parents=True, exist_ok=False)
    for name, data in documents.items():
        (output / name).write_bytes(data)
    with (output / 'terms.jsonl').open('x', encoding='utf-8') as out:
        for term in sorted(standards):
            out.write(line({'id': term, 'obligation': DUTIES[term], **standards[term]}))
    with (output / 'texts.jsonl').open('x', encoding='utf-8') as out:
        for sha in sorted(texts):
            encoding, text = texts[sha]
            out.write(line({'sha256': sha, 'encoding': encoding, 'text': text}))
    with (output / 'packages.jsonl').open('x', encoding='utf-8') as out:
        for i, p in sorted(packages.items()):
            out.write(line({
                'id': i, 'name': p['name'], 'version': p['version'],
                'source': p['source'] or 'workspace', 'checksum': lock[i].get('checksum'),
                'authors': p['authors'], 'repository': p['repository'],
                'cargo_license': p['license'], 'license_file': p['license_file'],
                'features': sorted(nodes[i]['features']), 'targets': targets[i],
                'dependencies': sorted(ids[d] for d in nodes[i]['dependencies']),
                'obligations': obligations(p, records[i]), **records[i],
            }))
    print(f'Exported {len(packages)} packages and {len(texts)} texts for review only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    generate(parser.parse_args().output)
