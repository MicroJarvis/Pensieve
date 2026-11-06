#!/usr/bin/env python3
"""Join the typed reference AST, config observations and reviewed Rust seams.

This is an evidence index, not a branch-coverage or execution-support claim.
Normal Rust verification checks every recorded span and inventory offline.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
PIN = '9a24f09927944a795e7ba1bd8243a625bf419479'
RUST_SEAMS = {
    'crates/spirula-train/src/initialization.rs': ('opt-in-native-seed', 'fixtures/train-init/seed-splats.json'),
    'crates/spirula-train/src/native_step_schedule.rs': ('opt-in-native-step-schedule', 'fixtures/train-optim/native-step-schedule.json'),
    'crates/spirula-train/src/native_loss_weights.rs': ('default-and-native-configured-loss', 'docs/phase-5/native-default-loss.md'),
    'crates/spirula-train/src/reference_admission.rs': ('new-plan-and-execution-guard', 'fixtures/oracle/config-admission-v1.json'),
    'crates/spirula-train/src/native_batch_policy.rs': ('opt-in-native-batch-sizing', 'docs/phase-5/native-render-batch-policy.md'),
    'crates/spirula-train/src/native_score_map.rs': ('restricted-raw-score-resolution', 'docs/phase-5/native-score-map.md'),
    'crates/spirula-core/src/color_space.rs': ('native-color-transfer-resolution', 'docs/phase-5/native-color-rendering.md'),
    'crates/spirula-train/src/strategy.rs': ('preset-and-macro-expansion', 'fixtures/config/strategy-expansion.json'),
    'crates/spirula-train/src/optimization.rs': ('default-worker-lr-and-loss', 'docs/phase-5/worker-gpu-loss.md'),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stage(record):
    name = record['function']
    if name == 'train_apply_preset': return 'preset-expansion'
    if name == 'train_resolve_macros': return 'macro-expansion'
    if name == 'spirula::train_config_unsupported' or name == 'TrainerSession::check_config': return 'admission'
    if name in ('train_config_from_json', 'train_config_json_pairs', 'set_config_field', 'print_help'): return 'codec-cli-registration'
    if name.startswith('ckpt::'): return 'resume-merge'
    return 'host-behavior'


def declarations(source):
    result = {}
    in_macro = False
    for line_number, line in enumerate(source.splitlines(), 1):
        if line.startswith('#define SS_CONFIG_FIELDS(X)'): in_macro = True; continue
        if in_macro and line and not line.rstrip().endswith('\\') and not line.lstrip().startswith(('//', 'X(')): in_macro = False
        if not in_macro or not line.lstrip().startswith('X('): continue
        body = line[line.index('X(') + 2:]
        args, start, depth, quoted, escaped = [], 0, 0, False, False
        for index, ch in enumerate(body):
            if quoted:
                if escaped: escaped = False
                elif ch == '\\': escaped = True
                elif ch == '"': quoted = False
            elif ch == '"': quoted = True
            elif ch in '({[': depth += 1
            elif ch in ')}]':
                if ch == ')' and depth == 0:
                    args.append(body[start:index].strip()); break
                depth -= 1
            elif ch == ',' and depth == 0:
                args.append(body[start:index].strip()); start = index + 1
        if len(args) != 6: raise ValueError('unparsed config macro row: ' + line)
        name = args[1]
        if name in result: raise ValueError('duplicate macro field')
        result[name] = dict(type_cpp=args[0], default_cpp=args[2], section=json.loads(args[3]),
                           tier=json.loads(args[4]), choices=json.loads(args[5]), line=line_number, text=line.strip())
    if len(result) != 251: raise ValueError('macro declaration count changed')
    return result


def rust_reads(fields):
    records = []
    snapshots = {}
    for relative, (profile, evidence) in RUST_SEAMS.items():
        source = (ROOT / relative).read_text()
        # Reviewed seam files use config/c as TrainConfig in these functions.
        # Stop before their top-level tests; this index is deliberately lexical
        # and does not certify call reachability or downstream GPU execution.
        test_module = re.search(r'\n#\[cfg\(test\)\]\nmod ', source)
        production = source if test_module is None else source[:test_module.start()]
        snapshots[relative] = dict(sha256=sha(source.encode()), production_end=len(production.encode()))
        function = ''
        for number, line in enumerate(production.splitlines(), 1):
            matched = re.search(r'\bfn\s+([a-zA-Z_][a-zA-Z_0-9]*)', line)
            if matched: function = matched[1]
            if line.lstrip().startswith('//'): continue
            for match in re.finditer(r'\b(?:config|c)\s*\.\s*([a-z_][a-z_0-9]*)\b', line):
                field = match[1]
                if field not in fields: continue
                records.append(dict(id=f'rust-{len(records):04}', field=field, path=relative,
                    line=number, function=function, text=line, profile=profile, evidence=evidence))
    return records, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new empty directory')
    args = parser.parse_args()
    capture = json.loads(args.capture.read_bytes())
    if capture['reference_commit'] != PIN: raise ValueError('wrong source pin')
    decl = declarations(capture['sources']['src/config/TrainConfig.h']['text'])
    catalog = json.loads((ROOT / 'fixtures/config/catalog.json').read_bytes())['fields']
    fields = [f['name'] for f in catalog]
    if fields != list(decl) or set(fields) != set(capture['declarations']):
        raise ValueError('macro/AST/catalog inventory mismatch')
    groups_file = ROOT / 'tools/s00-oracle/field-ledger-groups.json'
    groups = json.loads(groups_file.read_bytes())['groups']
    owner = {name: group for group in groups for name in group['fields']}
    if set(owner) != set(fields) or sum(len(g['fields']) for g in groups) != len(fields):
        raise ValueError('missing/duplicate target assignment')
    rust, snapshots = rust_reads(set(fields))
    # Existing oracle proves only the observed cases, never arbitrary branches.
    observations = [json.loads(case['effective_json'], parse_constant=lambda token: {'reference-token': token})
                    for case in json.loads((ROOT / 'fixtures/config/strategy-expansion.json').read_bytes())['cases']]
    quality = {name: json.loads((ROOT / f'fixtures/oracle/seed-config-step-v1/quality/{name}.json').read_bytes())
               for name in ('default', 'low', 'medium', 'high', 'ultra')}
    rows = []
    for spec in catalog:
        field = spec['name']
        references = [r for r in capture['references'] if r['field'] == field]
        by_stage = {name: [r['id'] for r in references if stage(r) == name] for name in
                    ('preset-expansion', 'macro-expansion', 'codec-cli-registration', 'admission', 'resume-merge', 'host-behavior')}
        target = owner[field]
        explicit = [r['id'] for r in rust if r['field'] == field]
        rows.append(dict(field=field, declaration=decl[field], references=by_stage,
            default_json=spec['default_json'], qualities={name: q[field] for name, q in quality.items()},
            observed_preset_cases=[index for index, case in enumerate(observations)
                if field in case],
            rust_source_reads=explicit,
            planned_owner=dict(group=target['id'], slice=target['slice'], target=target['target'], contract=target['contract']),
            audit='source-indexed-runtime-coverage-open' if by_stage['host-behavior'] else
                  'no-direct-host-read-in-profile',
            gap='No claim of complete runtime branch coverage; follow downstream callee/backend and activation cases.'
                if by_stage['host-behavior'] else
                'No typed direct read outside codec/preset/resume/admission in these production translation units; optional builds remain separate.'))
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()): raise ValueError('--out must be empty')
    with (args.out / 'REFERENCE-LICENSE.txt').open('x') as out:
        out.write(capture['license']['text'])
    with (args.out / 'reference-ast.json').open('x') as out:
        json.dump(capture, out, separators=(',', ':'), ensure_ascii=False); out.write('\n')
    ledger = dict(schema='spirula.train-config-field-ledger.v1', version=1, reference_commit=PIN,
        scope='source inventory of admitted headless Vulkan host profile; execution and backend coverage remain open',
        reference_ast_sha256=sha((args.out / 'reference-ast.json').read_bytes()),
        repackager_sha256=sha(Path(__file__).read_bytes()), groups_sha256=sha(groups_file.read_bytes()),
        fields=rows, rust_source_reads=rust, rust_sources=snapshots,
        known_profile_exclusions=['src/app/EvalLpips.cpp (not linked in admitted build)', 'src/app/gui/* (headless build)',
                                  'dynamic macro/string dispatch beyond typed member expressions', 'transitive engine/backend consumers of mapped structs'])
    with (args.out / 'ledger.json').open('x') as out:
        json.dump(ledger, out, indent=2, ensure_ascii=False, allow_nan=False);out.write('\n')
    print(json.dumps({'fields': len(rows), 'reference_reads': len(capture['references']),
                      'rust_source_reads': len(rust), 'raw_bytes': (args.out / 'reference-ast.json').stat().st_size}))


if __name__ == '__main__': main()
