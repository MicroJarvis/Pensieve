"""Audit C15 raw CLI transcripts, independently of timing summaries."""
import csv
import hashlib
import json
import math
import re
import shlex
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

TRANSFER = ('upload_bytes', 'readback_bytes', 'submissions', 'waits', 'readback_maps')
SCHEDULE = {
    'n4': 4, 'n48': 48, 'n300': 300, 'n201': 201,
    'cache': 18, 'growth': 8, 'relocation': 8, 'reentry': 8,
    'million': 8, 'million-noise': 8, 'million-all': 8, 'legacy': 4,
}
PROBE_ONLY = {'coexistence': 6, 'million-growth': 6}


def fields(line):
    return dict(token.split('=', 1) for token in line.split() if '=' in token)


def write_tsv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summary(values):
    ordered = sorted(values)
    return dict(count=len(values), mean=statistics.mean(values),
                **{f'p{q}': ordered[math.ceil(q * len(values) / 100) - 1] for q in (50, 95, 99)})


def validate_order(root):
    first = [tuple(line.split()[1:]) for line in (root / 'pairs/order.txt').read_text().splitlines()]
    extra = re.findall(r'^\d+\.\d+ (base|candidate) (\S+) [0-9a-f]{64}$',
                       (root / 'extra.log').read_text(), re.MULTILINE)
    expected = []
    for case in SCHEDULE:
        other = 'default' if case.startswith('n') else 'candidate'
        for probe, repeat in [(0, 1), (0, 2), (0, 3), (1, 1)]:
            order = [other, 'base'] if repeat == 2 else ['base', other]
            expected.extend((side, f'{case}-p{probe}-r{repeat}') for side in order)
    expected.extend(('candidate', f'{case}-p1-r1') for case in PROBE_ONLY)
    assert first + extra == expected


def parse_log(log):
    by_step = defaultdict(lambda: dict(parts=[], passes=[], counters={}, stages=set()))
    for line in log.splitlines():
        kind = line.split(' ', 1)[0]
        if kind not in ('train-path', 'train-residency', 'gpu-stage-timing', 'gpu-stage-detail'):
            continue
        row = fields(line)
        bucket = by_step[int(row['step'])]
        assert 'truncated_submission_detail' not in row
        if kind.startswith('train-'):
            assert kind not in bucket
            bucket[kind] = row
        elif kind == 'gpu-stage-detail':
            bucket['passes' if 'pass' in row else 'parts'].append(row)
        elif 'counter' in row:
            assert row['counter'] not in bucket['counters']
            bucket['counters'][row['counter']] = int(row['count'])
        elif 'stage' in row:
            bucket['stages'].add(row['stage'])
        elif 'noise' in row:
            bucket['schedule'] = row
        elif 'host_model_bytes' in row:
            bucket['host'] = row
    return by_step


def audit_step(label, step, data, *, case, probe, candidate, cold, bind, refine, limit):
    i = step['step_index']
    work = step['gpu_work']
    path = data['train-path']
    live = data.get('train-residency', {})
    counters = data['counters']
    parts = data['parts']
    passes = data['passes']
    names = [p['stage'] for p in passes]
    legacy = case == 'legacy'
    assert int(path['capture']) == i and float(path['committed_loss']) == step['loss'], label
    assert math.isfinite(step['loss']) and int(path['peak_bytes']) <= limit, label
    assert int(path['start_bytes']) + int(path['allocated_bytes']) - int(path['released_bytes']) == int(path['end_bytes']), label
    assert sum(int(path[k]) for k in ('optimizer_bytes', 'idle_bytes', 'target_bytes')) == int(path['end_bytes']), label
    assert step['frame_indices'] == [step['frame_index']], label
    assert path['probe'] == str(bool(probe)).lower() and path['dropped_passes'] == '0', label
    assert step['resident_fallback_reason'] is None and path['optimizer_resident'] == 'true', label
    assert work['retained_optimizer_device_bytes'] == int(path['optimizer_bytes']) > 0, label
    if probe:
        assert path['timestamps'] == 'available' and names and parts, label
        assert int(path['probe_submissions']) == 1 and int(path['probe_resolve_ns']) > 0, label
        assert [int(p['submit']) for p in parts] == list(range(1, len(parts) + 1)), label
        assert [int(p['pass']) for p in passes] == list(range(1, len(passes) + 1)), label
        assert all(int(p['capture']) == i for p in parts + passes), label
        assert all(counters[k] == 1 for k in ('probe_submissions', 'probe_waits', 'probe_maps')), label
        assert counters['probe_readback_bytes'] == 16 * len(passes), label
        for key in TRANSFER:
            assert sum(int(p[key]) for p in parts) == work[key] == counters['step_' + key], (label, key)
        for key in ('submit', 'wait', 'map'):
            assert sum(int(p[key + '_host_ns']) for p in parts) == int(path[key + '_ns']), label
        assert all(p['gpu_ns'] != 'unavailable' for p in passes), label
    else:
        assert not parts and not passes and path['probe_submissions'] == '0' and path['timestamps'] == 'probe_disabled', label
    ordinary = case in ('n201', 'million', 'legacy')
    if candidate:
        assert live, label
        assert int(live['noise_rows']) == (0 if ordinary else step['splats']), label
        if probe:
            assert data['host']['host_model_bytes'] == '0', label
            assert data['schedule']['noise'] == str(not ordinary).lower(), label
            assert data['schedule']['growth'] == str(refine).lower(), label
            assert int(live['allocations']) == counters['ledger_allocations'], label
            assert int(live['largest_bytes']) == counters['ledger_largest_allocation_bytes'], label
            assert int(live['noise_rows']) == counters.get('q1_noise_rows', 0), label
            assert int(live['added']) == counters['refinement_added'], label
            assert int(live['relocated']) == counters['refinement_relocated'], label
            assert int(live['dead']) == counters['refinement_dead'], label
            assert int(live['draws']) == counters['sampler_draws_low'] + (counters['sampler_draws_high'] << 32), label
    if legacy:
        assert path['forward'] == path['vjp'] == path['appearance_update'] == 'disabled', label
        assert path['quantization'] == 'gpu', label
    else:
        assert path['forward'] == path['vjp'] == path['quantization'] == path['update'] == 'gpu', label
        assert path['executed'] == 'split' and path['requested'] == 'fused', label
        if cold:
            assert 'appearance_update:gradient_readback' in path['fallback_reason'], label
            assert path['appearance_update'] == 'cpu', label
            if candidate:
                assert live['cpu_appearance'] == 'true' and live['appearance_gradient_readbacks'] == '1', label
        else:
            assert path['appearance_update'] == path['loss'] == 'gpu', label
            assert path['appearance_update_host_ns'] == '0' and path['q1_device_chain'] == 'true', label
            assert path['fallback_reason'] == 'fusion:split_policy', label
            assert work['upload_bytes'] <= 8_000_000, label
            if not refine:
                assert work['readback_bytes'] == (148 if ordinary else 152), label
                assert all(0 < work[k] <= cap for k, cap in zip(TRANSFER[2:], (3, 2, 2))), label
            if candidate:
                assert live['appearance_gradient_readbacks'] == '0' and live['cpu_appearance'] == 'false', label
                assert int(live['pairs']) > 0 and int(live['intersections_bytes']) >= 8 * int(live['pairs']), label
                count = int(live['pairs'])
                state = 32 + 16 * count + 64 * math.ceil(count / 64) + 8 * 123 * 69
                assert int(live['sort_a_bytes']) == int(live['sort_b_bytes']) >= state, label
                assert live['cache'] in ('hit', 'upload', 'evict'), label
                if refine:
                    draws = int(live['added']) + int(live['relocated'])
                    assert work['readback_bytes'] == 160 + 8 * (work['submissions'] - 4) // 2 + 12 * draws, label
                    assert work['submissions'] == work['waits'] == work['readback_maps'], label
                if not bind and not refine:
                    assert work['pipeline_misses'] == work['pipeline_build_ns'] == 0, label
                    if case in ('n4', 'n48', 'n201', 'million', 'million-noise', 'million-all', 'n300'):
                        assert int(live['largest_bytes']) == int(live['allocations']) == int(path['allocated_bytes']) == 0, label
                    expected = (0 if live['cache'] == 'hit' else 1_603_668) + (1488 if ordinary else 1576)
                    assert work['upload_bytes'] == expected, (label, work['upload_bytes'], expected)
                if live['cache'] == 'hit':
                    assert work['upload_bytes'] < 4096, label
            if probe:
                assert not counters.get('appearance_gradient_readback'), label
                assert not counters.get('cpu_appearance_forward') and not counters.get('cpu_appearance_backward'), label
                assert 'cpu_appearance_update' not in data['stages'], label
                chain = ['raster_forward', 'appearance_forward', 'rgb_loss', 'appearance_backward', 'appearance_update']
                assert all(names.count(name) >= 1 for name in chain), label
                assert [names.index(s) for s in chain] == sorted(names.index(s) for s in chain), label
                assert {'level1_codec', 'adam_update_color', 'adam_update_geometry_publish'} <= set(names), label
                packets = [int(p['readback_bytes']) for p in parts]
                assert packets[:2] == [28, 120 if ordinary else 124], label
                if candidate:
                    assert int(live['pairs']) == counters['sort_pairs'], label
                    assert counters['projection_packed_rows'] == 69, label
                    assert counters['projection_span_words'] == 35 * (step['splats'] - int(live['added'])), label
                    for key, field in [('sort_input', 'intersections'), ('sort_a', 'sort_a'), ('sort_b', 'sort_b')]:
                        assert 4 * counters[key + '_capacity_words'] == int(live[field + '_bytes']), label
                    assert ('target_rgb8_cache_hit' in data['stages']) == (live['cache'] == 'hit'), label
                    assert (counters.get('target_rgb8_evictions', 0) == 1) == (live['cache'] == 'evict'), label
                    if refine:
                        assert 'weighted_sample' in names and 'refinement_split' in names, label
                        assert packets[2] == packets[-1] == 4, label
                        assert all(v == 8 for v in packets[3:-1:2]), label
                        assert sum(packets[4:-1:2]) == 12 * (int(live['added']) + int(live['relocated'])), label
                        coexist = 4 * sum(counters['refinement_' + k + '_words'] for k in ('active', 'new', 'scratch'))
                        assert coexist <= limit, label
                        assert coexist <= 4 * counters['growth_rebind_peak_words'] <= limit, label
                        assert 0 < 4 * counters['growth_draw_peak_words'] <= limit, label
                        assert 0 < 4 * counters['growth_migration_peak_words'] <= limit, label
                        assert (counters['growth_migration_words'] > 0) == (int(live['added']) > 0), label
                        if int(live['relocated']):
                            assert counters['relocation_seed'] == 2 * (i-1) and 'refinement_relocate' in names, label
                        if int(live['added']):
                            assert counters['append_seed'] == 2 * (i-1) + 1 and 'refinement_resize' in names, label
                            assert counters['oversize_seed'] == counters['append_seed'] + 0x5bf03635, label
    return dict(**{k: step[k] for k in ('frame_index', 'epoch', 'cursor', 'loss', 'splats', 'active_sh', 'elapsed_ms')},
                **work, **{'path_' + k: v for k, v in path.items() if k != 'step'},
                **{k: v for k, v in live.items() if k != 'step'},
                **{k: v for k, v in data.get('host', {}).items() if k != 'step'},
                model_transfer='cold_bridge' if cold else 'device_chain_inferred' if not legacy else 'control',
                measured_passes=','.join(names),
                measured_packets=','.join(p['readback_bytes'] for p in parts),
                probe_bytes=counters.get('probe_readback_bytes', 0),
                clear_calls=counters.get('training_clear_calls', ''),
                clear_bytes=counters.get('training_clear_bytes', ''),
                gpu_ns=sum(float(p['gpu_ns']) for p in passes) if passes else '',
                encode_ns=sum(int(p['encode_host_ns']) for p in passes) if passes else '',
                measured_pairs=counters.get('sort_pairs', ''),
                layers=counters.get('raster_backward_contributing_layers', ''),
                **{k: v for k, v in counters.items() if k.endswith(('_seed', '_words'))})


def read_run(root, case, side, probe, repeat, digest, steps):
    name = f'{case}-p{probe}-r{repeat}'
    prefix = root / name

    def text(suffix):
        return prefix.with_suffix('.' + suffix).read_text()

    assert text('binary.sha256').split()[0] == digest
    cfg = json.loads(text('config.json'))
    assert cfg['quality'] == 'medium' and cfg['max_steps'] == 30000
    if case == 'legacy':
        assert not cfg['use_ppisp'] and not cfg['use_bilateral_grid']
    else:
        assert cfg.get('use_ppisp', True) and cfg.get('use_bilateral_grid', True)
    if case in ('n201', 'million', 'legacy'):
        assert cfg['refine_every'] == cfg['noise_lr'] == cfg['noise_lr_final'] == 0
    else:
        assert 'noise_lr' not in cfg and 'noise_lr_final' not in cfg
    env = json.loads(text('env.json'))
    assert {k: v for k, v in env.items() if k.startswith(('SPIRULA_', 'WGPU_'))} == dict(
        SPIRULA_GPU_STAGE_TIMING=str(probe), SPIRULA_REQUIRE_RENDER_GPU='1', WGPU_BACKEND='metal')
    events = list(map(json.loads, text('jsonl').splitlines()))
    terminal = events[-1]
    failed = terminal['event'] == 'Failed'
    required_failure = case == 'coexistence' or (case in ('million-noise', 'million-all') and side == 'base')
    assert failed == required_failure and (int(text('exit')) != 0) == failed, (prefix, terminal)
    if failed:
        assert terminal['code'] == 'SP-GPU-004', terminal
        assert not any(row['event'] == 'ArtifactSaved' for row in events)
    else:
        assert terminal['event'] == 'Finished' and terminal['steps_committed'] == steps
    start, = [row for row in events if row['event'] == 'Started']
    setup, = [row for row in events if row['event'] == 'SetupAdmitted']
    limit = (8192 if case == 'million-growth' else 4096) << 20
    assert setup['allowed_device_bytes'] == limit == setup['allowed_host_bytes']
    assert setup['level1_packed_retained_bytes'] > 0 and setup['setup_peak_bytes'] <= limit
    assert start['mode'] == 'Gpu' and start['max_steps'] == steps
    assert start['proj_bwd_optim_requested'] == 'fused'
    assert start['proj_bwd_optim_executed'] == 'explicit-split-projection-bwd-optim'
    command = shlex.split(text('command'))
    args = command[command.index('train') + 1:]
    flags = dict(zip(args[::2], args[1::2], strict=True))
    assert flags['--seed'] == '42' and int(flags['--steps']) == steps
    assert int(flags['--memory-budget-mib']) == limit >> 20
    assert Path(flags['--config']).name == name + '.config.json'
    assert Path(flags['--dataset']).name == ('six' if case == 'cache' else 'tandt-truck')
    interval = case in ('n4', 'n48', 'n201', 'n300', 'growth', 'million', 'million-noise')
    assert flags['--eval-mode'] == ('interval' if interval else 'all')
    if interval:
        assert flags['--eval-interval'] == '8'
    commits = [e for e in events if e['event'] == 'StepCommitted']
    count = terminal['after_steps'] if failed else steps
    assert [s['step_index'] for s in commits] == list(range(1, count+1)) and count, prefix
    if failed:
        assert count == (1 if case == 'million-all' else 2), prefix
        if case == 'coexistence':
            assert 'resident refined slots' in terminal['message'], prefix
    saves = {e['steps_committed']: e for e in events if e['event'] == 'ArtifactSaved'}
    assert len(saves) == sum(e['event'] == 'ArtifactSaved' for e in events)
    committed = 0
    for event in events:
        if event['event'] == 'StepCommitted':
            committed += 1
        if event['event'] in ('ArtifactSaved', 'HeldOutEvaluated'):
            assert event['steps_committed'] == committed
    evaluations = [e for e in events if e['event'] == 'HeldOutEvaluated']
    if not failed:
        assert sorted(saves) == ([4, 8] if case == 'reentry' else [steps]), prefix
        assert len(evaluations) == int(interval), prefix
    for evaluation in evaluations:
        assert evaluation['num_eval_images'] == 32
        assert [r['frame_index'] for r in evaluation['per_view']] == list(range(0, 251, 8))
        assert all((r['width'], r['height']) == (979, 546) for r in evaluation['per_view'])
        assert all(math.isfinite(evaluation[k]) for k in ('avg_psnr', 'avg_ssim', 'avg_l1'))
        assert evaluation['model_digest'] == saves[steps]['model_digest']
        assert evaluation['prepared_digest'] == start['prepared_digest']
    log = text('stderr')
    info = parse_log(log)
    assert sorted(info) == list(range(1, count+1)), prefix
    rows = []
    tags = dict(case=case, side=side, probe=probe, repeat=repeat)
    previous = 1_000_000 if 'million' in case or case in ('legacy', 'coexistence') else 136029
    targets = []
    for i, step in enumerate(commits, 1):
        cold = i == 1 or i-1 in saves
        bind = i == 2 or i-2 in saves
        refine = case in ('growth', 'relocation', 'million-growth') and i in (3, 5, 7)
        kind = 'ordinary' if case in ('n201', 'million', 'legacy') else 'noise'
        if cold:
            kind = 'cold' if i == 1 else 'reentry'
        elif bind:
            kind = 'bind'
        elif refine:
            kind = 'relocation' if case == 'relocation' else 'growth'
        label = (case, side, probe, repeat, i)
        measurement = audit_step(label, step, info[i], case=case, probe=probe,
                                 candidate=side == 'candidate', cold=cold, bind=bind,
                                 refine=refine, limit=limit)
        if kind == 'growth':
            assert step['splats'] > previous, label
        else:
            assert step['splats'] == previous, label
        if side == 'candidate':
            if probe:
                assert int(measurement['host_optimizer_bytes']) == 12 * setup['allocated_capacity'] + 512, label
            assert previous + int(measurement['added']) == step['splats'], label
            if case == 'cache' and not cold:
                # The six-view fixture has equal extents and four physical RGB8 slots.
                assert int(measurement['path_target_bytes']) == 4 * 1_603_668, label
                frame = step['frame_index']
                if frame in targets:
                    targets.remove(frame)
                    expected_cache = 'hit'
                elif len(targets) == 4:
                    targets.pop(0)
                    expected_cache = 'evict'
                else:
                    expected_cache = 'upload'
                targets.append(frame)
                assert measurement['cache'] == expected_cache, label
            if kind == 'relocation':
                assert int(measurement['relocated']) == 13602, label
            if kind == 'growth':
                expected = [5000, 5025] if case == 'million-growth' else [6801, 7141, 7498]
                assert int(measurement['added']) == expected[(i - 3) // 2], label
            if not refine:
                assert int(measurement['added']) == int(measurement['relocated']) == 0, label
        rows.append(dict(**tags, step=i, kind=kind, save=int(i in saves), **measurement))
        previous = step['splats']
    wall = 1000 * float(re.search(r'([0-9.]+) real\s+', log)[1])
    for key in ('output_dir_name', 'output_dir_prefix'):
        cfg.pop(key)
    summary_row = dict(**tags, input=start['prepared_digest'], steps=count, wall_ms=wall,
                       config=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                       plan=start['plan_digest'], binary=digest,
                       status=terminal['event'], message=terminal.get('message', ''),
                       psnr=evaluations[0]['avg_psnr'] if evaluations else '',
                       ssim=evaluations[0]['avg_ssim'] if evaluations else '')
    samples = [('wall' if not failed else 'failure_wall', wall)]
    samples.extend(('save', e['save_elapsed_ms']) for e in saves.values())
    samples.extend(('eval', e['eval_elapsed_ms']) for e in evaluations)
    for row in rows:
        kind = row['kind']
        if row['save'] and kind in ('ordinary', 'noise'):
            kind += '_with_save'
        samples.append((kind, row['elapsed_ms']))
        if case == 'cache' and side == 'candidate' and not row['save']:
            samples.append(('cache_' + row['cache'], row['elapsed_ms']))
        if row['step'] in range(102, 202):
            samples.append(('102-201', row['elapsed_ms']))
    return rows, summary_row, samples


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    root = Path(sys.argv[1])
    validate_order(root)
    digests = {side: hashlib.sha256((root / side).read_bytes()).hexdigest()
               for side in ('base', 'candidate')}
    assert digests['base'] == '227b2ae9f34754ecc8cdca436bae4cf8f6557961176fb712394eefddf0fc511d'
    steps, runs, differences = [], [], []
    samples = defaultdict(list)
    for case, length in {**SCHEDULE, **PROBE_ONLY}.items():
        extra = case not in ('n4', 'n48', 'n300', 'n201')
        sides = ['candidate'] if case in PROBE_ONLY else ['base', 'candidate']
        for probe, rep in ([(1, 1)] if case in PROBE_ONLY else [(0, 1), (0, 2), (0, 3), (1, 1)]):
            paired = {}
            for side in sides:
                folder = root / 'extra' / side if extra else root / 'pairs' / ('base' if side == 'base' else 'default')
                rows, run, durations = read_run(folder, case, side, probe, rep, digests[side], length)
                steps.extend(rows)
                runs.append(run)
                paired[side] = rows
                if not probe:
                    for group, ms in durations:
                        samples[case, side, group].append(ms)
            if 'base' in paired:
                assert runs[-2]['input'] == runs[-1]['input'] and runs[-2]['config'] == runs[-1]['config']
                pairs = list(zip(paired['base'], paired['candidate']))
                def first(keys):
                    return next((a['step'] for a, b in pairs if any(a[k] != b[k] for k in keys)), '')
                assert not first(('frame_index', 'epoch', 'cursor', 'active_sh', 'splats'))
                differences.append(dict(case=case, probe=probe, repeat=rep, paired_steps=len(pairs),
                                        first_loss=first(('loss',)), max_abs_loss=max(abs(a['loss']-b['loss']) for a, b in pairs),
                                        first_work=first(('measured_pairs', 'layers')) if probe else 'unavailable'))
    for probe in (0, 1):
        current = [r for r in steps if r['probe'] == probe and r['side'] == 'candidate']
        for case, group in [('n201', 'ordinary'), ('million', 'ordinary'), ('n300', 'noise'),
                            ('million-noise', 'noise'), ('growth', 'growth'), ('relocation', 'relocation'),
                            ('reentry', 'reentry'), ('reentry', 'noise')]:
            assert any(r['case'] == case and r['kind'] == group and not r['save'] for r in current)
        cache = Counter(r['cache'] for r in current if r['case'] == 'cache' and not r['save'])
        assert cache['hit'] and cache['evict'], cache
        print('probe', probe, 'cache', cache, 'groups', Counter(r['kind'] for r in current))
    # Floating-point trajectories can diverge. Sampling and work admission must
    # still give the same frame, cursor, RNG position and row count each run.
    for case in SCHEDULE:
        expected = None
        for probe, rep in [(0, 1), (0, 2), (0, 3), (1, 1)]:
            stream = [(r['frame_index'], r['cursor'], r['epoch'], r['draws'], r['splats'])
                      for r in steps if r['case'] == case and r['side'] == 'candidate'
                      and r['probe'] == probe and r['repeat'] == rep]
            assert len(stream) == SCHEDULE[case], case
            if expected is None:
                expected = stream
            assert stream == expected, case
    write_tsv(root / 'steps.tsv', steps)
    write_tsv(root / 'runs.tsv', runs)
    write_tsv(root / 'differences.tsv', differences)
    write_tsv(root / 'stats.tsv', [dict(case=case, side=side, group=group, **summary(ms))
                                  for (case, side, group), ms in samples.items()])
    print(len(runs), 'processes', len(steps), 'committed steps checked')


if __name__ == '__main__':
    main()
