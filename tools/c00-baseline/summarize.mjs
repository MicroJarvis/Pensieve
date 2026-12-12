import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const root = process.argv[2];
assert.ok(root, 'supply the final evidence directory');
const counters = ['upload_bytes', 'readback_bytes', 'submissions', 'waits', 'readback_maps'];
const workloadFields = ['sort_pairs', 'raster_backward_source_writebacks',
    'raster_backward_contributing_layers', 'raster_backward_tile_candidates',
    'raster_backward_tile_survivors'];
const read = (name) => fs.readFileSync(path.join(root, name), 'utf8');
const identity = (name) => read(`${name}.binary.sha256`).split(/\s+/)[0];
const targetIdentity = identity('final');
assert.match(targetIdentity, /^[a-f0-9]{64}$/);

function stats(values) {
    const sorted = [...values].sort((left, right) => left - right);
    if (!sorted.length) return [0, '', '', '', ''];
    const nearestRank = (percent) => sorted[Math.ceil(sorted.length * percent / 100) - 1];
    const mean = sorted.reduce((total, value) => total + value, 0) / sorted.length;
    return [sorted.length, mean.toFixed(3), ...[50, 95, 99].map(nearestRank)];
}

function fields(line) {
    return Object.fromEntries(line.split(' ').slice(1).flatMap((fragment) => {
        const [key, value] = fragment.split('=');
        return value === undefined ? [] : [[key, value]];
    }));
}

function checkStep(name, step, probe, stepStartBytes) {
    const label = `${name} step ${step.step_index}`;
    assert.equal(probe.flags.truncated_submission_detail, undefined, label);
    assert.equal(probe.flags.dropped_passes, '0', label);
    assert.equal(probe.flags.gpu_timestamps, 'true', label);
    assert.equal(probe.counts.passes_without_gpu_timestamp, 0, label);
    assert.match(probe.flags.noise, /^(true|false)$/, label);
    assert.equal(Number(probe.flags.splats), step.splats, label);
    if (step.step_index > 1 && step.splats === 136029) {
        for (const key of workloadFields) assert.ok(Number.isInteger(probe.counts[key]), `${label} ${key}`);
    }
    const submissionRows = probe.detail.filter((row) => 'submissions' in row);
    const passRows = probe.detail.filter((row) => 'pass' in row);
    assert.deepEqual(submissionRows.map((row) => Number(row.submit)),
        Array.from({ length: step.gpu_work.submissions }, (_, index) => index + 1), label);
    assert.deepEqual(passRows.map((row) => Number(row.pass)),
        Array.from({ length: passRows.length }, (_, index) => index + 1), label);
    assert.ok(passRows.length, label);
    for (const row of probe.detail) {
        assert.equal(Number(row.capture), probe.counts.capture_sequence, label);
    }
    for (const row of submissionRows) {
        const names = [...new Set(passRows.filter((pass) => pass.submit === row.submit).map((pass) => pass.stage))].sort();
        assert.equal(row.stages, names.join(',') || 'none', label);
    }
    for (const counter of counters) {
        assert.equal(probe.counts[`step_${counter}`], step.gpu_work[counter], `${label} ${counter}`);
        assert.equal(submissionRows.reduce((sum, row) => sum + Number(row[counter]), 0),
            step.gpu_work[counter], `${label} mapped ${counter}`);
    }
    const passTotals = new Map();
    for (const row of passRows) {
        assert.match(row.gpu_ns, /^\d+$/, `${label} ${row.stage}`);
        if (!passTotals.has(row.stage)) passTotals.set(row.stage, { calls: 0, host: 0, gpu: 0 });
        const total = passTotals.get(row.stage);
        total.calls += 1;
        total.host += Number(row.encode_host_ns);
        total.gpu += Number(row.gpu_ns);
    }
    for (const [stage, total] of passTotals) {
        const summary = probe.stages[stage];
        assert.equal(Number(summary.calls), total.calls, `${label} ${stage} calls`);
        assert.equal(Number(summary.host_ns), total.host, `${label} ${stage} host`);
        assert.ok(Math.abs(Number(summary.gpu_ns) - total.gpu) <= total.calls, `${label} ${stage} GPU`);
    }
    const { ledger_allocated_bytes: allocated, ledger_released_bytes: released,
        ledger_live_bytes_at_end: live, ledger_peak_live_bytes: peak } = probe.counts;
    assert.equal(stepStartBytes + allocated - released, live, label);
    assert.equal(live, step.gpu_work.retained_optimizer_device_bytes, label);
    assert.ok(peak >= Math.max(stepStartBytes, live), label);
    return live;
}

function readRun(name, expectedSteps, diagnosed, expectedSha) {
    assert.equal(read(`${name}.exit`).trim(), '0', name);
    assert.equal(identity(name), expectedSha, name);
    assert.ok(read(`${name}.command`).trim(), name);
    const config = JSON.parse(read(`${name}.config.json`));
    assert.equal(config.quality, 'medium', name);
    const events = read(`${name}.jsonl`).trim().split('\n').map(JSON.parse);
    const steps = events.filter((event) => event.event === 'StepCommitted');
    assert.equal(steps.length, expectedSteps, name);
    assert.equal(events.find((event) => event.event === 'Started')?.mode, 'Gpu', name);
    assert.equal(events.at(-1).event, 'Finished', name);
    const diagnostic = read(`${name}.stderr`);
    const wall = diagnostic.match(/^\s*(\d+\.\d+)\s+real\s/m);
    assert.ok(wall, name);
    const probes = new Map();
    for (const line of diagnostic.split('\n')) {
        if (!line.startsWith('gpu-stage-timing step=') && !line.startsWith('gpu-stage-detail step=')) continue;
        const row = fields(line);
        const index = Number(row.step);
        if (!probes.has(index)) probes.set(index, { flags: {}, counts: {}, detail: [], stages: {} });
        const probe = probes.get(index);
        if (line.startsWith('gpu-stage-detail')) probe.detail.push(row);
        else if ('counter' in row) probe.counts[row.counter] = Number(row.count);
        else if ('stage' in row) probe.stages[row.stage] = row;
        else Object.assign(probe.flags, row);
    }
    assert.equal(probes.size, diagnosed ? expectedSteps : 0, name);
    let startBytes = 0;
    for (const [index, step] of steps.entries()) {
        assert.equal(step.step_index, index + 1, name);
        if (diagnosed) startBytes = checkStep(name, step, probes.get(index + 1), startBytes);
    }
    return { name, events, steps, probes, wall: Number(wall[1]) };
}

function compare(base, candidate) {
    const stepKeys = ['step_index', 'frame_indices', 'epoch', 'cursor', 'splats', 'active_sh', 'resident_fallback_reason'];
    let firstContinuousDifference = '';
    let maximumLossDifference = 0;
    let firstWorkDifference = '';
    let differentWorkSteps = 0;
    let differentTransferSteps = 0;
    const measuredWork = base.probes.size > 0 && candidate.probes.size > 0;
    for (const [index, compared] of candidate.steps.entries()) {
        const step = base.steps[index];
        for (const key of stepKeys) assert.deepEqual(compared[key], step[key], `${candidate.name} ${index + 1} ${key}`);
        if (counters.some((key) => compared.gpu_work[key] !== step.gpu_work[key])) differentTransferSteps += 1;
        const loss = Math.abs(compared.loss - step.loss);
        if (loss && !firstContinuousDifference) firstContinuousDifference = index + 1;
        maximumLossDifference = Math.max(maximumLossDifference, loss);
        if (measuredWork) {
            const before = base.probes.get(index + 1).counts;
            const after = candidate.probes.get(index + 1).counts;
            const differences = workloadFields.filter((key) => before[key] !== after[key]);
            if (differences.length) {
                differentWorkSteps += 1;
                if (!firstWorkDifference) {
                    firstWorkDifference = `${index + 1}:${differences.map((key) => `${key}=${before[key]}→${after[key]}`).join(';')}`;
                }
            }
        }
    }
    const classification = measuredWork && differentWorkSteps === 0 && differentTransferSteps === 0 && !firstContinuousDifference
        ? 'recorded-work-matches' : 'diagnostic-only';
    return [candidate.name, base.name, firstContinuousDifference, maximumLossDifference,
        firstWorkDifference, measuredWork ? differentWorkSteps : 'unavailable', differentTransferSteps, classification];
}

function summarize(run, probes) {
    const classify = (step) => {
        const flags = probes.get(step.step_index).flags;
        if (flags.growth === 'true' || flags.refine_due === 'true') return 'growth';
        return flags.noise === 'true' ? 'noise' : 'ordinary';
    };
    const rows = [
        ['all-training-steps', run.steps.map((step) => step.elapsed_ms)],
        ['hot-window-102-201', run.steps.slice(101, 201).map((step) => step.elapsed_ms)],
    ];
    for (const kind of ['ordinary', 'noise', 'growth']) {
        rows.push([kind, run.steps.filter((step) => classify(step) === kind).map((step) => step.elapsed_ms)]);
    }
    for (const [kind, eventName, key] of [
        ['held-out-eval', 'HeldOutEvaluated', 'eval_elapsed_ms'], ['save', 'ArtifactSaved', 'save_elapsed_ms'],
    ]) {
        rows.push([kind, run.events.filter((event) => event.event === eventName).map((event) => event[key])]);
    }
    return rows.map(([kind, values]) => [run.name, kind, ...stats(values), run.wall]);
}

function table(name, headers, rows) {
    fs.writeFileSync(path.join(root, name), `${[headers, ...rows].map((row) => row.join('\t')).join('\n')}\n`);
}

const comparisons = [];
const statistics = [];
const stages = [];
for (const [name, steps] of [['after-smoke', 4], ['after-48', 48], ['million-normal', 4], ['million-noise', 4]]) {
    const run = readRun(name, steps, true, targetIdentity);
    statistics.push(...summarize(run, run.probes));
}
const million = ['million-normal', 'million-noise'].map((name) => readRun(name, 4, true, targetIdentity));
assert.deepEqual(million[0].steps.map((step) => step.frame_indices), million[1].steps.map((step) => step.frame_indices));
assert.ok(million.every((run, noise) => run.steps.every((step) => step.splats === 1_000_000
    && run.probes.get(step.step_index).flags.noise === String(Boolean(noise)))));

const baseSha = identity('before-off-1');
assert.match(baseSha, /^[a-f0-9]{64}$/);
assert.notEqual(baseSha, targetIdentity);
const beforeRuns = [];
const observedRuns = [];
for (let rep = 1; rep <= 3; rep += 1) {
    const before = readRun(`before-off-${rep}`, 300, false, baseSha);
    const after = readRun(`after-off-${rep}`, 300, false, targetIdentity);
    const observed = readRun(`after-on-${rep}`, 300, true, targetIdentity);
    beforeRuns.push(before);
    observedRuns.push(observed);
    comparisons.push(compare(before, after), compare(after, observed));
    for (const run of [before, after, observed]) statistics.push(...summarize(run, observed.probes));
    const names = new Set([...observed.probes.values()].flatMap((probe) => Object.keys(probe.stages)));
    for (const name of [...names].sort()) {
        const rows = [...observed.probes.values()].flatMap((probe) => probe.stages[name] ?? []);
        stages.push([observed.name, name, ...stats(rows.map((row) => Number(row.host_ns) / 1e6)),
            ...stats(rows.filter((row) => row.gpu_ns !== 'unavailable').map((row) => Number(row.gpu_ns) / 1e6))]);
    }
}
for (let index = 1; index < 3; index += 1) {
    comparisons.push(compare(beforeRuns[0], beforeRuns[index]), compare(observedRuns[0], observedRuns[index]));
}
for (const [name, steps] of [['after-smoke', 4], ['after-48', 48]]) {
    comparisons.push(compare(beforeRuns[0], readRun(name, steps, true, targetIdentity)));
}

table('step-statistics.tsv', ['run', 'kind', 'samples', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'wall_seconds'], statistics);
table('run-comparison.tsv', ['run', 'against', 'first_loss_diff_step', 'max_loss_abs_delta', 'first_work_diff',
    'steps_with_work_diff', 'steps_with_transfer_diff', 'classification'], comparisons);
table('stage-statistics.tsv', ['run', 'stage', 'host_samples', 'host_mean_ms', 'host_p50_ms', 'host_p95_ms', 'host_p99_ms',
    'gpu_samples', 'gpu_mean_ms', 'gpu_p50_ms', 'gpu_p95_ms', 'gpu_p99_ms'], stages);
