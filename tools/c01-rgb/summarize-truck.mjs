import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
const root = process.argv[2];
assert.ok(root, 'supply the evidence directory');
const includeSaveSmoke = process.argv[3] === '--include-save-smoke';
assert.ok(process.argv.length === 3 || (process.argv.length === 4 && includeSaveSmoke), 'unknown option');
const read = (name) => fs.readFileSync(path.join(root, name), 'utf8');
const identity = (name) => read(`${name}.binary.sha256`).split(/\s+/)[0];
const candidate = identity('candidate');
const baseline = identity('paired-before/before-off-1');
assert.notEqual(candidate, baseline);

function readRun(name, steps, sha) {
    assert.equal(read(`${name}.exit`).trim(), '0', name);
    assert.equal(identity(name), sha, name);
    const events = read(`${name}.jsonl`).trim().split('\n').map(JSON.parse);
    const committed = events.filter((event) => event.event === 'StepCommitted');
    const evals = events.filter((event) => event.event === 'HeldOutEvaluated');
    const saves = events.filter((event) => event.event === 'ArtifactSaved');
    assert.equal(committed.length, steps, name);
    const started = events.find((event) => event.event === 'Started');
    assert.equal(started.mode, 'Gpu', name);
    assert.match(started.prepared_digest, /^[a-f0-9]{64}$/, name);
    assert.equal(events.at(-1).event, 'Finished', name);
    assert.equal(evals.length, 1, name);
    assert.equal(evals[0].num_eval_images, 32, name);
    assert.equal(saves.length, 1, name);
    assert.equal(saves[0].model_digest, evals[0].model_digest, name);
    const wall = read(`${name}.stderr`).match(/^\s*(\d+\.\d+)\s+real\s/m);
    assert.ok(wall, name);
    return { name, started, committed, evals, saves, wall: Number(wall[1]) };
}

function stats(values) {
    const samples = [...values].sort((left, right) => left - right);
    const mean = samples.reduce((total, value) => total + value, 0) / samples.length;
    return [samples.length, mean.toFixed(3), ...[50, 95, 99].map((percent) => samples[Math.ceil(samples.length * percent / 100) - 1])];
}

function compare(base, changed) {
    assert.equal(changed.started.prepared_digest, base.started.prepared_digest, changed.name);
    const split = (run) => run.evals[0].per_view.map(({ frame_id, width, height }) => [frame_id, width, height]);
    assert.deepEqual(split(changed), split(base), changed.name);
    let firstLossDifference = null;
    let largestLossDifference = 0;
    let workCounterDifferences = 0;
    for (const [index, step] of changed.committed.entries()) {
        const old = base.committed[index];
        for (const field of ['step_index', 'frame_indices', 'epoch', 'cursor', 'splats', 'active_sh', 'resident_fallback_reason']) {
            assert.deepEqual(step[field], old[field], `${changed.name} step ${index + 1} ${field}`);
        }
        const delta = Math.abs(step.loss - old.loss);
        if (delta > 0) firstLossDifference ??= index + 1;
        largestLossDifference = Math.max(largestLossDifference, delta);
        if (['upload_bytes', 'readback_bytes', 'submissions', 'waits', 'readback_maps']
            .some((field) => step.gpu_work[field] !== old.gpu_work[field])) workCounterDifferences += 1;
    }
    return [changed.name, base.name, changed.committed.length, firstLossDifference ?? '',
        largestLossDifference, workCounterDifferences, 'diagnostic-only'];
}

function table(name, headers, rows) {
    fs.writeFileSync(path.join(root, name), `${[headers, ...rows].map((row) => row.join('\t')).join('\n')}\n`);
}

const summaries = [];
const differences = [];
let initial;
for (let repeat = 1; repeat <= 3; repeat++) {
    const base = readRun(`paired-before/before-off-${repeat}`, 300, baseline);
    const next = readRun(`paired-after/after-off-${repeat}`, 300, candidate);
    initial ??= base;
    differences.push(compare(base, next));
    if (repeat > 1) differences.push(compare(initial, base));
    for (const run of [base, next]) {
        summaries.push([run.name,
            ...stats(run.committed.slice(101, 201).map((event) => event.elapsed_ms)),
            ...stats(run.committed.map((event) => event.elapsed_ms)),
            run.evals[0].eval_elapsed_ms, run.saves[0].save_elapsed_ms, run.wall]);
    }
}
const smokeRuns = [];
for (const directory of includeSaveSmoke ? ['smoke', 'smoke-save'] : ['smoke']) {
    for (const [name, steps] of [['after-smoke', 4], ['after-48', 48]]) {
        const run = readRun(`${directory}/${name}`, steps, candidate);
        differences.push(compare(initial, run));
        smokeRuns.push([run.name, ...stats(run.committed.map((event) => event.elapsed_ms)),
            run.evals[0].eval_elapsed_ms, run.saves[0].save_elapsed_ms, run.wall]);
    }
}
table('truck-timing.tsv',
    ['run', 'hot_samples', 'hot_mean_ms', 'hot_p50_ms', 'hot_p95_ms', 'hot_p99_ms',
        'steps', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'eval_ms', 'save_ms', 'wall_s'], summaries);
table('truck-trajectory.tsv',
    ['run', 'against', 'sample_count', 'first_loss_diff_step', 'max_abs_loss_diff',
        'steps_with_api_counter_diff', 'classification'], differences);
if (includeSaveSmoke) {
    table('truck-smoke.tsv',
        ['run', 'steps', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'eval_ms', 'save_ms', 'wall_s'],
        smokeRuns);
}
