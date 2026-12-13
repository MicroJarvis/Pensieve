import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [archive, mode] = process.argv.slice(2);
assert.ok(archive, 'supply the evidence directory');
assert.ok(mode === undefined || mode === 'smoke', 'unknown summary mode');
const read = (name) => readFileSync(join(archive, name), 'utf8');
const sha = createHash('sha256').update(readFileSync(join(archive, 'spirula-c04'))).digest('hex');
const stepRows = [];
const trajectoryRows = [];
const timingRows = [];
const readbackRows = [];

function readRun(policy, enabled, count, repeat, profiled) {
    const name = `${policy}-q1-${enabled}-${count}-${repeat}`;
    assert.equal(read(`${name}.exit`).trim(), '0', name);
    assert.equal(read(`${name}.binary.sha256`).split(/\s+/)[0], sha, name);
    const command = read(`${name}.command`);
    for (const flag of [`SPIRULA_GPU_Q1_CHAIN=${enabled}`, `SPIRULA_GPU_APPEARANCE_VJP=${policy}`,
        `SPIRULA_GPU_STAGE_TIMING=${Number(profiled)}`]) {
        assert.ok(command.includes(flag), `${name} ${flag}`);
    }
    const config = JSON.parse(read(`${name}.config.json`));
    assert.equal(config.quality, 'medium', name);
    const events = read(`${name}.jsonl`).trim().split('\n').map(JSON.parse);
    const commits = events.filter((event) => event.event === 'StepCommitted');
    assert.equal(commits.length, count, name);
    assert.equal(events.at(-1).event, 'Finished', name);
    const diagnostic = read(`${name}.stderr`);
    const wall = diagnostic.match(/^\s*(\d+\.\d+)\s+real\s/m);
    assert.ok(wall, name);
    const stages = new Map();
    const sortPairs = new Map();
    const phases = new Map();
    const maps = new Map();
    for (const line of diagnostic.split('\n')) {
        const index = Number(line.match(/^gpu-stage-(?:timing|detail) step=(\d+) /)?.[1]);
        if (!index) continue;
        const stage = line.match(/^gpu-stage-timing .* stage=(\S+) /)?.[1];
        if (stage) {
            if (!stages.has(index)) stages.set(index, new Set());
            stages.get(index).add(stage);
        }
        const workload = line.match(/ counter=sort_pairs count=(\d+)/);
        if (workload) sortPairs.set(index, Number(workload[1]));
        const flags = line.match(/ noise=(true|false) refine_due=(true|false) growth=(true|false) /);
        if (flags) {
            phases.set(index, flags[2] === 'true' || flags[3] === 'true' ? 'growth'
                : flags[1] === 'true' ? 'mcmc' : 'ordinary');
        }
        const transfer = line.match(/^gpu-stage-detail .* stages=(\S+) .* readback_bytes=(\d+) /);
        if (transfer) {
            if (!maps.has(index)) maps.set(index, []);
            maps.get(index).push([transfer[1], Number(transfer[2])]);
        }
    }
    for (const [index, step] of commits.entries()) {
        assert.equal(step.step_index, index + 1, name);
        const { step_index: number, gpu_work: work } = step;
        const active = Boolean(enabled && index > 0);
        if (profiled) {
            assert.ok(phases.has(number), `${name} step ${number} phase`);
            if (index > 0) assert.ok(sortPairs.has(number), `${name} step ${number} sort`);
            for (const stage of ['appearance_import_loss', 'appearance_export_raster']) {
                assert.equal(stages.get(number)?.has(stage), active, `${name} step ${number} ${stage}`);
            }
            const readbacks = maps.get(number);
            assert.equal(readbacks.reduce((sum, [, bytes]) => sum + bytes, 0),
                work.readback_bytes, `${name} step ${number} readback`);
            const attributed = (stage) => readbacks.filter(([names]) => names.split(',').includes(stage))
                .reduce((sum, [, bytes]) => sum + bytes, 0);
            readbackRows.push([name, number, work.readback_bytes, attributed('appearance_export_raster'),
                attributed('raster_score'), attributed('adam_validate_publication')]);
        }
        stepRows.push([name, number, step.frame_index, step.splats, step.active_sh, step.loss, step.elapsed_ms,
            phases.get(number) ?? '', sortPairs.get(number) ?? '', work.upload_bytes, work.readback_bytes,
            work.submissions, work.waits, work.readback_maps, profiled ? Number(active) : '']);
    }
    return { name, commits, events, phases, sortPairs, wall: Number(wall[1]), profiled };
}

function percentiles(values) {
    values.sort((left, right) => left - right);
    const count = values.length;
    if (!count) return [0, '', '', '', ''];
    return [count, values.reduce((sum, value) => sum + value, 0) / count,
        ...[0.5, 0.95, 0.99].map((percent) => values[Math.ceil(count * percent) - 1])];
}

function compare(policy, count, repeat, profiled, phaseReferences = []) {
    const base = readRun(policy, 0, count, repeat, profiled);
    const next = readRun(policy, 1, count, repeat, profiled);
    let lossStep = '';
    let scheduleStep = '';
    let sortStep = '';
    let maxLossDelta = 0;
    let differentSortSteps = 0;
    const discrete = ['frame_indices', 'epoch', 'cursor', 'splats', 'active_sh', 'resident_fallback_reason'];
    for (const [index, before] of base.commits.entries()) {
        const after = next.commits[index];
        const delta = Math.abs(after.loss - before.loss);
        if (delta && !lossStep) lossStep = index + 1;
        maxLossDelta = Math.max(maxLossDelta, delta);
        if (!scheduleStep && discrete.some((key) => JSON.stringify(before[key]) !== JSON.stringify(after[key]))) {
            scheduleStep = index + 1;
        }
        if (profiled && index > 0 && base.sortPairs.get(index + 1) !== next.sortPairs.get(index + 1)) {
            sortStep ||= index + 1;
            differentSortSteps++;
        }
    }
    const loss = (run) => lossStep ? run.commits[lossStep - 1].loss : '';
    const digest = (run) => run.events.find((event) => event.event === 'ArtifactSaved')?.model_digest;
    trajectoryRows.push([policy, count, repeat, lossStep, loss(base), loss(next), maxLossDelta,
        scheduleStep, sortStep, profiled ? differentSortSteps : '', digest(base), digest(next),
        base.wall, next.wall, 'diagnostic']);
    for (const [index, run] of [base, next].entries()) {
        const phaseReference = phaseReferences[index];
        if (phaseReference && run.commits.every((step, position) => discrete.every((key) =>
            JSON.stringify(step[key]) === JSON.stringify(phaseReference.commits[position][key])))) {
            run.phases = phaseReference.phases;
        }
        for (const group of ['all', 'warm', 'ordinary', 'mcmc', 'growth', 'eval', 'save']) {
            if (!run.phases.size && ['ordinary', 'mcmc', 'growth'].includes(group)) continue;
            const samples = group === 'eval' || group === 'save'
                ? run.events.filter(({ event }) => event === (group === 'eval' ? 'HeldOutEvaluated' : 'ArtifactSaved'))
                    .map((event) => event[`${group}_elapsed_ms`])
                : run.commits.filter((step) => group === 'all' || (group === 'warm' && step.step_index > 1)
                    || run.phases.get(step.step_index) === group).map((step) => step.elapsed_ms);
            assert.ok(samples.every(Number.isFinite), `${run.name} ${group}`);
            timingRows.push([run.name, group, ...percentiles(samples), run.wall]);
        }
    }
    return [base, next];
}

for (const policy of ['save', 'replay']) {
    for (const count of [4, 48]) compare(policy, count, 1, true);
    if (mode !== 'smoke') {
        const profile = compare(policy, 300, 'profile', true);
        for (const repeat of [1, 2, 3]) compare(policy, 300, repeat, false, profile);
    }
}

function table(name, headers, rows) {
    writeFileSync(join(archive, `${name}.tsv`), `${[headers, ...rows].map((row) => row.join('\t')).join('\n')}\n`);
}

table('step-work', ['run', 'step', 'frame', 'splats', 'active_sh', 'loss', 'training_ms', 'phase',
    'sort_pairs', 'upload_bytes', 'readback_bytes', 'submissions', 'waits', 'maps', 'device_chain'], stepRows);
table('trajectory', ['policy', 'steps', 'repeat', 'first_loss_difference', 'base_loss', 'device_loss',
    'max_loss_delta', 'first_schedule_difference', 'first_sort_difference', 'sort_difference_count',
    'base_ply_digest', 'device_ply_digest', 'base_wall_s', 'device_wall_s', 'classification'], trajectoryRows);
table('timing', ['run', 'phase', 'samples', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'wall_s'], timingRows);
table('readback-attribution', ['run', 'step', 'total_bytes', 'device_appearance_vjp_bytes',
    'raster_score_bytes', 'adam_publication_submission_bytes'], readbackRows);
