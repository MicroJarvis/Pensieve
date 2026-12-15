"""Audit paired C13 or --c14 runs and report divergent independent trajectories."""
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

if not __debug__:
    raise RuntimeError('assertions required')
root = Path(sys.argv[1])
c14 = sys.argv[2:] == ['--c14']
recipes = ['base', 'default'] if c14 else ['base', 'default', 'device', 'replay']
transfer = ['upload_bytes', 'readback_bytes', 'submissions', 'waits', 'readback_maps']
work = ['sort_pairs','sort_subgroup_pairs','raster_backward_tile_candidates',
        'raster_backward_tile_survivors','raster_backward_source_writebacks',
        'raster_backward_contributing_layers']
digest = '4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7'
order = []
lengths = (4, 48, 300, 201) if c14 else (4, 48, 300)
for count in lengths:
    for rep in (1,2,3):
        for recipe in (recipes[::-1] if rep==2 else recipes):
            order.append([recipe,f'n{count}-p0-r{rep}'])
    order.extend([[recipe,f'n{count}-p1-r1'] for recipe in recipes])
observed = [line.split()[1:] for line in (root/'order.txt').read_text().splitlines()]
assert observed == order, 'missing or reordered launches'


def fields(line):
    return dict(part.split('=',1) for part in line.split() if '=' in part)


def stats(values):
    if not values:
        return [0,'NA','NA','NA','NA']
    values=sorted(values)
    return [len(values),statistics.mean(values),*[values[math.ceil(q*len(values))-1] for q in (.5,.95,.99)]]


def audit_appearance(label, path, step, ordinary, previous_end, detail, counters):
    recipe, _, index = label
    hot = index > 1
    device = hot and recipe == 'default'
    work = step['gpu_work']
    score = 'gpu'
    if ordinary:
        score = 'gpu_fused' if hot else 'unobserved'
    assert path['score'] == score, label
    assert path['appearance_update'] == ('gpu' if device else 'cpu'), label
    assert path['requested'] == 'fused' and path['fusion_reason'] == 'split_policy', label
    reasons = {'fusion:split_policy'}
    if not hot:
        reasons.update(['chain:q1_cold_or_staged', 'loss:host_bridge'])
    if not device:
        reasons.add('appearance_update:gradient_readback')
    assert set(path['fallback_reason'].split(',')) == reasons, label
    assert step['resident_fallback_reason'] is None, label
    assert int(path['start_bytes']) == previous_end, label
    end = int(path['end_bytes'])
    assert previous_end + int(path['allocated_bytes']) - int(path['released_bytes']) == end, label
    assert sum(int(path[k]) for k in ('optimizer_bytes', 'target_bytes', 'idle_bytes')) == end, label
    assert work['retained_optimizer_device_bytes'] == int(path['optimizer_bytes']) > 0, label
    assert end <= int(path['peak_bytes']) <= 4096 * 1024 * 1024, label
    if hot:
        assert [work[k] for k in transfer[2:]] == [2, 2, 2], label
        control_bytes = 148 if ordinary else 152
        assert work['readback_bytes'] == control_bytes + (0 if device else 73764), label
        assert work['upload_bytes'] < 8 * 1024 * 1024, label
        if device:
            assert path['appearance_update_host_ns'] == '0', label
            if index > 2:
                assert work['upload_bytes'] <= (1605156 if ordinary else 1605244), label
    if counters is not None:
        assert int(path['probe_submissions']) == 1, label
        assert all(counters[k] == 1 for k in ('probe_submissions', 'probe_waits', 'probe_maps')), label
        assert counters.get('appearance_gradient_readback', 0) == int(not device), label
        assert ('appearance_bind_bytes' in counters) == (device and index == 2), label
        parts = [row for row in detail if 'stages' in row]
        passes = [row['stage'] for row in detail if 'pass' in row]
        assert counters['probe_readback_bytes'] == 16 * len(passes) > 0, label
        assert passes.count('appearance_update') == int(device), label
        if device:
            assert (passes.index('appearance_forward') < passes.index('rgb_loss')
                    < passes.index('appearance_backward') < passes.index('appearance_update')
                    < passes.index('adam_validate_publication')), label
        if hot:
            assert [int(p['readback_bytes']) for p in parts] == [28, work['readback_bytes'] - 28], label
            for key in transfer:
                assert sum(int(p[key]) for p in parts) == work[key], (label, key)
            for operation in ('submit', 'wait', 'map'):
                total = sum(int(p[operation + '_host_ns']) for p in parts)
                assert total == int(path[operation + '_ns']), (label, operation)
    return end


def read(recipe,name):
    n,probe,rep=map(int,re.fullmatch(r'n(\d+)-p(\d)-r(\d)',name).groups())
    directory=root/recipe
    def text(ext):
        return (directory/(name+'.'+ext)).read_text().strip()
    assert text('exit')=='0'
    assert text('binary.sha256').split()[0]==identity[recipe]
    command=text('command')
    for option in [f'--steps {n} --seed 42','--eval-mode interval --eval-interval 8','--memory-budget-mib 4096']:
        assert option in command
    cfg=json.loads(text('config.json'))
    cfg.pop('output_dir_prefix')
    if c14 and n == 201:
        for key in ('noise_lr', 'noise_lr_final', 'refine_every'):
            assert cfg.pop(key) == 0, (recipe, name, key)
    assert cfg==dict(schema_version=1,preset='3dgs',quality='medium',max_steps=30000,disable_viewer=True,output_dir_name=name)
    expected=dict(WGPU_BACKEND='metal',SPIRULA_REQUIRE_RENDER_GPU='1',SPIRULA_GPU_STAGE_TIMING=str(probe))
    if recipe in ('device','replay'):
        expected.update(SPIRULA_GPU_Q1_CHAIN='1',SPIRULA_GPU_APPEARANCE_VJP='save' if recipe=='device' else 'replay')
    assert json.loads(text('env.json'))==expected
    events=list(map(json.loads,text('jsonl').splitlines()))
    assert events[-1]['event']=='Finished' and events[-1]['steps_committed']==n
    start,=[e for e in events if e['event']=='Started']
    assert start['prepared_digest']==digest and start['mode']=='Gpu'
    steps=[e for e in events if e['event']=='StepCommitted']
    saved,=[e for e in events if e['event']=='ArtifactSaved']
    evaluated,=[e for e in events if e['event']=='HeldOutEvaluated']
    assert saved['steps_committed']==evaluated['steps_committed']==n
    assert evaluated['num_eval_images']==32 and evaluated['prepared_digest']==digest
    assert saved['model_digest']==evaluated['model_digest']
    log=text('stderr')
    wall=float(re.search(r'([0-9.]+) real\s+',log)[1])
    paths=[]
    flags={}
    counts={}
    details = {}
    for line in log.splitlines():
        if c14 and line.startswith('gpu-stage-detail '):
            row = fields(line)
            assert row['capture'] == row['step']
            details.setdefault(int(row['step']), []).append(row)
        if line.startswith('train-path '):
            paths.append(fields(line))
        if line.startswith('gpu-stage-timing '):
            row=fields(line)
            i=int(row['step'])
            if 'noise' in row:
                assert i not in flags
                flags[i]=row
            if 'counter' in row:
                counters=counts.setdefault(i,{})
                assert row['counter'] not in counters
                counters[row['counter']]=int(row['count'])
    assert len(steps)==len(paths)==n
    assert len(flags)==len(counts)==probe*n
    previous_end = 0
    gpu_appearance = c14 or recipe != 'base'
    for i,(s,p) in enumerate(zip(steps,paths),1):
        label=(recipe,name,i)
        assert s['step_index']==int(p['step'])==int(p['capture'])==i,label
        assert s['frame_indices']==[s['frame_index']] and s['splats']==136029,label
        assert math.isfinite(s['loss']) and s['loss']>=0,label
        if gpu_appearance:
            assert float(p['committed_loss'])==s['loss'],label
        assert p['probe']==str(bool(probe)).lower() and p['dropped_passes']=='0',label
        assert p['forward']==p['vjp']==('gpu' if gpu_appearance else 'cpu'),label
        hot=i>1 and gpu_appearance
        assert p['q1_device_chain']==str(hot).lower(),label
        assert p['loss']==('gpu' if hot else 'gpu_host_bridge'),label
        assert p['executed']=='split' and p['update']==p['quantization']=='gpu',label
        assert p['full_chain_resident']=='false',label
        if c14:
            previous_end = audit_appearance(label, p, s, n == 201, previous_end,
                                            details.get(i, []), counts.get(i))
        else:
            assert p['score']=='gpu' and p['appearance_update']=='cpu',label
            if hot:
                assert set(p['fallback_reason'].split(','))=={'fusion:split_policy','appearance_update:gradient_readback'},label
        if probe:
            c=counts[i]
            assert flags[i]['splats']==str(s['splats'])
            assert p['timestamps']=='available' and c['passes_without_gpu_timestamp']==0,label
            for k in transfer:
                assert c['step_'+k]==s['gpu_work'][k],(label,k)
            if i>1:
                pairs,sub,candidates,survivors,writes,layers=[c[k] for k in work]
                assert pairs==sub and pairs>=candidates>=survivors>=writes>0 and layers>=writes,label
            if gpu_appearance:
                assert c['appearance_grid_'+('replay' if recipe=='replay' else 'save')]==1,label
                assert not c.get('cpu_appearance_forward') and not c.get('cpu_appearance_backward'),label
        else:
            assert p['probe_submissions']=='0' and p['timestamps']=='probe_disabled',label
    return steps,paths,flags,counts,wall,saved,evaluated


identity={r:(root/r/'final.binary.sha256').read_text().split()[0] for r in recipes}
assert identity['base']!=identity['default']
if not c14:
    assert identity['default']==identity['device']==identity['replay']
assert all(re.fullmatch('[a-f0-9]{64}',v) for v in identity.values())
runs={(r,name):read(r,name) for r,name in order}
summary=[]
comparison=[]
ledger=[]
for (r,name),(steps,paths,flags,counts,wall,saved,evaluated) in runs.items():
    n=len(steps)
    probe=f'n{n}-p1-r1'
    ref=runs['default',name]
    base_flags=runs[r,probe][2]
    diffs=[]
    workload=[]
    transfers=[]
    buckets={'ordinary':[], 'MCMC':[], 'growth':[], 'all':[], '102-201':[],
             'eval':[evaluated['eval_elapsed_ms']], 'save':[saved['save_elapsed_ms']]}
    if c14:
        buckets = {'cold': [], 'bind': [], **buckets}
    for i,(s,t,p) in enumerate(zip(steps,ref[0],paths),1):
        for key in ['frame_index','frame_indices','splats','active_sh','epoch','cursor']:
            assert s[key]==t[key],(r,name,i,key)
        diffs.append(abs(s['loss']-t['loss']))
        if i==1:
            assert diffs[-1]<=1e-5
        if counts and any(counts[i].get(k)!=ref[3][i].get(k) for k in work):
            workload.append(i)
        if any(s['gpu_work'][k]!=t['gpu_work'][k] for k in transfer):
            transfers.append(i)
        f=base_flags[i]
        assert all(f[k] in ('true','false') for k in ['noise','growth','refine_due'])
        category='growth' if 'true' in [f['growth'],f['refine_due']] else 'MCMC' if f['noise']=='true' else 'ordinary'
        if c14:
            assert category == ('ordinary' if n == 201 else 'MCMC'), (r, name, i)
            if i <= 2:
                category = 'cold' if i == 1 else 'bind'
        buckets[category].append(s['elapsed_ms'])
        buckets['all'].append(s['elapsed_ms'])
        if 102<=i<=201:
            buckets['102-201'].append(s['elapsed_ms'])
        ledger.append([r,name,i,s['frame_index'],s['loss'],s['splats'],category,s['elapsed_ms'],
                       *[s['gpu_work'][k] for k in transfer],*[counts.get(i,{}).get(k,'NA') for k in work],
                       p['peak_bytes'],p['fallback_reason']])
    first=next((i for i,d in enumerate(diffs,1) if d),0)
    comparison.append([r,name,first,max(diffs),workload[0] if workload else (0 if counts else 'NA'),
                       len(workload) if counts else 'NA',len(transfers),evaluated['avg_psnr'],evaluated['avg_ssim'],'diagnostic'])
    if not counts:
        for category,values in buckets.items():
            summary.append([r,name,category,*stats(values),wall])
for filename,header,rows in [
    ('stats','recipe name kind n mean_ms p50_ms p95_ms p99_ms wall_s',summary),
    ('comparison','recipe name first_loss max_abs_loss first_work work_diffs transfer_diffs psnr ssim class',comparison),
    ('steps','recipe name step frame loss splats kind elapsed_ms '+' '.join(transfer+work)+' peak_bytes fallback',ledger)]:
    with (root/(filename+'.tsv')).open('w') as file:
        writer=csv.writer(file,delimiter='\t',lineterminator='\n')
        writer.writerow(header.split())
        writer.writerows(rows)
print(len(runs),'runs',len(ledger),'steps, complete')
