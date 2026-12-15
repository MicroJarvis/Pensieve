import assert from 'node:assert/strict';
import fs from 'node:fs';

const counters = ['upload_bytes','readback_bytes','submissions','waits','readback_maps'];
// Frozen Truck medium D2H bytes, cold then subsequent steps (staged has no probe pair).
const c13 = process.argv.includes('--c13');
const cpu = [186594980,68297956], gpu = [201635728,73916];
const readbacks={default:c13?gpu:cpu, legacy:cpu, device:gpu, replay:gpu, staged:[282359388,281510028]};
const runs = ['default-off','default-on','device-off','device-on','staged-off'];
if(c13) runs.push('replay-off','replay-on','legacy-off','legacy-on');
const fields = line => Object.fromEntries(line.split(' ').slice(1).map(kv => kv.split('=')));
const sum = (rows,key) => rows.reduce((v,r) => v + Number(r[key]),0);
const number = (row,key) => {
    assert.match(row[key], /^\d+$/, key);
    const n = Number(row[key]);
    assert.ok(Number.isSafeInteger(n), key);
    return n;
};

function auditProbe(p, work, lines, recipe) {
    const detail = lines.filter(l => l.startsWith('gpu-stage-detail ')).map(fields);
    const timing = lines.filter(l => l.startsWith('gpu-stage-timing ')).map(fields);
    const count = Object.fromEntries(timing.filter(r => r.counter).map(r => [r.counter,number(r,'count')]));
    if (c13 && Number(p.step)>1) {
        const keys=['sort_pairs','sort_subgroup_pairs','raster_backward_tile_candidates',
            'raster_backward_tile_survivors','raster_backward_source_writebacks','raster_backward_contributing_layers'];
        for(const key of keys) {
            assert.equal(timing.filter(r=>r.counter===key).length,1,key);
            assert.ok(count[key]>0,key);
        }
        assert.equal(count.sort_pairs,count.sort_subgroup_pairs,'sort_pairs');
        assert.ok(count.sort_pairs>=count.raster_backward_tile_candidates &&
            count.raster_backward_tile_candidates>=count.raster_backward_tile_survivors &&
            count.raster_backward_tile_survivors>=count.raster_backward_source_writebacks &&
            count.raster_backward_contributing_layers>=count.raster_backward_source_writebacks,'raster workload');
    }
    const stages = new Map(timing.filter(r => r.stage).map(r => [r.stage,r]));
    const submissions = detail.filter(r => r.submissions);
    const passes = detail.filter(r => r.pass);
    assert.equal(p.timestamps,'available');
    assert.equal(p.queue_idle,'external_metal_trace');
    assert.equal(number(p,'probe_submissions'),1);
    assert.ok(!timing.some(r => r.truncated_submission_detail));
    assert.ok(timing.some(r=>Number(r.capture_setup_ns)>0));
    assert.equal(count.passes_without_gpu_timestamp,0);
    assert.equal(count.capture_sequence,Number(p.capture));
    assert.ok(passes.length && submissions.length);
    for (const r of detail) assert.equal(r.capture,p.capture);
    for (const key of counters) {
        assert.equal(count['step_'+key],work[key],key);
        assert.equal(sum(submissions,key),work[key],key);
    }
    const totals = {alloc_count:'ledger_allocations',alloc_bytes:'ledger_allocated_bytes',
        free_count:'ledger_releases',free_bytes:'ledger_released_bytes',peak_bytes:'ledger_peak_live_bytes'};
    for (const [i,r] of submissions.entries()) {
        for(const [key,counter] of Object.entries(totals)) {
            assert.ok(number(r,key)>=(i ? number(submissions[i-1],key) : 0));
            assert.ok(number(r,key)<=count[counter]);
        }
        assert.equal(number(p,'start_bytes')+number(r,'alloc_bytes')-number(r,'free_bytes'),number(r,'live_bytes'));
        assert.ok(number(r,'live_bytes')<=number(r,'peak_bytes'));
        assert.equal(number(r,'submit'),i+1);
        const names = new Set(passes.filter(t => t.submit===r.submit).map(t=>t.stage));
        assert.equal(r.stages,[...names].sort().join(',') || 'none');
        assert.match(r.compute_gap_ns,/^(unavailable|\d+)$/);
    }
    for (const key of ['submit','wait','map','upload_encode','readback_encode']) {
        const field = key + (key.endsWith('encode') ? '_ns' : '_host_ns');
        assert.equal(sum(submissions,field),number(p,key+'_ns'),field);
    }
    for (const [i,r] of passes.entries()) {
        assert.equal(number(r,'pass'),i+1);
        assert.ok(submissions[number(r,'submit')-1]);
        number(r,'gpu_ns'); number(r,'encode_host_ns');
    }
    for (const stage of new Set(passes.map(t=>t.stage))) {
        const rows = passes.filter(t=>t.stage===stage), s=stages.get(stage);
        assert.equal(number(s,'calls'),rows.length);
        assert.equal(number(s,'host_ns'),sum(rows,'encode_host_ns'));
        assert.ok(Math.abs(number(s,'gpu_ns')-sum(rows,'gpu_ns'))<=rows.length);
    }
    assert.ok(!stages.has('sort_radix_pass'),'unexpected batched radix pass');
    for (const stage of ['sort_histogram','sort_prefix','sort_prefix_blocks','sort_scatter']) {
        assert.equal(stages.get(stage)?.calls,'12',stage);
    }
    assert.ok(stages.has('adam_update') || stages.has('adam_update_geometry_publish'));
    for (const key of ['appearance_forward','appearance_backward','pixel_adjoint']) {
        assert.equal(stages.has(key),p[key==='appearance_forward'?'forward':key==='appearance_backward'?'vjp':'loss']==='gpu',key);
    }
    if(c13) {
        for (const key of ['cpu_appearance_forward','cpu_appearance_backward']) {
            assert.equal(count[key]??0,p.forward==='gpu'?0:1,key);
        }
    }
    if(c13 && p.forward==='gpu') {
        assert.equal(count[recipe==='replay'?'appearance_grid_replay':'appearance_grid_save'],1);
        assert.equal(count.appearance_gradient_readback,1);
        for (const key of ['appearance_gpu_disabled','appearance_not_admitted','vjp_gpu_disabled','vjp_not_admitted']) assert.equal(count[key]??0,0);
        if(p.q1_device_chain==='true') {
            let previous=-1;
            for(const stage of ['raster_forward','appearance_forward','rgb_loss','ssim_loss','appearance_import_loss','appearance_backward','appearance_export_raster','raster_backward','projection_backward_device_raster','adam_update_geometry_publish','level1_codec']) {
                const next=passes.findIndex(r=>r.stage===stage);
                assert.ok(next>previous,stage);
                previous=next;
            }
        }
    }
    assert.ok(stages.has('rgb_loss') && stages.has('raster_score') && stages.has('level1_codec'));
    for (const key of ['probe_submissions','probe_maps','probe_waits']) assert.equal(count[key],1);
    assert.equal(count.probe_readback_bytes,passes.length*16);
    assert.equal(number(p,'probe_resolve_ns'),number(stages.get('timestamp_resolve'),'host_ns'));
    assert.ok(timing.some(r=>Number(r.finish_and_emit_ns)>=Number(p.probe_resolve_ns)));
    for(const [field,key] of Object.entries({start:'live_bytes_at_start',allocated:'allocated_bytes',released:'released_bytes',end:'live_bytes_at_end',peak:'peak_live_bytes'})) {
        assert.equal(number(p,field+'_bytes'),count['ledger_'+key]);
    }
}

function audit(events,diagnostics,recipe,probe) {
    const device = readbacks[recipe]===gpu;
    const steps=events.filter(e=>e.event==='StepCommitted');
    const paths=diagnostics.filter(l=>l.startsWith('train-path ')).map(fields);
    assert.ok(steps.length>=2 && events.at(-1).event==='Finished');
    assert.equal(paths.length,steps.length,'missing path evidence');
    const started=events.find(e=>e.event==='Started');
    assert.equal(started.mode,'Gpu');
    let live=0;
    for (const [i,s] of steps.entries()) {
        const p=paths[i], w=s.gpu_work;
        if (c13) {
            assert.ok(Number.isFinite(s.loss) && s.loss>=0, 'Truck loss');
            assert.equal(s.loss, Number(p.committed_loss), 'committed loss');
        }
        assert.equal(s.step_index,i+1); assert.equal(number(p,'step'),i+1);
        assert.equal(p.requested,started.proj_bwd_optim_requested);
        assert.equal(p.requested,'fused'); assert.equal(p.executed,'split');
        assert.equal(p.experiment,'split'); assert.equal(p.fusion_reason,'split_policy');
        assert.match(p.fallback_reason,/fusion:split_policy/);
        assert.equal(p.probe,String(probe)); assert.equal(p.dropped_passes,'0');
        assert.equal(p.full_chain_resident,'false');
        assert.equal(p.optimizer_resident,String(recipe!=='staged'));
        assert.equal(p.appearance_update,'cpu'); assert.equal(p.update,'gpu');
        assert.equal(p.score,'gpu'); assert.equal(p.quantization,recipe==='staged'?'cpu':'gpu');
        assert.equal(p.q1_device_chain,String(device && i>0));
        assert.equal(p.forward,device?'gpu':'cpu'); assert.equal(p.vjp,p.forward);
        assert.equal(p.loss,p.q1_device_chain==='true'?'gpu':'gpu_host_bridge');
        assert.match(p.fallback_reason,/appearance_update:/);
        if(recipe==='staged') {
            assert.match(p.fallback_reason,/optimizer:/);
            assert.match(p.fallback_reason,/residency:resident_level1_disabled/);
        }
        if(!device) assert.match(p.fallback_reason,/forward:appearance_gpu_disabled,vjp:vjp_gpu_disabled,chain:q1_chain_disabled/);
        if(device && i>0) {
            assert.match(p.fallback_reason,/appearance_update:gradient_readback/);
            assert.ok(number(p,'target_bytes')>0);
        }
        assert.equal(w.readback_bytes,readbacks[recipe][Math.min(i,1)],`${recipe} step ${i+1} readback_bytes`);
        assert.equal(number(p,'capture'),s.step_index);
        assert.equal(p.queue_idle,'external_metal_trace');
        for (const key of ['forward_host_ns','vjp_host_ns','appearance_update_host_ns',
            'submit_ns','wait_ns','map_ns','upload_encode_ns','readback_encode_ns']) {
            assert.ok(number(p,key)>0,key);
        }
        assert.equal(number(p,'loss_bridge_host_ns')>0,p.loss==='gpu_host_bridge');
        assert.equal(number(p,'quant_commit_host_ns')>0,recipe==='staged');
        assert.equal(s.resident_fallback_reason,recipe==='staged'?'requires_mcmc_noise':null);
        const reasons = device ? (i===0 ? ['chain:q1_cold_or_staged'] : []) :
            ['forward:appearance_gpu_disabled','vjp:vjp_gpu_disabled','chain:q1_chain_disabled'];
        if(recipe==='staged') reasons.push('residency:resident_level1_disabled','optimizer:'+s.resident_fallback_reason);
        reasons.push('fusion:split_policy');
        if(p.loss==='gpu_host_bridge') reasons.push('loss:host_bridge');
        reasons.push(device?'appearance_update:gradient_readback':'appearance_update:host_optimizer');
        if(recipe==='staged') reasons.push('quantization:host_commit');
        assert.deepEqual(p.fallback_reason.split(',').sort(),reasons.sort(),`${recipe} step ${p.step} fallback`);
        assert.equal(number(p,'optimizer_bytes'),w.retained_optimizer_device_bytes);
        assert.equal(w.retained_optimizer_device_bytes>0,recipe!=='staged');
        assert.equal(number(p,'start_bytes'),live);
        live+=number(p,'allocated_bytes')-number(p,'released_bytes');
        assert.equal(number(p,'end_bytes'),live);
        assert.equal(live,number(p,'optimizer_bytes')+number(p,'target_bytes')+number(p,'idle_bytes'));
        assert.ok(number(p,'peak_bytes')>=Math.max(live,number(p,'start_bytes')));
        if(probe) auditProbe(p,w,diagnostics.filter(l=>l.includes(' step='+p.step+' ')),recipe);
        else {
            assert.equal(p.timestamps,'probe_disabled'); assert.equal(number(p,'probe_submissions'),0);
            assert.equal(number(p,'probe_resolve_ns'),0);
        }
    }
    return steps;
}

const root=process.argv[2];
// Supply the pre-C12 prefix to exercise an archived run in addition to mutations.
if (process.argv[3] && process.argv[3]!=='--c13') {
    const old = suffix=>fs.readFileSync(process.argv[3]+suffix,'utf8').trim().split('\n');
    const events=old('.jsonl').map(line=>JSON.parse(line));
    const log=old('.stderr');
    assert.throws(()=>audit(events,log,'default',false),/missing path evidence/);
    console.log('legacy run rejected: missing path evidence');
}
const read=file=>fs.readFileSync(root+'/'+file,'utf8').trim();
const sha=read('final.binary.sha256').split(' ')[0];
assert.match(sha,/^[a-f0-9]{64}$/);
const unprobed=new Map();
for(const name of runs) {
    assert.equal(read(name+'.binary.sha256').split(' ')[0],sha);
    assert.equal(read(name+'.exit'),'0');
    const events=read(name+'.jsonl').split('\n').map(line=>JSON.parse(line));
    const log=read(name+'.stderr').split('\n');
    const [recipe,mode]=name.split('-');
    const steps=audit(events,log,recipe,mode==='on');
    assert.equal(steps.length,recipe==='staged'?2:8);
    if(c13 && steps.length>2) {
        const changed=events.map(e=>e===steps[2]?{...e,loss:e.loss+1}:e);
        assert.throws(()=>audit(changed,log,recipe,mode==='on'),/committed loss/);
        const drift=events.map(e=>e===steps[2]?{...e,loss:e.loss+1e-4}:e);
        assert.throws(()=>audit(drift,log,recipe,mode==='on'),/committed loss/);
        if(mode==='on') for (const bad of [0,1]) {
            const altered=log.map(l=>l.replace(/step=3 counter=sort_pairs count=\d+/, 'step=3 counter=sort_pairs count='+bad));
            assert.throws(()=>audit(events,altered,recipe,true),/sort_pairs/);
        }
    }
    if(mode==='off') {
        unprobed.set(recipe,steps);
        const rejectChange=(from,to,error)=>{
            const changed=log.join('\n').replace(from,to).split('\n');
            assert.throws(()=>audit(events,changed,recipe,false),error);
        };
        if(recipe==='default' || recipe==='legacy') {
            rejectChange('loss:host_bridge,','',new RegExp(recipe+' step 1 fallback'));
            rejectChange('forward_host_ns=','missing_host_ns=',/forward_host_ns/);
        } else if(recipe==='device' || recipe==='replay') {
            rejectChange('chain:q1_cold_or_staged,','',new RegExp(recipe+' step 1 fallback'));
            const changed=events.map(e=>e===steps[1] ?
                {...e,gpu_work:{...e.gpu_work,readback_bytes:cpu[1]}} : e);
            assert.throws(()=>audit(changed,log,recipe,false),new RegExp(recipe+' step 2 readback_bytes'));
        } else {
            rejectChange('optimizer:requires_mcmc_noise','optimizer:wrong',/staged step 1 fallback/);
        }
    } else {
        for(const [i,s] of steps.entries()) {
            const off=unprobed.get(recipe)[i];
            assert.equal(s.splats,off.splats);
            for(const key of counters) assert.equal(s.gpu_work[key],off.gpu_work[key],`${recipe} step ${i+1} ${key}`);
        }
    }
    assert.equal(events.find(e=>e.event==='Started').prepared_digest,'4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7');
    assert.deepEqual(steps.map(s=>s.frame_index),[239,149,233,57,113,147,169,138].slice(0,steps.length));
    assert.throws(()=>audit(events,log.filter(l=>!l.startsWith('train-path ')),recipe,mode==='on'),/missing path evidence/);
    assert.throws(()=>audit(events,log.map(l=>l.replace(/idle_bytes=\d+/,'idle_bytes=1')),recipe,mode==='on'));
    if(recipe==='staged') assert.throws(()=>audit(events,log,'default',false));
    if(mode==='on') {
        for (const [pattern,replacement] of [[/wait_host_ns=\d+/,'wait_host_ns=0'],[/gpu_ns=\d+/,'gpu_ns=unavailable'],[/live_bytes=\d+/,'live_bytes=0']]) {
            assert.throws(()=>audit(events,log.map(l=>l.replace(pattern,replacement)),recipe,true));
        }
    }
    if(c13 && recipe!=='staged') {
        const ref=unprobed.get('default');
        const delta=steps.map((s,i)=>{
            const other=ref[i];
            for(const key of ['frame_indices','active_sh','splats','cursor','epoch']) assert.deepEqual(s[key],other[key]);
            if(recipe!=='legacy') for(const key of counters) assert.equal(s.gpu_work[key],other.gpu_work[key],key);
            assert.ok(Number.isFinite(s.loss));
            return Math.abs(s.loss-other.loss);
        });
        if(recipe!=='legacy') assert.ok(delta[0]<=1e-5);
        console.log(name,'first loss divergence',delta.findIndex(d=>d!==0)+1,'max abs',Math.max(...delta));
        console.log(name,'step 3-8 mean ms',sum(steps.slice(2),'elapsed_ms')/6,'loss deltas',JSON.stringify(delta));
    }
    console.log(name,steps.length,'steps checked');
}

// Require launch evidence even when a kernel switch leaves all counters unchanged.
for (const name of [...runs,'metal-4']) {
    const expected = {
        WGPU_BACKEND:'metal', SPIRULA_REQUIRE_RENDER_GPU:'1',
        SPIRULA_GPU_STAGE_TIMING:name.endsWith('-off')?'0':'1',
    };
    if(name.startsWith('device-')) {
        expected.SPIRULA_GPU_Q1_CHAIN='1';
        expected.SPIRULA_GPU_APPEARANCE_VJP='save';
    }
    if(name.startsWith('replay-')) {
        expected.SPIRULA_GPU_Q1_CHAIN='1';
        expected.SPIRULA_GPU_APPEARANCE_VJP='replay';
    }
    if(name.startsWith('legacy-')) {
        expected.SPIRULA_GPU_Q1_CHAIN='0';
        expected.SPIRULA_GPU_APPEARANCE_VJP='0';
    }
    if(name==='staged-off') expected.SPIRULA_RESIDENT_LEVEL1='0';
    assert.deepEqual(JSON.parse(read(name+'.env.json')),expected,`${name} launch environment`);
}
console.log(runs.length+1,'launch environments checked');
