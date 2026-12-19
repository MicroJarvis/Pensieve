"""CPU-only contradictions against both admission and offline review."""
import json
import re
import shutil
import struct
import sys
from pathlib import Path

import csv
import subprocess
import signal
if __name__=='__main__':
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import evidence as ev
import budget
import launch
import replay
from evidence import require


def refused(action, name):
    try:
        action()
    except (ValueError, OSError, KeyError, IndexError) as error:
        return str(error)[:200]
    raise AssertionError('unexpected acceptance: '+name)


def copy_inputs(root, stage):
    stage.mkdir()
    for path in root.iterdir():
        if path.is_file():
            shutil.copy2(path, stage/path.name)


def change_event(path, name):
    lines = path.read_text().splitlines(keepends=True)
    phase = None
    changes = 0
    for index,line in enumerate(lines):
        if not line.startswith(('owner_event=', 'lost_event=')):
            continue
        group, text = line.split('=',1)
        row = json.loads(text)
        kind = row[3] & 65535
        if kind == 510:
            phase = row[4]
        if name=='cross_ctx_events' and group=='lost_event' and kind==510:
            row[7]=7
        elif name=='wrong_ledger' and group=='lost_event' and kind==510:
            row[6]=8
        elif name=='changed_ref' and phase==3 and kind==515:
            row[7]=7
        elif name=='same_count_wrong_id' and phase==4 and kind==515 and row[5]==1:
            row[5]=9
        elif name=='missed_completion' and kind==411 and row[4:6]==[20,1]:
            row[5]=0
        else:
            continue
        changes+=1
        lines[index]=group+'='+json.dumps(row)+'\n'
    require(changes>0, name)
    path.write_text(''.join(lines))


def edit(path,old,new):
    body=path.read_text()
    require(old in body and old!=new, 'invalid mutation '+old[:50])
    path.write_text(body.replace(old,new,1))


def event(kind,slot,value,match=lambda r:True,mirror=False):
    def change(directory):
        path=directory/'owner.proof'
        data=bytearray(path.read_bytes())
        for index in range(93,636):
            row=list(struct.unpack_from('<16Q',data,index*128))
            if row[3]&65535==kind and match(row):
                before=str(row)
                row[slot]=value(row) if callable(value) else value
                require(before!=str(row),'unchanged event')
                if mirror:
                    edit(directory/'owner.out',before,str(row))
                struct.pack_into('<16Q',data,index*128,*row)
                path.write_bytes(data)
                return
        raise AssertionError('missing event')
    return change


def deadline(directory):
    state=directory/'owner.state'
    row=re.findall('retry id=20 .*',state.read_text())[1]
    edit(state,row,'retry id=20 budget=30000000000 elapsed=0 sent=30000000000')
    if (directory/'owner.proof').exists():
        event(410,10,30000000000,lambda r:r[4]==20 and r[12] and r[10]==int(row.split('sent=')[1]))(directory)


def programs(directory):
    path=directory.parent/'pending'
    pre=ev.read(path)
    parts=bytes.fromhex(pre['P']).split(b'\0')
    parts[0],parts[1]=parts[1],parts[0]
    pre['P']=b'\0'.join(parts).hex()
    pre['T']=pre['T'].replace(parts[0].hex(),parts[1].hex())
    path.write_bytes(ev.encode(pre))


def challenges(root,registry,output):
    # A migrated original anchor and a separately marked, non-authorizing
    # re-envelope exercise provenance and inner relations independently.
    sandbox=output/'scratch'
    copy_inputs(root,sandbox)
    test=output/'challenge'
    original=output/'original'
    results=[]
    def probe(name,number=2,field=None,mutation=None):
        source=next(root.glob(f'{number:03}-*'))
        directory=sandbox/source.name
        for child in sandbox.iterdir():
            if child.is_dir() and int(child.name[:3])>=number:
                shutil.rmtree(child)
        for i in range(1,number+1):
            prior=next(root.glob(f'{i:03}-*'))
            if not (sandbox/prior.name).exists():
                shutil.copytree(prior,sandbox/prior.name,copy_function=shutil.copyfile)
        seal=directory/next(n for n in ev.TERMINALS if (directory/n).exists())
        pending=sandbox/'pending'
        seal.rename(pending)
        for n in ('decision.json','difference.json'):
            (directory/n).unlink()
        for anchor in (original,test):
            if anchor.exists():
                shutil.rmtree(anchor)
            anchor.mkdir()
            batch=ev.record(registry/'batch')
            if anchor==test:
                batch['authority']='challenge'
            (anchor/'batch').write_bytes(ev.encode(batch))
            for i in range(1,number+1):
                for suffix in (('start','receive','done') if i<number else ('start','receive')):
                    key=f'{i:03}.{suffix}'
                    shutil.copyfile(registry/key,anchor/key)
            (anchor/f'{number:03}.hold').write_bytes(ev.encode({'generation':number,'id':batch['id']}))
            view=replay.verify_run(sandbox,directory,anchor,pending,root,anchor==test)
            require(view['proposed']==seal.name and not view['visible'] and not view['launch'],'positive baseline')
        if field:
            edit(directory/field[0],*field[1:])
        if mutation:
            mutation(directory)
        before=ev.snapshot(directory,pending)[1]
        for controlled,anchor in ((False,original),(True,test)):
            if controlled:
                reception=f'{number:03}.receive'
                data=ev.record(registry/reception,32768)
                data['manifest']=before
                (test/reception).write_bytes(ev.encode(data))
            live=lambda:launch.close_run(sandbox,directory,anchor,root,controlled)
            offline=lambda:replay.verify_run(sandbox,directory,anchor,pending,root,controlled)
            if number%2:
                first=refused(live,name)
                second=refused(offline,name)
            else:
                second=refused(offline,name)
                first=refused(live,name)
            require(first==second and first!='challenge cannot publish','different verdict '+name)
            require(pending.exists() and not (directory/'refusal.json').exists(),'read-only verdict')
            require(before==ev.snapshot(directory,pending)[1],'changed prefix')
            refused(lambda:launch.issue(sandbox,anchor,number+1),name)
            results.append([name,number,'controlled' if controlled else 'original',first,second,'pending'])

            if controlled:
                shutil.copyfile(registry/reception,test/reception)
        pending.unlink()
        shutil.rmtree(directory)


    edits = {
        'wrong_ctx_owner':('owner.state','ContextId(4)','ContextId(5)'),
        'wrong_gen_state':('owner.state','ContextGeneration(1)','ContextGeneration(9)'),
        'swapped_retirement':('owner.state','old=1 new=4','old=4 new=1'),
        'wrong_transport':('owner.state','end checkpoints=8 transport=None','end checkpoints=8 transport=Some'),
        'wrong_ack':('parent.log','label=held','label=peak'),
        'control_release':('owner.state','released=20 old=1','released=20 old=5'),
        'nested_type':('owner.state','size=24 align=8','size=16 align=8'),
        'late_failure':('owner.state','command=Some("submit")','command=Some("commit")'),
        'missing_tail':('owner.state','end checkpoints=8','end checkpoints=7')}
    names = [*edits,'same_count_wrong_id','changed_ref','cross_ctx_events','wrong_ledger',
             'missed_completion','missing_lock','missing_proof','bad_proof_tail','wrong_lock_ref','double_mutation']
    origins = {'control_release':'001-normal-control','nested_type':'038-natural-layout',
               'missing_lock':'014-out-layout','missing_proof':'018-both-layout',
               'bad_proof_tail':'026-full-layout'}
    for name in names:
        number=int(origins.get(name,'002')[:3])
        def original_change(directory):
            path=directory/'owner.proof'
            if name=='missing_proof':
                path.unlink()
            elif name=='bad_proof_tail':
                path.write_bytes(path.read_bytes()[:-1]+b'\1')
            elif name=='missing_lock':
                event(510,3,0)(directory)
            elif name in ('wrong_lock_ref','double_mutation'):
                event(515,7,7,lambda r:r[7]==1,name=='double_mutation')(directory)
            elif name not in edits:
                change_event(directory/'owner.out',name)
        probe('R1-'+name,number,edits.get(name),original_change)
    require(len(results)==38,'19 original contradictions')
    for name,file,old,new in [('wrong_ctx_owner','owner.state','ContextId(4)','ContextId(9)'),
            ('wrong_gen_state','owner.state','ContextGeneration(1)','ContextGeneration(2)'),
            ('swapped_retirement','owner.state','old=1 new=4','old=4 new=1'),
            ('wrong_ack','parent.log','label=held','label=peak')]:
        probe(name,field=(file,old,new))
    for name,kind,slot,value,match in [('same_count_wrong_id',515,5,9,lambda r:r[5]==1),
            ('changed_ref',515,7,8,lambda r:r[7]==1),('cross_ctx_events',510,7,8,lambda r:r[1]==5),
            ('wrong_ledger',510,6,7,lambda r:r[1]==5),('missed_completion',411,5,0,lambda r:r[4:6]==[20,1])]:
        probe(name,mutation=event(kind,slot,value,match,True))
    probe('lost_wrong_generation',18,mutation=event(510,8,2,lambda r:r[4]==6))
    def cut(directory,n):
        f=directory/'owner.proof'
        f.write_bytes(f.read_bytes()[:-n])
    for name,number,n in [('tail_absent',14,128),('partial_tail',26,1),('partial_row',18,137)]:
        probe(name,number,mutation=lambda d:cut(d,n))
    probe('empty_header',18,mutation=event(510,3,510,lambda r:r[4]==6))
    probe('association_broken',18,mutation=event(510,2,0,lambda r:r[4]==6))
    probe('impossible_capacity',18,mutation=event(511,10,0,lambda r:r[5]==1))
    def position(directory,late):
        f=directory/'parent.log'
        body=f.read_text()
        if late:
            edit(f,re.search(r'^point=8 label=unwind (ns=\d+)',body,re.M)[1],'ns='+re.search(r'pre_exit=(\d+)',body)[1])
        else:
            edit(f,re.search(r'out=\d+',body)[0],'out=0')
    probe('wrong_ack_position',mutation=lambda d:position(d,False))
    probe('ack_after_eof',mutation=lambda d:position(d,True))
    probe('closed_cross_generation',1,('owner.out','generation=ContextGeneration(1)','generation=ContextGeneration(8)'))
    probe('wrong_return',2,('owner.state','original=timeout returned=wait cleanup=wait','original=success returned=lost cleanup=lost'))
    probe('no_first_error',4,mutation=lambda d:(d/'first.error').unlink())
    probe('wrong_retained',18,('owner.state','retained=0 dropped=1','retained=1 dropped=1'))
    probe('wrong_pending',18,('owner.state','first_gap=Some(0)','first_gap=Some(8)'))
    probe('zero_delegated',2,('objects.tsv','proof_values\t1\t1\t48','proof_values\t1\t1\t0'))
    probe('abi_false_align',2,('objects.tsv','case_list\t8\t8\t','case_list\t8\t1\t'))
    probe('lost_source',2,('owner.state','old_rejected=1','old_rejected=0'))
    def splice(directory,offset=59264,source=2,extent=None):
        f=directory/'owner.proof'
        body=f.read_bytes()
        other=next(root.glob(f'{source:03}-*/owner.proof')).read_bytes()
        end=extent or len(body)
        require(other[offset:end]!=body[offset:end],'identical splice')
        f.write_bytes(body[:offset]+other[offset:end]+body[end:])
    probe('foreign_run_lost',18,mutation=splice)
    probe('reset_ticket20_deadline',18,mutation=deadline)
    probe('contradictory_lease',1,('owner.out','basis=reaped old=1 new=4','basis=reaped old=4 new=1'))
    probe('reversed_programs',mutation=programs)
    probe('wrong_ack_result',2,('owner.state','ack=[1, 1','ack=[3, 1'))
    probe('wrong_end_ordinal',18,mutation=event(519,4,42,lambda r:r[4]!=42))
    probe('duplicate_origin',18,('owner.state','end checkpoints=8','retire=Extra end checkpoints=8'))
    probe('zero_exception',2,('objects.tsv','exception\t64\t16\t1','exception\t64\t16\t0'))
    probe('premature_lease',18,mutation=event(515,5,1,lambda r:r[5]==4))
    probe('false_unlock',18,mutation=event(510,9,0,lambda r:r[4]==6))
    probe('false_deallocation',18,mutation=event(515,9,2,lambda r:r[9]==0 and r[5]==4))
    probe('reset_control',17,mutation=deadline)
    probe('no_latched_failure',18,mutation=event(512,7,0,lambda r:r[5]==21))
    def zero(directory,key):
        f=directory/'objects.tsv'
        row=re.search(r'^'+key+r'\t.*',f.read_text(),re.M)[0]
        edit(f,row,row.rsplit('\t',1)[0]+'\t0')
    probe('zero_state_extent',2,mutation=lambda d:zero(d,'launcher_state'))
    require(len(results)==118,'40 R2 contradictions')
    for target,source in [(14,18),(18,26),(26,14)]:
        for offset,end in [(0,None),(59264,81408),(11904,59264)]:
            probe(f'splice-{target}-{source}-{offset}',target,mutation=lambda d:splice(d,offset,source,end))
    for name,change in [('part',event(510,3,lambda r:r[3]+65536)),('padding',event(511,15,1)),
            ('rebound',event(410,10,lambda r:r[10]+1,lambda r:r[12]==1)),
            ('vector',event(513,9,5)),('order',event(411,6,0)),('orphan',event(512,4,0))]:
        probe(name,18,mutation=change)
    def flip(directory,offset):
        path=directory/'owner.proof'
        raw=bytearray(path.read_bytes())
        raw[offset]^=1
        path.write_bytes(raw)
    for offset in (81552,81560,81584,82752,83136):
        probe('J-or-source-'+str(offset),18,mutation=lambda d:flip(d,offset))
    probe('cause-short',4,('first.error','first=32','first=3'))
    probe('fifo-origin',38,('owner.state','fifo=[7,','fifo=[6,'))
    probe('date-reuse',2,('owner.state','call=21','call=22'))
    probe('wrong-argv',2,('../pending','706172656e74','706172656e75'))
    probe('false-declaration',2,mutation=lambda d:zero(d,'stdio'))
    require(len(results)==168,'25 adjacent contradictions')
    def rewrite(directory,stream,before,after):
        path=directory/stream
        data=path.read_bytes()
        edit(path,before,after)
        if stream=='owner.out':
            body=data[64:data.rindex(b'ok\n\ntest result:')]
        else:
            body=b''.join(l for l in data.splitlines(keepends=True) if l.startswith((b'HOLD',b'HANDOFF',b'LATE')))
        changed=body.replace(before.encode(),after.encode(),1)
        edit(directory/'owner.state',ev.sha(body),ev.sha(changed))
    for number in (1,2):
        for key,before,after in [('wrong_context_stderr','ContextId(4)','ContextId(8)'),
                ('handoff','HANDOFF','HANDOFX'),('late','retained=0','retained=1'),
                ('original','original_late=true','original_late=fals'),('prelease','AllocationFailed','AllocationFailex'),
                ('readback','staging=3','staging=4')]:
            probe(key,number,mutation=lambda d:rewrite(d,'owner.err',before,after))
            require('stderr segment' in results[-1][3],key)
        for key,before,after in [('map','maps=1','maps=0'),('retire','bytes_before_new=0','bytes_before_new=9')]:
            probe(key,number,mutation=lambda d:rewrite(d,'owner.out',before,after))
            require(results[-1][3]==('output retirement' if key=='retire' else 'stdout business'),key)
        probe('missing_supplement',number,mutation=lambda d:(d/'owner.extra').unlink())
        probe('zero_supplement',number,mutation=lambda d:(d/'owner.extra').write_bytes(bytes(16384)))
        probe('truncated_supplement',number,mutation=lambda d:(d/'owner.extra').write_bytes((d/'owner.extra').read_bytes()[:-1]))
        probe('padding_supplement',number,mutation=lambda d:(d/'owner.extra').write_bytes((d/'owner.extra').read_bytes()[:-1]+b'1'))
    def fifo(directory,point,kind):
        path=directory/'owner.state'
        text=path.read_text()
        line=next(l for l in text.splitlines() if l.startswith(f'fifo=[{point},'))
        row=json.loads(line[5:])
        end=int(re.findall(r'call=22 .*?end=(\d+)',text)[-1])
        if kind=='early':
            row[7:]=[end-2,end-2+100000000,end-1]
        elif kind=='overflow':
            row[7:]=[2**64-2,2**64-1,2**64-1]
        elif kind=='origin':
            row[5]=point
        else:
            row[9]=kind
        edit(path,line,'fifo='+json.dumps(row))
    def earlier(directory):
        log=directory/'parent.log'
        value=re.search(r'^cause=.*? ns=(\d+)',log.read_text(),re.M)[1]
        begin=re.search(r'begin=(\d+)',log.read_text())[1]
        for file in (log,directory/'first.error'):
            edit(file,' ns='+value,' ns='+begin)
    for number in (37,38):
        probe('no_panic',number,('owner.err','RefCell already borrowed','RefCell neverxx borrowed'))
        require(results[-1][3]=='hook site/message','panic reason')
        probe('unwind_message',number,('owner.err','after empty ledger','after bogus ledger'))
        probe('false_main_time',number,mutation=earlier)
        require(results[-1][3]=='parent order/time','main time')
        for point in (7,8):
            for name,kind in [('cross_domain','early'),('unbounded_fifo',2**64),('checked_limit','overflow'),('old_byte','origin'),('bool_fifo',True),('float_fifo',1.0)]:
                probe(f'{name}-{point}',number,mutation=lambda d:fifo(d,point,kind))
    for number in (25,26):
        probe('bad_full_prefix',number,('owner.err','retained=1','retained=2'))
        require(results[-1][3]=='stderr segment 0','full target')
        probe('loss_offset',number,('parent.log','first_lost=976','first_lost=977'))
    for value in ['08','00','+8','-8',' 8','8 ','8_0','８','18446744073709551616']:
        probe('decimal-'+repr(value),2,('objects.tsv','case_list\t8\t8\t','case_list\t'+value+'\t8\t'))
    for name,change in [('CRLF',lambda b:b.replace(b'\n',b'\r\n')),('no_LF',lambda b:b[:-1]),
                        ('duplicate',lambda b:b.splitlines(True)[1]+b.split(b'\n',1)[1])]:
        probe(name,mutation=lambda d:(d/'objects.tsv').write_bytes(change((d/'objects.tsv').read_bytes())))
    with (output/'contradictions.csv').open('x') as f:
        csv.writer(f).writerows(results)
    print('both entry points frozen',len(results)//2,'original + controlled',flush=True)
    shutil.rmtree(sandbox)
    shutil.rmtree(test)
    shutil.rmtree(original)


def abi_mutations(root, output):
    for key in ['saved_sort','saved_bins','saved_image','caller','duplicate','alignment','name','binary']:
        case=output/('abi-'+key)
        copy_inputs(root,case)
        budget.check_abi(case)
        match = next(p for p in case.glob('*.log') if 'object=caller ' in p.read_text())
        record = case/'binding.json'
        binding = json.loads(record.read_text())
        if key=='binary':
            binding['files']['leaf']='0'*64
        elif key=='name':
            binding['names']='0'*64
        else:
            for path in [case/'abi.txt',match]:
                text=path.read_text()
                if key=='alignment':
                    text=text.replace('object=caller size=296 align=8','object=caller size=296 align=1')
                elif key=='duplicate':
                    text+=re.search(r'object=caller .*\n',text)[0]
                else:
                    text=re.sub('object='+key+r' .*\n','',text)
                require(text!=path.read_text(),key)
                path.write_text(text)
            binding['files']['abi.txt']=ev.digest(case/'abi.txt')
            binding['logs'][match.stem]=ev.digest(match)
        record.write_text(json.dumps(binding))
        live=refused(lambda:budget.preflight(case),key)
        offline=refused(lambda:budget.check_abi(case),key)
        require(live==offline,key)
        print('abi',key,'refused',live)
        shutil.rmtree(case)


def predicate_tests(root, directory, output):
    # Negative predicate inputs only. Never signal a process owning a child.
    status = subprocess.run([root/"parent", "--test-terminal-signal"], env={}).returncode
    require(status == -signal.SIGTERM, "signal")
    lines = ev.rows(directory/"parent.log")
    pid = int(lines[0]["parent"])
    for reason, result, index, field in (
        ("signal",status,0,None), ("post_self_failure",1,0,None), ("no_child",0,-4,"wait4"),
        ("no_rss",0,-4,"rss"), ("stdout",0,-3,"eof"), ("stderr",0,-2,"eof"),
        ("missing_self",0,-1,"self_rss"), ("wrong_generation",0,0,"run")):
        case = output/reason
        case.mkdir()
        changed = [row.copy() for row in lines]
        if field:
            del changed[index][field]
        launch.save(case/"pending", {"signal_or_exit":result,"replay":changed})
        require(not ev.complete(result,pid,changed,"normal","control",1), reason)
        refused(lambda:launch.issue(case,case,2),reason)
        launch.save(case/"refused", {"test":reason,"next_run":"frozen"})


    launch.save(output/'launcher.json',{p.name:'frozen' for p in output.iterdir() if (p/'refused').exists()})


def transactions(root,output):
    for stage in (*launch.STEPS,'last_snapshot','hold_delete','hold_sync','hold_readback','confirm','after_confirm','proof-fail','first-fail','collision','second'):
        base=output/stage
        base.mkdir()
        case,anchor=base/'runs',base/'external'
        copy_inputs(root,case)
        for file in ['capacity.csv','edges.csv','physical.csv','images.json']:
            (case/file).unlink()
        fault=stage if stage in ('first-fail','proof-fail') else 'normal'
        launch.prepare(case,anchor,[fault+'/layout','normal/control'],'audit')
        if stage=='first-fail':
            require(launch.issue(case,anchor,1)=='rejected-closed','first exception')
            d=case/'001-first-fail-layout'
            require(replay.verify_run(case,d,anchor,d/'rejected-closed')['visible'],'secondary proof')
        else:
            if stage in ('collision','second'):
                refused(lambda:launch.issue(case,anchor,1,'receive'),stage)
                directory=case/'001-normal-layout'
                if stage=='collision':
                    launch.save(directory/'accepted',{})
                    refused(lambda:launch.close_run(case,directory,anchor),stage)
                else:
                    refused(lambda:launch.issue(case,anchor,1),stage)
            else:
                reason=refused(lambda:launch.issue(case,anchor,1,stage),stage)
                if stage=='proof-fail':
                    d=case/'001-proof-fail-layout'
                    state=(d/'owner.state').read_text()
                    require('proof_failed=Some(9)' in state and 'retained=0 dropped=1' in state,'real EBADF')
                    require(reason=='independent proof tail EBADF' and refused(lambda:replay.verify_run(case,d,anchor,case/'pending'),stage)=='prior refusal','EBADF mismatch')
                else:
                    require(reason in (stage,'injected '+stage),'injection not reached '+stage+' '+reason)
            refused(lambda:launch.issue(case,anchor,2),stage)
            require(not (case/'002-normal-control').exists(),'successor created')
        print('transaction',stage,'closed' if stage=='first-fail' else 'frozen',flush=True)
        for name in ('leaf','parent','gpu-tests'):
            (case/name).unlink()


def publication(root,output):
    from unittest.mock import patch
    report=[]
    def fresh(key,cases):
        home=output/key
        home.mkdir()
        target=home/'runs'
        anchor=home/'anchor'
        copy_inputs(root,target)
        for name in ('images.json','edges.csv','physical.csv','capacity.csv'):
            (target/name).unlink()
        launch.prepare(target,anchor,cases,'audit')
        return target,anchor
    def close(target,anchor):
        launch._live.pop(anchor,None)
        for name in ('leaf','gpu-tests','parent'):
            (target/name).unlink()
    for point in ('hold_sync','hold_readback','confirm','after_confirm','batch_write','batch_readback',
                  'active_delete','active_sync','active_readback','handoff'):
        for double in (False,True):
            key=point+('-double' if double else '-single')
            final=point.startswith(('batch','active','handoff'))
            target,anchor=fresh(key,['normal/layout']+([] if final else ['normal/control']))
            index=anchor.parent/'anchor.index'
            case=target/'001-normal-layout'
            if final:
                require(launch.issue(target,anchor,1)=='accepted','batch positive')
            failures=[]
            sync=launch.sync
            save=launch.save
            def bad_sync(path):
                if not failures and ((point=='hold_sync' and path==anchor and (anchor/'001.done').exists() and not (anchor/'001.hold').exists()) or
                                     (point=='active_sync' and path==index and not (index/'active').exists())):
                    failures.append(point)
                    raise OSError(5,point)
                return sync(path)
            def bad_save(path,*args):
                if double and path.name=='refusal.json':
                    failures.append('refusal')
                    raise OSError(28,'refusal not durable')
                return save(path,*args)
            inject=None if point.endswith('_sync') else point
            with patch.object(launch,'sync',bad_sync),patch.object(launch,'save',bad_save):
                action=(lambda:launch.finish(target,anchor,inject)) if final else (lambda:launch.issue(target,anchor,1,inject))
                first=refused(action,key)
            state=launch._live[anchor]
            require(point in first and first==str(state.error) and state.ticket is None and
                    double==(state.secondary is not None) and double!= (case/'refusal.json').exists(),key)
            if double:
                require(state.secondary.errno==28 and 'refusal' in failures,key)
            if point.endswith('_sync'):
                require(state.error.errno==5 and failures[0]==point,key)
            with patch.object(launch.subprocess,'Popen',side_effect=AssertionError('second P')):
                for restart in (False,True):
                    if restart:
                        launch._live.pop(anchor,None)
                    refusal=refused(lambda:launch.finish(target,anchor) if final else launch.issue(target,anchor,2),key)
                    require(not (target/'002-normal-control').exists(),'successor')
                    refused(lambda:launch.prepare(target,anchor,['normal/layout'],'audit'),key)
                    report.append([key,restart,first,str(state.secondary),refusal])
            close(target,anchor)
    conflicts={'absent_hold':'missing hold','stale_done':'premature done','master_receipt':'future generation',
               'batch_receipt':'early batch receipt','prior_refusal':'prior refusal','original_conflict':'prior decision',
               'both_names':'terminal conflict','opposite':'terminal conflict','active':'task reservation',
               'wrong_hold':'wrong hold','stale_start':'wrong startup generation','swap':'received file identity',
               'bad_decimal':'decimal case_list','bad_full':'stderr segment 0','bad_ctx':'stderr segment 0',
               'no_panic':'hook site/message','wrong_volume':'physical volumes','false_main':'parent order/time'}
    for key,expected in conflicts.items():
        fault='full' if key=='bad_full' else 'natural' if key in ('no_panic','false_main') else 'normal'
        target,anchor=fresh('audit-'+key,[fault+'/control','normal/control'])
        case=target/('001-'+fault+'-control')
        pending=target/'pending'
        # Intercept the real receipt before publication. A clean provisional verdict is mandatory.
        original=launch.close_run
        def challenge(*args,**kwargs):
            view=replay.verify_run(target,case,anchor,pending)
            require(view['proposed']==('accepted' if fault=='normal' else 'rejected-closed') and not view['launch'],'audit positive')
            def replace(file,data):
                file.unlink()
                launch.save(file,data,32768)
            hold=anchor/'001.hold'
            if key=='absent_hold':
                hold.unlink()
            elif key=='wrong_hold':
                replace(hold,{'generation':True,'id':ev.record(anchor/'batch')['id']})
            elif key in ('stale_done','master_receipt','batch_receipt'):
                launch.save(anchor/{'stale_done':'001.done','master_receipt':'002.start','batch_receipt':'complete'}[key],{})
            elif key in ('prior_refusal','original_conflict'):
                launch.save(case/('refusal.json' if key=='prior_refusal' else 'decision.json'),{})
            elif key in ('both_names','opposite'):
                launch.save(case/'rejected-closed',{})
                if key=='both_names':
                    launch.save(case/'accepted',{})
            elif key=='active':
                replace(anchor.parent/'anchor.index'/'active',{})
            elif key=='stale_start':
                data=ev.record(anchor/'001.start')
                data['batch']='0'*32
                replace(anchor/'001.start',data)
            elif key=='swap':
                replace(case/'owner.extra',(case/'owner.extra').read_bytes())
            else:
                received=ev.record(anchor/'001.receive',32768)
                if key=='bad_decimal':
                    path=case/'objects.tsv'
                    replace(path,path.read_bytes().replace(b'case_list\t8\t8',b'case_list\t08\t8'))
                elif key=='bad_full':
                    edit(case/'owner.err','retained=1','retained=2')
                elif key=='bad_ctx':
                    edit(case/'owner.err','ContextId(4)','ContextId(8)')
                elif key=='no_panic':
                    edit(case/'owner.err','RefCell already borrowed','RefCell already released')
                elif key=='false_main':
                    log=case/'parent.log'
                    ns=re.search(r'^cause=.*? ns=(\d+)',log.read_text(),re.M)[1]
                    begin=re.search(r'begin=(\d+)',log.read_text())[1]
                    for path in (log,case/'first.error'):
                        edit(path,' ns='+ns,' ns='+begin)
                elif key=='wrong_volume':
                    start=ev.record(anchor/'001.start')
                    start['launch']['volumes']['devices'][1]+=1
                    replace(anchor/'001.start',start)
                _,received['manifest'],received['identity']=ev.snapshot(case,pending)
                replace(anchor/'001.receive',received)
            offline=refused(lambda:replay.verify_run(target,case,anchor,pending),key)
            successor=refused(lambda:launch.next_run(target,anchor,2),key)
            live=refused(lambda:original(*args,**kwargs),key)
            require(offline==successor==live==expected,str((key,offline,successor,live)))
            report.append([key,offline,successor,live])
            raise ValueError('audit frozen')
        with patch.object(launch,'close_run',challenge):
            require(refused(lambda:launch.issue(target,anchor,1),key)=='audit frozen',key+' first difference '+str(launch._live[anchor].error))
        refused(lambda:launch.issue(target,anchor,2),key)
        require(not (target/'002-normal-control').exists(),'audit successor')
        close(target,anchor)
    for mode in ('control','layout'):
        for fault in ('full16','full'):
            key=f'{fault}-{mode}'
            target,anchor=fresh(key,[fault+'/'+mode])
            require(launch.issue(target,anchor,1)=='rejected-closed','clean full '+key)
            case=target/('001-'+key)
            require(replay.verify_run(target,case,anchor,case/'rejected-closed')['visible'],'full visible')
            tail=launch.finish(target,anchor)
            report.append([key,tail,(case/'owner.out').stat().st_size,(case/'owner.err').stat().st_size])
            close(target,anchor)
    target,anchor=fresh('concurrent',['normal/control','normal/layout'])
    from concurrent.futures import ThreadPoolExecutor
    def start():
        try:
            return launch.issue(target,anchor,1)
        except (ValueError,OSError):
            return 'frozen'
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts=[pool.submit(start) for _ in range(2)]
        require(sorted(job.result() for job in attempts)==['accepted','frozen'],'concurrent issue')
    require(len(list(target.glob('*/parent.log')))==1,'duplicate parent')
    refused(lambda:launch.issue(target,anchor,2),'reentry')
    close(target,anchor)
    launch.save(output/'publication.json',report,32768)
    print('publication',len(report),'observations',flush=True)


def boundaries(root,registry,output):
    wrong='/Library/Frameworks/Python.framework/Versions/3.11/bin/python3'
    scripts=Path(__file__).resolve().parent
    results=[]
    empty=output/'wrong-input'
    copy_inputs(root,empty)
    for name in ('capacity.csv','edges.csv','physical.csv','images.json'):
        (empty/name).unlink()
    original={p.name:ev.regular(p) for p in empty.iterdir()}
    for exe,flags in ((wrong,['-IB']),(sys.executable,['-IBO']),(sys.executable,['-B']),(sys.executable,['-I'])):
        for script,args in [('launch.py',[empty,output/'wrong-anchor','--audit']),
                            ('replay.py',[root,registry,output/'wrong-view'])]:
            proc=subprocess.run([exe,*flags,scripts/script,*args],capture_output=True)
            require(proc.returncode and b'CPython measurement identity' in proc.stderr and not (output/'wrong-anchor').exists()
                    and not (output/'wrong-view').exists(),'wrong interpreter '+str(proc.stderr[-200:]))
            results.append([exe,flags,script,proc.returncode,proc.stderr.decode().splitlines()[-1]])
    require(original=={p.name:ev.regular(p) for p in empty.iterdir()} and not (output/'wrong-anchor.index').exists(),'wrong runtime writes')
    for name in ('leaf','gpu-tests','parent'):
        (empty/name).unlink()
    for devices in ([1,1,1],[1,2,2],[1,2,3],[1,2,1],[1,1,2]):
        amounts=[385366016,38535168,262144]
        need=[sum(c for dev,c in zip(devices,amounts) if dev==i) for i in devices]
        for index in range(3):
            for delta in (-1,0,1):
                free=need.copy()
                free[index]+=delta
                if delta<0:
                    refused(lambda:budget.disk_plan(devices,free),'disk')
                else:
                    budget.disk_plan(devices,free)
                results.append([devices,free,delta])
    launch.save(output/'boundaries.json',results)
    print('runtime/disk boundaries',len(results),flush=True)


if __name__=='__main__':
    root,registry,output=map(Path,sys.argv[1:])
    budget.runtime(root)
    output.mkdir()
    predicate_tests(root,root/'001-normal-control',output)
    abi_mutations(root,output)
    challenges(root,registry,output)
    transactions(root,output)
    publication(root,output)
    boundaries(root,registry,output)
