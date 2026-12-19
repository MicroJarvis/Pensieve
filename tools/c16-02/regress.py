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
    shutil.copytree(root,sandbox,copy_function=shutil.copyfile)
    test=output/'challenge'
    shutil.copytree(registry,test,copy_function=shutil.copyfile)
    batch=ev.record(test/'batch')
    batch['authority']='challenge'
    (test/'batch').write_bytes(ev.encode(batch))
    results=[]

    def probe(name,number=2,field=None,mutation=None):
        directory=next(sandbox.glob(f'{number:03}-*'))
        source=root/directory.name
        seal=directory/next(n for n in ev.TERMINALS if (directory/n).exists())
        pending=sandbox/'pending'
        seal.rename(pending)
        for n in ('decision.json','difference.json'):
            (directory/n).unlink()
        require(replay.verify_run(sandbox,directory,registry,pending,root)==(seal.name,False),'positive baseline')
        if field:
            edit(directory/field[0],*field[1:])
        if mutation:
            mutation(directory)
        before=ev.snapshot(directory,pending)[1]
        for controlled,anchor in ((False,registry),(True,test)):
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
            require(ev.read(directory/'refusal.json')['first']==first and pending.exists(),'first difference')
            require(before==ev.snapshot(directory,pending)[1],'changed prefix')
            require(refused(lambda:launch.issue(sandbox,anchor,number+1),name)=='frozen','successor')
            results.append([name,number,'controlled' if controlled else 'original',first,second,'pending'])
            (directory/'refusal.json').unlink()
            if controlled:
                shutil.copyfile(registry/reception,test/reception)
        pending.unlink()
        shutil.rmtree(directory)
        shutil.copytree(source,directory,copy_function=shutil.copyfile)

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
            edit(f,re.findall(r'ns=\d+',body)[-1],'ns='+re.search(r'pre_exit=(\d+)',body)[1])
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
    with (output/'contradictions.csv').open('x') as f:
        csv.writer(f).writerows(results)
    print('both entry points frozen',len(results)//2,'original + controlled',flush=True)
    shutil.rmtree(sandbox)
    shutil.rmtree(test)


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
        try:
            launch.issue(case,case,2)
        except ValueError as error:
            require(str(error) == "frozen", reason)
        else:
            raise ValueError("unsafe continuation")
        launch.save(case/"refused", {"test":reason,"next_run":"frozen"})


    launch.save(output/'launcher.json',{p.name:'frozen' for p in output.iterdir() if (p/'refused').exists()})


def transactions(root,output):
    for stage in (*launch.STEPS,'proof-fail','first-fail','collision','second'):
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
            require(replay.verify_run(case,d,anchor,d/'rejected-closed')==('rejected-closed',True),'secondary proof')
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
                    require(refused(lambda:replay.verify_run(case,d,anchor,case/'pending'),stage)==reason,'EBADF mismatch')
                else:
                    require(reason in (stage,'injected '+stage),'injection not reached '+stage+' '+reason)
            refused(lambda:launch.issue(case,anchor,2),stage)
            require(not (case/'002-normal-control').exists(),'successor created')
        print('transaction',stage,'closed' if stage=='first-fail' else 'frozen',flush=True)
        for name in ('leaf','parent','gpu-tests'):
            (case/name).unlink()


if __name__=='__main__':
    root,registry,output=map(Path,sys.argv[1:])
    output.mkdir()
    predicate_tests(root,root/'001-normal-control',output)
    abi_mutations(root,output)
    challenges(root,registry,output)
    transactions(root,output)
