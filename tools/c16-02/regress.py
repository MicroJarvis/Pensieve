"""CPU-only contradictions against both admission and offline review."""
import json
import re
import shutil
import struct
import sys
from pathlib import Path

import budget
import launch
import replay
from launch import require


def refused(action, name):
    try:
        action()
    except (ValueError, OSError, KeyError, IndexError) as error:
        return str(error)[:200]
    raise AssertionError('unexpected acceptance: '+name)


def frozen(root):
    require((root/'pending').is_file(), 'lost pending')
    result = refused(lambda: launch.issue(root, {}, 99, 'control', 'normal'), 'successor')
    require(result == 'frozen', 'successor entered')


def copy_inputs(root, stage):
    stage.mkdir()
    for path in root.iterdir():
        if path.is_file():
            if path.name in ('parent','leaf','gpu-tests'):
                (stage/path.name).hardlink_to(path)
            else:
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


def mutations(root, output):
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
        case=output/name
        copy_inputs(root,case)
        source=root/origins.get(name,'002-normal-layout')
        directory=case/source.name
        shutil.copytree(source,directory)
        seal=directory/('accepted' if (directory/'accepted').exists() else 'rejected-closed')
        seal.rename(case/'pending')
        record=json.loads((directory/'receipt.json').read_text())
        replay.verify_run(case,directory,record,case/'pending')
        proof=directory/'owner.proof'
        if name in edits:
            file,old,new=edits[name]
            path=directory/file
            text=path.read_text()
            require(old in text,name)
            path.write_text(text.replace(old,new,1))
        elif name=='missing_proof':
            proof.unlink()
        elif name in ('missing_lock','bad_proof_tail','wrong_lock_ref','double_mutation'):
            data=bytearray(proof.read_bytes())
            if name=='bad_proof_tail':
                data[-1]=1
            elif name=='missing_lock':
                struct.pack_into('<Q',data,(93+4)*128+24,0)
            else:
                struct.pack_into('<Q',data,(93+154)*128+56,7)
                if name=='double_mutation':
                    change_event(directory/'owner.out','changed_ref')
            proof.write_bytes(data)
        else:
            change_event(directory/'owner.out',name)
        result = refused(lambda: launch.close_run(case,directory,record['status'],record['pid'],
                         record['name'],record['mode'],record['generation']), name)
        frozen(case)
        offline = refused(lambda: replay.verify_run(case,directory,record,case/'pending'),name)
        require(result==offline, 'different first rejection')
        print(name,'frozen',result)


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
            binding['files']['abi.txt']=launch.digest(case/'abi.txt')
            binding['logs'][match.stem]=launch.digest(match)
        record.write_text(json.dumps(binding))
        live=refused(lambda:budget.preflight(case),key)
        offline=refused(lambda:budget.check_abi(case),key)
        require(live==offline,key)
        print('abi',key,'refused',live)


def write_failure(root, output):
    case = output/'proof-write-failure'
    copy_inputs(root,case)
    files = {str(case/name):launch.digest(case/name) for name in ('parent','leaf')}
    (case/'images.json').write_text(json.dumps(files))
    result=refused(lambda:launch.issue(case,files,1,'layout','proof-fail',['proof-fail/layout']), 'write failure')
    frozen(case)
    folder=case/'001-proof-fail-layout'
    state=(folder/'owner.state').read_text()
    require('proof_failed=Some(9)' in state and 'retained=0 dropped=1' in state, 'real bad descriptor')
    record=json.loads((folder/'receipt.json').read_text())
    offline=refused(lambda:replay.verify_run(case,folder,record,case/'pending'),'missing terminal')
    require(result==offline and 'proof tail' in result, 'unrelated refusal')
    print('proof write EBADF frozen',result)


if __name__ == '__main__':
    root, output = map(lambda path: Path(path).resolve(),sys.argv[1:])
    output.mkdir()
    mutations(root,output)
    abi_mutations(root,output)
    write_failure(root,output)
