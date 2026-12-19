"""One launcher and one direct P. Reservations survive every ambiguous exit."""
import argparse
import ctypes
import threading
from dataclasses import dataclass
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

if __name__=='__main__':
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import budget
import evidence as ev
from evidence import require, digest, read, encode, sha, record, CASES

TASK = Path('/private/tmp') / f'spirula-102-cpu-v3-{os.getuid()}'
STEPS = ('reserve','pending','startup','receive','decision','difference','rename','sync_source',
         'sync_target','completion','completion_sync','readback')


def sync(directory):
    fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path,data,limit=16384):
    raw=data if isinstance(data,bytes) else encode(data)
    require(len(raw)<=limit, 'capacity '+path.name)
    with path.open('xb') as out:
        require(out.write(raw)==len(raw),'partial record')
        out.flush()
        os.fchmod(out.fileno(),0o400)
        os.fsync(out.fileno())
    sync(path.parent)
    require(ev.capture(path,limit)[0]==raw,'record readback')


def move(source,target):
    require(source.stat().st_dev==target.parent.stat().st_dev,'volume')
    # Darwin renamex_np with RENAME_EXCL atomically rejects target replacement.
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.renamex_np(os.fsencode(source),os.fsencode(target),4):
        raise OSError(ctypes.get_errno(),'exclusive rename')


# Only this process can consume a successful return. Disk state alone
# never recreates the capability after interruption, fork or restart.
@dataclass
class Session:
    pid: int
    root: Path
    batch: bytes
    ticket: tuple | None
    error: BaseException | None = None
    secondary: BaseException | None = None
    committed: int = 0


_live = {}
_lock = threading.RLock()


def session(root,registry,batch):
    state=_live.get(registry)
    require(state is not None and state.pid==os.getpid() and state.root==root and state.batch==encode(batch)
            and state.error is None,'unconfirmed instance')
    return state


def freeze(registry,primary,directory=None,secondary=False):
    state=_live.get(registry)
    if state is None or state.pid!=os.getpid() or state.error is not None:
        return
    state.ticket=None
    state.error=primary
    try:
        if directory is None or not directory.is_dir():
            return
        if secondary:
            raise OSError('refusal not durable')
        save(directory/'refusal.json',{'first':str(primary)[:256],'generation':int(directory.name[:3])})
    except BaseException as later:
        state.secondary=later
        primary.add_note('persistence: '+str(later)[:256])


def next_run(root,registry,number):
    budget.runtime(root)
    require(type(number) is int and 1<=number<=42,'generation range')
    if (root/'pending').exists():
        if (registry/'batch').exists() and number>1:
            batch,_=ev.phase(root,registry,number-1,root,True)
            directory=root/(f'{number-1:03}-'+batch['cases'][number-2].replace('/','-'))
            ev.judge(root,directory,registry,root/'pending',root)
        raise ValueError('frozen')
    batch,previous=ev.visible(root,registry,number-1,root)
    require(batch['authority'] in ('task','audit') and number<=len(batch['cases']),'batch authority')
    state=session(root,registry,batch)
    require(state.ticket==(number,previous),'one-use grant')
    require(record(Path(batch['index'])/'active')==ev.claim(batch,registry),'task reservation')
    return batch,previous


def fault_at(inject,stage):
    if inject==stage or isinstance(inject,tuple) and inject[0]==stage:
        raise OSError('injected '+stage)


def close_run(root,directory,registry,original=None,controlled=False,inject=None):
    with _lock:
        return _close_run(root,directory,registry,original,controlled,inject)


def _close_run(root,directory,registry,original,controlled,inject):
    budget.runtime(root)
    pending=root/'pending'
    number=int(directory.name.split('-',1)[0])
    def step(name):
        fault_at(inject,name)
    try:
        result,receive,identities=ev.judge(root,directory,registry,pending,original or root,controlled)
        require(not controlled and original in (None,root),'challenge cannot publish')
        batch=record(registry/'batch')
        state=session(root,registry,batch)
        require(state.ticket is None and state.committed==number-1,'inactive reservation')
        start=record(registry/f'{number:03}.start')
        anchor_ids={file:ev.regular(file) for file in registry.iterdir()}
        folder_id=directory.stat().st_ino
        decision={'receive':sha(encode(receive)),'result':result,'generation':number}
        seal_id=ev.regular(pending)
        step('decision')
        save(directory/'decision.json',decision)
        step('difference')
        save(directory/'difference.json',{'first':None})
        post_ids={file:ev.regular(directory/file) for file in ('decision.json','difference.json')}
        _,manifest,actual=ev.snapshot(directory,pending)
        require((manifest,actual)==(receive['manifest'],identities) and ev.build(root)==start['build'], 'post-validation change')
        require({p.name for p in directory.iterdir()} & ev.POST=={'decision.json','difference.json'}, 'submission conflict')
        require(record(directory/'difference.json')=={'first':None} and record(directory/'decision.json')==decision, 'unstable decision')
        step('rename')
        move(pending,directory/result)
        step('sync_source')
        sync(root)
        step('sync_target')
        sync(directory)
        done={'batch':start['batch'],'decision':sha(encode(decision)),'generation':number,
              'seal':sha(encode(start['launch'])),'result':result,'previous':start['previous']}
        step('completion')
        dest=registry/f'{number:03}.done'
        save(dest,done)
        done_id=ev.regular(dest)
        step('completion_sync')
        sync(registry)
        step('readback')
        require(record(dest)==done,'completion readback')
        step('last_snapshot')
        require(ev.snapshot(directory,directory/result)[1:]==(manifest,identities),'post-rename change')
        require(directory.stat().st_ino==folder_id and all(ev.regular(f)==identity for f,identity in anchor_ids.items()),'identity change')
        step('hold_delete')
        (registry/f'{number:03}.hold').unlink()
        step('hold_sync')
        sync(registry)
        step('hold_readback')
        current,previous=ev.visible(root,registry,number,root)
        require(current==batch and previous==sha(encode(done)) and ev.snapshot(directory,directory/result)[1:]==(manifest,identities),'final snapshot')
        require(all(ev.regular(f)==i for f,i in anchor_ids.items() if not f.name.endswith('.hold')),'final identity')
        require(ev.regular(directory/result)==seal_id and ev.regular(dest)==done_id and directory.stat().st_ino==folder_id
                and all(ev.regular(directory/f)==identity for f,identity in post_ids.items()),'post identity')
        step('confirm')
        state.committed=number
        state.ticket=(number+1,previous)
        step('after_confirm')
        return result
    except BaseException as error:
        if original is None and not controlled:
            freeze(registry,error,directory,isinstance(inject,tuple))
        raise


def issue(root,registry,generation,inject=None):
    budget.runtime(root)
    with _lock:
        try:
            batch,previous=next_run(root,registry,generation)
            state=session(root,registry,batch)
            state.ticket=None
            return _issue(root,registry,generation,batch,previous,inject)
        except BaseException as error:
            freeze(registry,error)
            raise


def _issue(root,registry,generation,batch,previous,inject):
    cases=batch['cases']
    fault,mode=cases[generation-1].split('/')
    free,_=budget.preflight(root)
    volumes=budget.volumes(root,registry,Path(batch['index']))
    free,external,_=volumes['free']
    same=volumes['devices'][0]==volumes['devices'][1]
    directory=root/f'{generation:03}-{fault}-{mode}'
    require(len(os.fsencode(directory/'rejected-closed'))<256 and str(root).isascii() and not any(c.isspace() for c in str(root)),'path limit')
    ev.case_shape(cases)
    budget.check_object('csv_fields',1,1,ev.csv_width(root))
    args,vectors,size=ev.argv(root,mode,fault,generation)
    build=ev.build(root)
    require(build==batch['build'],'changed build')
    pre=dict(volumes=volumes,cut=ev.cutpoints(fault),runtime_id=sha(encode(batch['runtime'])),batch=batch['id'],binding=digest(root/'binding.json'),generation=generation,cwd=str(directory),disk=free,
             registry_disk=external,same_volume=same,files=read(root/'images.json'),fault=fault,mode=mode,cases=cases,
             P_env='',widths=[6,7,4],start_ns=time.monotonic_ns(),**vectors)
    require(0<=pre['start_ns']<2**64-36000000000,'launcher clock')
    start={'batch':batch['id'],'previous':previous,'launch':pre,'build':build}
    save(registry/f'{generation:03}.hold',{'generation':generation,'id':batch['id']})
    fault_at(inject,'reserve')
    directory.mkdir()
    sync(root)
    save(root/'pending',pre,8192)
    fault_at(inject,'pending')
    save(directory/'source.id',ev.context(pre),64)
    save(registry/f'{generation:03}.start',start)
    fault_at(inject,'startup')
    with (directory/'parent.log').open('xb') as log:
        with subprocess.Popen(args,cwd=directory,stdin=subprocess.DEVNULL,stdout=log,
                              stderr=subprocess.STDOUT,close_fds=True,env={}) as parent:
            try:
                status=parent.wait(timeout=36)
            except subprocess.TimeoutExpired:
                parent.wait()
                save(directory/'unresolved.json',{'pid':parent.pid,'generation':generation,'frozen':True})
                raise ValueError('parent deadline exceeded')
        log.flush()
        os.fsync(log.fileno())
    receipt=dict(pid=parent.pid,status=status,end_ns=time.monotonic_ns(),name=fault,mode=mode,generation=generation)
    save(directory/'receipt.json',receipt,4096)
    image,raw,ids=ev.snapshot(directory,root/'pending')
    receive=dict(volumes=volumes,start=sha(encode(start)),receipt=receipt,manifest=raw,identity=ids)
    try:
        objects=ev.physical(root,image,pre)
        payload=''.join('%s\t%d\t%d\t%d\n'%(name,*item) for name,item in objects.items()).encode()
        save(directory/'objects.tsv',payload)
        body,identity=ev.capture(directory/'objects.tsv',16384)
        raw['objects.tsv']=[len(body),sha(body)]
        ids['objects.tsv']=identity
    except Exception as error:
        save(registry/f'{generation:03}.receive',receive,32768)
        freeze(registry,error,directory)
        raise
    save(registry/f'{generation:03}.receive',receive,32768)
    fault_at(inject,'receive')
    return close_run(root,directory,registry,inject=inject)


def prepare(root,registry,cases,authority,grant=None,inject=None):
    runtime=budget.runtime(root)
    require(root==root.resolve() and registry==registry.resolve() and not registry.is_relative_to(root)
            and not root.is_relative_to(registry) and not (root/'pending').exists(),'frozen')
    require(0<len(cases)<=42 and all(tuple(v.split('/')) in budget.BRANCHES for v in cases),'whitelist')
    require(authority=='audit' or cases==CASES,'formal cases')
    budget.preflight(root)
    require(authority in ('task','audit') and not registry.exists() and registry not in _live,'registry collision')
    index=TASK if authority=='task' else registry.parent/(registry.name+'.index')
    require(len(_live)<128,'session capacity')
    if authority=='task':
        require(grant is not None and grant.parent==index and index.is_dir(),'independent task grant')
        authorization=record(grant)
        require(re.fullmatch('[0-9a-f]{64}',authorization['handoff']) and re.fullmatch('ctx_[0-9a-f]{12}',authorization['dispatch'])
                and re.fullmatch('[0-9a-f]{32}',authorization['prior']) and
                grant.name=='grant-'+authorization['prior'] and
                {p.name for p in index.iterdir()}==set(authorization['history'])|{grant.name} and
                len(authorization['history'])<=128 and authorization['prior'] in authorization['history'] and
                all(re.fullmatch('(?:[0-9a-f]{32}|used-[0-9a-f]{64}|grant-[0-9a-f]{32})',name)
                    and digest(index/name)==value for name,value in authorization['history'].items()),'task history')
        prior=record(index/authorization['prior'])
        require(authorization['tail']==digest(Path(prior['registry'])/'042.done'),'prior tail')
        require(authorization['task']=='102' and authorization['registry']==str(registry)
                and authorization['root']==str(root) and authorization['binding']==digest(root/'binding.json')
                and authorization['runtime']==sha(encode(runtime)) and authorization['previous']==digest(index/authorization['prior'])
                and authorization['tail']==record(index/authorization['prior'])['completion'],'history or authorization')
        grant_id=digest(grant)
    else:
        require(not index.exists(),'audit restart')
        grant_id=secrets.token_hex(32)
    budget.volumes(root,registry.parent,index if authority=='task' else index.parent)
    if authority=='audit':
        index.mkdir(mode=0o700)
        sync(index.parent)
    batch=dict(id=secrets.token_hex(16),authority=authority,root=str(root),cases=cases,runtime=runtime,
               index=str(index),instance=secrets.token_hex(16),grant=grant_id)
    reservation=ev.claim(batch,registry)
    require(not (index/'active').exists(),'outstanding task')
    save(index/('used-'+grant_id),reservation)
    save(index/'active',reservation)
    fault_at(inject,'prepare')
    registry.mkdir(mode=0o700)
    sync(registry.parent)
    budget.vectors(root)
    save(root/'images.json',{str(root/name):digest(root/name) for name in ('parent','leaf')})
    batch['build']=ev.build(root)
    save(registry/'batch',batch)
    _live[registry]=Session(os.getpid(),root,encode(batch),(1,None))
    return batch


def finish(root,registry,inject=None):
    budget.runtime(root)
    batch=record(registry/'batch')
    index=Path(batch['index'])
    state=session(root,registry,batch)
    with _lock:
        try:
            n=len(batch['cases'])
            _,last=ev.visible(root,registry,n,root)
            require(state.ticket==(n+1,last) and state.committed==n,'incomplete batch')
            state.ticket=None
            require(record(index/'active')==ev.claim(batch,registry),'missing active')
            result={'id':batch['id'],'last':last,'instance':batch['instance']}
            fault_at(inject,'batch_write')
            save(registry/'complete',result)
            save(index/batch['id'],{'registry':str(registry),'completion':last})
            receipt_ids={path:ev.regular(path) for path in (registry/'complete',index/batch['id'])}
            fault_at(inject,'batch_readback')
            require(record(registry/'complete')==result,'batch receipt')
            fault_at(inject,'active_delete')
            (index/'active').unlink()
            fault_at(inject,'active_sync')
            sync(index)
            fault_at(inject,'active_readback')
            require(not (index/'active').exists() and record(index/batch['id'])['completion']==last,'batch readback')
            ev.visible(root,registry,n,root,True)
            require(all(ev.regular(path)==identity for path,identity in receipt_ids.items()),'changed batch receipt')
            fault_at(inject,'handoff')
            del _live[registry]
            return result
        except BaseException as error:
            freeze(registry,error,root/(f"{len(batch['cases']):03}-"+batch['cases'][-1].replace('/','-')),isinstance(inject,tuple))
            raise


def main():
    budget.runtime()
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('registry',type=Path)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--grant',type=Path)
    args=parser.parse_args()
    root,registry=args.root,args.registry
    prepare(root,registry,CASES,'audit' if args.audit else 'task',args.grant)
    for i,case in enumerate(CASES,1):
        print(i,case,issue(root,registry,i),flush=True)
    print('returned',encode(finish(root,registry)).decode().strip(),flush=True)


if __name__=='__main__':
    main()
