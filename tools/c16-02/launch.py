"""One launcher and one direct P. Reservations survive every ambiguous exit."""
import argparse
import ctypes
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

if __name__=='__main__':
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


def next_run(root,registry,number):
    require(not (root/'pending').exists(),'frozen')
    batch,previous=ev.chain(root,registry,number-1,root)
    require(batch['authority'] in ('task','audit') and number<=len(batch['cases']), 'batch authority')
    if batch['authority']=='task':
        require(record(TASK/'active')=={'registry':str(registry),'root':str(root)}, 'task reservation')
    expected={'batch'} | {f'{i:03}.{ext}' for i in range(1,number) for ext in ('start','receive','done')}
    require({p.name for p in registry.iterdir()}==expected,'frozen')
    require({p.name for p in root.iterdir() if p.is_dir()}=={
        f'{i:03}-'+case.replace('/','-') for i,case in enumerate(batch['cases'][:number-1],1)}, 'generation gap')
    return batch,previous


def close_run(root,directory,registry,original=None,controlled=False,inject=None):
    pending=root/'pending'
    number=int(directory.name.split('-',1)[0])
    def step(name):
        if inject==name:
            raise OSError('injected '+name)
    try:
        require(pending.is_file(),'missing pending')
        require(not any((directory/n).exists() for n in ev.POST),'terminal conflict')
        result,receive,identities=ev.judge(root,directory,registry,pending,original or root,controlled)
        require(not controlled and original in (None,root),'challenge cannot publish')
        batch=record(registry/'batch')
        if batch['authority']=='task':
            require(record(TASK/'active')=={'registry':str(registry),'root':str(root)}, 'task reservation')
        require({p.name for p in registry.iterdir()}=={'batch'} |
                {f'{i:03}.{ext}' for i in range(1,number) for ext in ('start','receive','done')} |
                {f'{number:03}.{ext}' for ext in ('start','receive','hold')}, 'outstanding generation')
        start=record(registry/f'{number:03}.start')
        require(record(registry/f'{number:03}.hold')=={'generation':number,'id':batch['id']},'missing reservation')
        require(not (registry/f'{number:03}.done').exists(),'already complete')
        decision={'receive':sha(encode(receive)),'result':result,'generation':number}
        step('decision')
        save(directory/'decision.json',decision)
        step('difference')
        save(directory/'difference.json',{'first':None})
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
        step('completion_sync')
        sync(registry)
        step('readback')
        require(record(dest)==done,'completion readback')
        require(ev.snapshot(directory,directory/result)[1]==manifest,'post-rename change')
        (registry/f'{number:03}.hold').unlink()
        sync(registry)
        return result
    except Exception as error:
        failure=directory/'refusal.json'
        if not failure.exists():
            save(failure,{'first':str(error)[:256],'generation':number})
        raise


def available(path):
    stat=os.statvfs(path)
    return stat.f_bavail*stat.f_frsize


def issue(root,registry,generation,inject=None):
    batch,previous=next_run(root,registry,generation)
    cases=batch['cases']
    fault,mode=cases[generation-1].split('/')
    free,_=budget.preflight(root)
    external=available(registry)
    same=root.stat().st_dev==registry.stat().st_dev
    require(external>=budget.REGISTRY_DISK and free>=budget.DISK+same*budget.REGISTRY_DISK,'disk')
    directory=root/f'{generation:03}-{fault}-{mode}'
    require(len(os.fsencode(directory/'rejected-closed'))<256 and str(root).isascii() and not any(c.isspace() for c in str(root)),'path limit')
    ev.case_shape(cases)
    budget.check_object('csv_fields',1,1,ev.csv_width(root))
    args,vectors,size=ev.argv(root,mode,fault,generation)
    build=ev.build(root)
    require(build==batch['build'],'changed build')
    pre=dict(batch=batch['id'],binding=digest(root/'binding.json'),generation=generation,cwd=str(directory),disk=free,
             registry_disk=external,same_volume=same,files=read(root/'images.json'),fault=fault,mode=mode,cases=cases,
             P_env='',widths=[6,7,4],start_ns=time.monotonic_ns(),**vectors)
    start={'batch':batch['id'],'previous':previous,'launch':pre,'build':build}
    save(registry/f'{generation:03}.hold',{'generation':generation,'id':batch['id']})
    if inject=='reserve':
        raise OSError(inject)
    directory.mkdir()
    sync(root)
    save(root/'pending',pre,8192)
    if inject=='pending':
        raise OSError(inject)
    save(directory/'source.id',ev.context(pre),64)
    save(registry/f'{generation:03}.start',start)
    if inject=='startup':
        raise OSError(inject)
    with (directory/'parent.log').open('xb') as log:
        with subprocess.Popen(args,cwd=directory,stdin=subprocess.DEVNULL,stdout=log,
                              stderr=subprocess.STDOUT,close_fds=True,env={}) as parent:
            try:
                status=parent.wait(timeout=36)
            except subprocess.TimeoutExpired:
                save(directory/'unresolved.json',{'pid':parent.pid,'generation':generation,'frozen':True})
                parent.wait()
                raise ValueError('parent deadline exceeded')
        log.flush()
        os.fsync(log.fileno())
    receipt=dict(pid=parent.pid,status=status,end_ns=time.monotonic_ns(),name=fault,mode=mode,generation=generation)
    save(directory/'receipt.json',receipt,4096)
    image,raw,ids=ev.snapshot(directory,root/'pending')
    receive=dict(start=sha(encode(start)),receipt=receipt,manifest=raw,identity=ids)
    try:
        objects=ev.physical(root,image,pre)
        payload=''.join('%s\t%d\t%d\t%d\n'%(name,*item) for name,item in objects.items()).encode()
        save(directory/'objects.tsv',payload)
        body,identity=ev.capture(directory/'objects.tsv',16384)
        raw['objects.tsv']=[len(body),sha(body)]
        ids['objects.tsv']=identity
    except Exception as error:
        save(registry/f'{generation:03}.receive',receive,32768)
        save(directory/'refusal.json',{'first':str(error)[:256],'generation':generation})
        raise
    save(registry/f'{generation:03}.receive',receive,32768)
    if inject=='receive':
        raise OSError(inject)
    return close_run(root,directory,registry,inject=inject)


def prepare(root,registry,cases,authority):
    require(root==root.resolve() and registry==registry.resolve() and not registry.is_relative_to(root)
            and not root.is_relative_to(registry) and not (root/'pending').exists(),'frozen')
    require(0<len(cases)<=42 and all(tuple(v.split('/')) in budget.BRANCHES for v in cases),'whitelist')
    require(authority=='audit' or cases==CASES,'formal cases')
    budget.preflight(root)
    require(authority in ('task','audit') and not registry.exists(), 'registry collision')
    if authority=='task':
        require(record(TASK/'active')=={'registry':str(registry),'root':str(root)}, 'task reservation')
    registry.mkdir(mode=0o700)
    sync(registry.parent)
    budget.vectors(root)
    save(root/'images.json',{str(root/name):digest(root/name) for name in ('parent','leaf')})
    batch=dict(id=secrets.token_hex(16),authority=authority,root=str(root),cases=cases,build=ev.build(root))
    save(registry/'batch',batch)
    return batch


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('registry',type=Path)
    parser.add_argument('--audit',action='store_true')
    args=parser.parse_args()
    require(not sys.flags.optimize and sys.implementation.name=='cpython','interpreter')
    root,registry=args.root,args.registry
    # The task reservation spans batches and roots. A dead launcher leaves it held.
    if not args.audit:
        TASK.mkdir(mode=0o700,exist_ok=True)
        require(TASK.resolve()==TASK and TASK.stat().st_uid==os.getuid(),'task registry')
        save(TASK/'active',{'registry':str(registry),'root':str(root)})
    batch=prepare(root,registry,CASES,'audit' if args.audit else 'task')
    for i,case in enumerate(CASES,1):
        print(i,case,issue(root,registry,i),flush=True)
    _,last=ev.chain(root,registry,len(CASES),root)
    if not args.audit:
        save(TASK/batch['id'],{'registry':str(registry),'completion':last})
        (TASK/'active').unlink()
        sync(TASK)


if __name__=='__main__':
    main()
