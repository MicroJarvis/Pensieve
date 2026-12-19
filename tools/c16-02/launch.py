"""One launcher and one direct P. Reservations survive every ambiguous exit."""
import argparse
import ctypes
from contextlib import contextmanager
import threading
from dataclasses import dataclass, field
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
import semantics
import evidence as ev
from evidence import require, digest, read, encode, sha, record, CASES

TASK = Path('/private/tmp') / f'spirula-102-cpu-v3-{os.getuid()}'
STEPS = ('reserve','pending','startup','receive','decision','difference','rename','sync_source',
         'sync_target','completion','completion_sync','readback')


def sync(directory):
    fd = budget.perform('open', os.open, directory, os.O_RDONLY|os.O_DIRECTORY)
    with budget.managed(fd, lambda: os.close(fd)):
        budget.perform('fsync', os.fsync, fd)


def save(path, data, limit=16384):
    raw = data if isinstance(data,bytes) else encode(data)
    require(len(raw)<=limit, 'capacity '+path.name)
    with budget.opened(path, 'xb') as out:
        if budget.perform('write', out.write, raw) != len(raw):
            error = ValueError('partial record')
            budget.report(error, 'write')
            raise error
        budget.perform('flush', out.flush)
        budget.perform('fchmod', os.fchmod, out.fileno(), 0o400)
        budget.perform('fsync', os.fsync, out.fileno())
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
ACTIONS = ('operation open stat read write flush fchmod fsync close rename unlink mkdir parse '
           'verify spawn wait reap exit unresolved receive refusal output clock search').split()


@dataclass(slots=True)
class Failure:
    operation: str = ''
    stage: str = ''
    action: str = ''
    errno: int | None = None
    message: str = 'failure'

    def __str__(self):
        return self.message


@dataclass(slots=True)
class Session:
    pid: int
    root: Path
    batch: str
    ticket: tuple | None
    error: Failure | None = None
    secondary: Failure | None = None
    committed: int = 0
    pending: tuple | None = None
    operation: str = ''
    stage: str = ''
    slots: tuple = field(default_factory=lambda:(Failure(),Failure()))
    actions: int = 0
    refusal_attempted: bool = False
    refusal_action: str = ''
    refusal_errno: int | None = None
    seal: tuple | None = None
    propagating: BaseException | None = None
    work: semantics.Work | None = None

    def fail(self, error, action='operation'):
        self.ticket = None
        if self.propagating is error:
            return
        if self.error is None:
            self.propagating = error
            self.error = slot = self.slots[0]
        elif self.secondary is None:
            self.secondary = slot = self.slots[1]
        else:
            slot = None
        number = budget.error_number(error)
        self.actions |= 1 << ACTIONS.index(action)
        if self.stage == 'refusal' and not self.refusal_action:
            self.refusal_action, self.refusal_errno = action, number
        if slot is None:
            return
        slot.operation, slot.stage, slot.action, slot.errno = self.operation, self.stage, action, number
        try:
            if isinstance(error, OSError) and type(error.filename) is str:
                slot.stage = error.filename[-64:].rsplit('/',1)[-1]
            if isinstance(error, OSError) and type(error.strerror) is str:
                slot.message = f'[Errno {number}] '+error.strerror[:80]
                if type(error.filename) is str and len(error.filename)<=128:
                    slot.message = (slot.message+': '+repr(error.filename))[:128]
            elif error.args and type(error.args[0]) is str:
                slot.message = error.args[0][:128]
            else:
                slot.message = type(error).__name__[:64]
        except BaseException:
            slot.message = 'failure'

    def refuse(self, inject):
        # Only a directory created by this very operation, still pending.
        if self.pending is None:
            return
        directory, identity = self.pending
        self.stage = 'refusal'
        try:
            info = directory.lstat()
            if (info.st_dev, info.st_ino) != identity or directory.resolve() != directory:
                return
            if self.seal is None or directory.name[:4] != f'{self.committed+1:03}-':
                return
            if ev.regular(self.root/'pending') != self.seal or any((directory/name).exists() for name in ev.POST):
                return
            self.refusal_attempted = True
            if isinstance(inject, tuple):
                raise OSError(28, 'refusal not durable')
            save(directory/'refusal.json', {'first': str(self.error), 'generation': self.committed+1})
        except BaseException as later:
            if not self.refusal_action:
                self.fail(later, 'refusal')


_live = {}
_lock = threading.RLock()
_local = threading.local()
_prepare_failure = None


@contextmanager
def exclusive():
    with _lock:
        require(not getattr(_local, 'busy', False), 'operation in progress')
        _local.busy = True
        try:
            yield
        finally:
            _local.busy = False


def owner(root, registry):
    state = _live.get(registry)
    if state is None or state.pid != os.getpid() or state.root != root:
        budget.runtime()
        raise ValueError('unconfirmed instance')
    require(state.error is None, 'unconfirmed instance')
    return state


def session(root, registry, batch):
    state = owner(root, registry)
    require(state.batch == ev.sha(encode(batch)), 'unconfirmed instance')
    return state


@contextmanager
def operation(root, registry, name, inject):
    with exclusive():
        state = owner(root, registry)
        with budget.reporting(state):
            try:
                state.operation = name
                state.stage = 'runtime'
                ticket, state.ticket = state.ticket, None
                budget.runtime(root)
                budget.role_limits(root)
                state.stage = 'batch'
                with semantics.work_scope(batch=True, existing=state.work), semantics.work_scope():
                    yield state, ticket
            except BaseException as error:
                if state.error is None:
                    state.fail(error,'search' if isinstance(error,semantics.Interrupted) else 'operation')
                state.refuse(inject)
                raise
            finally:
                state.operation = ''
                state.propagating = None


@semantics.work_scope()
def next_run(root,registry,number):
    with _lock, budget.reporting(None):
        budget.runtime(root)
        batch, previous = ready(root, registry, number)
        state = session(root, registry, batch)
        require(state.ticket == (number, previous) and not state.operation, 'one-use grant')
        return batch, previous


def ready(root, registry, number):
    require(type(number) is int and 1<=number<=42,'generation range')
    if (root/'pending').exists():
        if (registry/'batch').exists() and number>1:
            batch=record(registry/'batch')
            directory=root/(f'{number-1:03}-'+batch['cases'][number-2].replace('/','-'))
            ev.judge(root,directory,registry,root/'pending',root)
        raise ValueError('frozen')
    batch,previous=ev.visible(root,registry,number-1,root)
    require(batch['authority'] in ('task','audit') and number<=len(batch['cases']),'batch authority')
    require(record(Path(batch['index'])/'active')==ev.claim(batch,registry),'task reservation')
    return batch,previous


def fault_at(inject,stage):
    if inject==stage or isinstance(inject,tuple) and inject[0]==stage:
        raise OSError('injected '+stage)


def close_run(root,directory,registry,original=None,controlled=False,inject=None):
    if controlled or original not in (None, root):
        budget.runtime(root)
        with budget.reporting(None):
            ev.judge(root, directory, registry, root/'pending', original or root, controlled)
        raise ValueError('challenge cannot publish')
    with operation(root, registry, 'close_run', inject) as (state, ticket):
        require(ticket is None and state.pending and state.pending[0] == directory, 'inactive reservation')
        return _close_run(root, directory, registry, state, inject)


def _close_run(root, directory, registry, state, inject):
    state.stage = 'generation'
    pending = root/'pending'
    number = int(directory.name.split('-', 1)[0])
    require(state.pending and state.pending[0] == directory and number == state.committed+1,
            'inactive reservation')
    def step(name):
        state.stage = name
        fault_at(inject, name)
    state.stage = 'judge'
    info = directory.lstat()
    require((info.st_dev, info.st_ino)==state.pending[1], 'pending identity')
    result,receive,identities=ev.judge(root,directory,registry,pending,root)
    batch=record(registry/'batch')
    state=session(root,registry,batch)
    require(state.ticket is None and state.committed==number-1,'inactive reservation')
    start=record(registry/f'{number:03}.start')
    anchor_ids={file.name:ev.regular(file) for file in registry.iterdir()}
    folder_id=directory.stat().st_ino
    decision={'receive':sha(encode(receive)),'result':result,'generation':number}
    seal_id=ev.regular(pending)
    step('decision')
    save(directory/'decision.json',decision)
    step('difference')
    save(directory/'difference.json',{'first':None})
    post_ids={file:ev.regular(directory/file) for file in ('decision.json','difference.json')}
    snapshot,manifest,actual=ev.snapshot(directory,pending)
    del snapshot
    require((manifest,actual)==(receive['manifest'],identities) and ev.build(root)==start['build'], 'post-validation change')
    require({p.name for p in directory.iterdir()} & ev.POST=={'decision.json','difference.json'}, 'submission conflict')
    require(record(directory/'difference.json')=={'first':None} and record(directory/'decision.json')==decision, 'unstable decision')
    step('rename')
    budget.perform('rename', move, pending, directory/result)
    state.pending = None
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
    require(directory.stat().st_ino==folder_id and all(ev.regular(registry/name)==identity for name,identity in anchor_ids.items()),'identity change')
    step('hold_delete')
    budget.perform('unlink', (registry/f'{number:03}.hold').unlink)
    step('hold_sync')
    sync(registry)
    step('hold_readback')
    current,previous=ev.visible(root,registry,number,root)
    require(current==batch and previous==sha(encode(done)) and ev.snapshot(directory,directory/result)[1:]==(manifest,identities),'final snapshot')
    require(all(ev.regular(registry/name)==i for name,i in anchor_ids.items() if not name.endswith('.hold')),'final identity')
    require(ev.regular(directory/result)==seal_id and ev.regular(dest)==done_id and directory.stat().st_ino==folder_id
            and all(ev.regular(directory/f)==identity for f,identity in post_ids.items()),'post identity')
    step('confirm')
    state.committed=number
    state.ticket=(number+1,previous)
    step('after_confirm')
    return result


def issue(root,registry,generation,inject=None):
    with operation(root, registry, 'issue', inject) as (state, ticket):
        state.stage = 'prefix'
        batch, previous = ready(root, registry, generation)
        session(root, registry, batch)
        require(ticket == (generation, previous) and generation == state.committed+1, 'one-use grant')
        state.stage = 'preflight'
        return _issue(root, registry, generation, batch, previous, inject, state)


def _issue(root,registry,generation,batch,previous,inject,state):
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
    state.stage = 'reserve'
    save(registry/f'{generation:03}.hold',{'generation':generation,'id':batch['id']})
    fault_at(inject,'reserve')
    budget.perform('mkdir', directory.mkdir)
    info = directory.lstat()
    state.pending = (directory, (info.st_dev, info.st_ino))
    state.stage = 'pending'
    sync(root)
    save(root/'pending',pre,8192)
    state.seal = ev.regular(root/'pending')
    fault_at(inject,'pending')
    save(directory/'source.id',ev.context(pre),64)
    save(registry/f'{generation:03}.start',start)
    fault_at(inject,'startup')
    state.stage = 'parent'
    with budget.opened(directory/'parent.log','xb') as log:
        parent = budget.perform('spawn', subprocess.Popen, args, cwd=directory, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, close_fds=True, env={})
        try:
            status = budget.perform('wait', parent.wait, timeout=36)
        except BaseException:
            try:
                budget.perform('reap', parent.wait)
            except BaseException:
                pass
            for action, cleanup in (('flush', log.flush), ('fsync', lambda: os.fsync(log.fileno()))):
                try:
                    budget.perform(action, cleanup)
                except BaseException:
                    pass
            state.stage = 'unresolved'
            try:
                save(directory/'unresolved.json',{'pid':parent.pid,'generation':generation,'frozen':True})
            except BaseException as later:
                if not state.actions & (1 << ACTIONS.index('unresolved')):
                    state.actions |= 1 << ACTIONS.index('unresolved')
                    if state.secondary is None:
                        state.fail(later,'unresolved')
            raise
        budget.perform('flush',log.flush)
        budget.perform('fsync',os.fsync,log.fileno())
    state.stage = 'receipt'
    receipt=dict(pid=parent.pid,status=status,end_ns=time.monotonic_ns(),name=fault,mode=mode,generation=generation)
    save(directory/'receipt.json',receipt,4096)
    image,raw,ids=ev.snapshot(directory,root/'pending')
    receive=dict(volumes=volumes,start=sha(encode(start)),receipt=receipt,manifest=raw,identity=ids)
    state.stage = 'physical'
    try:
        objects=ev.physical(root,image,pre)
        payload=''.join('%s\t%d\t%d\t%d\n'%(name,*item) for name,item in objects.items()).encode()
        save(directory/'objects.tsv',payload)
        body,identity=ev.capture(directory/'objects.tsv',16384)
        raw['objects.tsv']=[len(body),sha(body)]
        ids['objects.tsv']=identity
    except BaseException as error:
        state.fail(error,'verify')
        state.stage = 'receive'
        try:
            save(registry/f'{generation:03}.receive',receive,32768)
        except BaseException as later:
            if state.secondary is None:
                state.fail(later,'receive')
        raise
    state.stage = 'receive'
    save(registry/f'{generation:03}.receive',receive,32768)
    fault_at(inject,'receive')
    del image, raw, ids, receive, objects, payload, body
    return _close_run(root, directory, registry, state, inject)


def prepare(root,registry,cases,authority,grant=None,inject=None):
    global _prepare_failure
    with exclusive():
        _prepare_failure = None
        initial = Session(os.getpid(), root, '', None, operation='prepare',stage='identity')
        with budget.reporting(initial):
            try:
                initial.work = semantics.Work(semantics.BATCH_STEPS,1800)
                return _prepare(root, registry, cases, authority, grant, inject, initial)
            except BaseException as error:
                initial.fail(error)
                _prepare_failure = initial
                raise
            finally:
                initial.propagating = None


def _prepare(root,registry,cases,authority,grant,inject,initial):
    budget.role_limits(root)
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
        budget.perform('mkdir', index.mkdir, mode=0o700)
        sync(index.parent)
    batch=dict(id=secrets.token_hex(16),authority=authority,root=str(root),cases=cases,runtime=runtime,
               index=str(index),instance=secrets.token_hex(16),grant=grant_id)
    reservation=ev.claim(batch,registry)
    require(not (index/'active').exists(),'outstanding task')
    initial.stage = 'used'
    save(index/('used-'+grant_id),reservation)
    initial.stage = 'active'
    save(index/'active',reservation)
    fault_at(inject,'prepare')
    initial.stage = 'registry'
    budget.perform('mkdir',registry.mkdir,mode=0o700)
    sync(registry.parent)
    initial.stage = 'vectors'
    budget.vectors(root)
    save(root/'images.json',{str(root/name):digest(root/name) for name in ('parent','leaf')})
    batch['build']=ev.build(root)
    initial.stage = 'batch'
    save(registry/'batch',batch)
    _live[registry]=Session(os.getpid(),root,ev.sha(encode(batch)),(1,None),work=initial.work)
    return batch


def finish(root,registry,inject=None,deliver=None):
    with operation(root, registry, 'finish', inject) as (state, ticket):
        batch = record(registry/'batch')
        session(root, registry, batch)
        index = Path(batch['index'])
        state.stage = 'prefix'
        n=len(batch['cases'])
        _,last=ev.visible(root,registry,n,root)
        require(ticket==(n+1,last) and state.committed==n,'incomplete batch')
        require(record(index/'active')==ev.claim(batch,registry),'missing active')
        result={'id':batch['id'],'last':last,'instance':batch['instance']}
        state.stage = 'batch_write'
        fault_at(inject,state.stage)
        save(registry/'complete',result)
        save(index/batch['id'],{'registry':str(registry),'completion':last})
        receipt_ids={path:ev.regular(path) for path in (registry/'complete',index/batch['id'])}
        state.stage = 'batch_readback'
        fault_at(inject,state.stage)
        require(record(registry/'complete')==result,'batch receipt')
        state.stage = 'active_delete'
        fault_at(inject,state.stage)
        budget.perform('unlink', (index/'active').unlink)
        state.stage = 'active_sync'
        fault_at(inject,state.stage)
        sync(index)
        state.stage = 'active_readback'
        fault_at(inject,state.stage)
        require(not (index/'active').exists() and record(index/batch['id'])['completion']==last,'batch readback')
        ev.visible(root,registry,n,root,True)
        require(all(ev.regular(path)==identity for path,identity in receipt_ids.items()),'changed batch receipt')
        state.stage = 'handoff'
        fault_at(inject,state.stage)
        if deliver is not None:
            budget.perform('output', deliver, result)
        del _live[registry]
        return result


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
        result = issue(root,registry,i)
        try:
            print(i,case,result,flush=True)
        except BaseException as error:
            with _lock:
                state = owner(root,registry)
                state.operation, state.stage = 'issue', 'output'
                state.fail(error,'output')
                state.propagating = None
            raise
    finish(root,registry,deliver=lambda result:print('returned',encode(result).decode().strip(),flush=True))


if __name__=='__main__':
    main()
