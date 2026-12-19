"""Acceptance predicates shared by the launcher and offline reader."""
import re
import struct
from collections import Counter

from budget import bounded


LABELS = ['held', 'handoff'] * 3 + ['peak', 'unwind']
RETRIES = [18, 18, 19, 20, 20, 21, 21, 22, 22]


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def one(text, pattern):
    rows = re.findall('^' + pattern + '$', text, re.MULTILINE)
    check(len(rows) == 1, pattern[:42])
    return rows[0]


def expected_phases(group):
    # (phase, ticket or readback id, resource shape, submission ids)
    if group == 'cpu':
        tickets = []
        for phase, ticket in [(0,18),(1,18),(0,19),(1,19),(2,18),(2,19),
                              (2,18),(2,18),(3,18),(2,19),(3,19),(4,0)]:
            if phase == 1:
                tickets.append(ticket)
            if phase == 3:
                tickets.remove(ticket)
            yield phase, ticket, 'empty', tuple(tickets)
        return
    for ticket in ([20,21] if group == 'owner' else [22]):
        readback = 3 + (ticket - 20) * 4
        yield 0, ticket, 'pending', ()
        for phase in (1,2,4,7,4,4,2,4,4):
            key = readback if phase == 7 else ticket if phase in (1,2) else 0
            yield phase, key, 'held', (ticket,)
        if ticket == 22:
            yield 5, 0, 'held', (ticket,)
            yield 6, 0, 'lost', ()
            for _ in range(4):
                yield 4, 0, 'lost', ()
            return
        yield 2, ticket, 'held', (ticket,)
        shape = 'ready' if ticket == 20 else 'late'
        yield 3, ticket, shape, ()
        for phase in ([4,7,4,7] if ticket == 20 else [7]):
            yield phase, readback if phase == 7 else 0, shape, ()
        for shape in ('empty','leased','empty'):
            yield 4, 0, shape, ()


def ledger(group, events, snapshots):
    expected = list(expected_phases(group))
    check(len(snapshots) == len(expected), 'missing locked phase')
    ctx = 3 if group == 'cpu' else 4
    check(events[0][4:6] == [ctx, 1], 'window identity')
    check([r[4:6] for r in events if r[3] & 65535 == 404] ==
          [[ticket, int(ticket == 21)] for phase,ticket,_,_ in expected if phase == 1], 'submit latch')
    current = 0
    for snap, (phase, key, shape, tickets) in zip(snapshots, expected):
        if phase == 0:
            current = key
        old = 1 + (current - 20) * 4
        has_buffer = shape in ('pending','held','ready','late','leased')
        pending = shape == 'pending'
        held = shape == 'held'
        stages = [old+1,old+2] if pending or held else [old+2] if shape == 'ready' else []
        live = 16 * (int(has_buffer) + len(stages))
        check(snap[510] == [[phase,key,ctx,ctx,1,int(shape == 'lost'),live,48,0,
                              0 if ctx == 3 else 48,0,0]], 'ledger/ctx/generation/phase')
        check(len(snap[511]) == 1 and len(snap[519]) == 1, 'lock header or tail')
        counts = snap[511][0]
        check(counts[:5] == [len(tickets),int(has_buffer),0,len(stages),0], 'set cardinality')
        check(all(0 <= n <= 3 for n in counts[5:10]), 'bucket limit')
        check(not snap.get(516) and not snap.get(518), 'foreign asset')
        check(sorted(r[:3] for r in snap.get(512,[])) == [[t,0,int(t==21)] for t in tickets], 'ticket set')
        members = []
        if held or pending:
            owner = current if held else 0
            members = [(owner,0,old+1),(owner,0,old+2),(owner,1,old),(owner,1,old)]
        check(Counter(tuple(r[:3]) for r in snap.get(514,[])) == Counter(members), 'member identity')
        check(sorted(r[0] for r in snap[513]) == [0,*tickets], 'duplicate membership')
        for row in snap[513]:
            check(row[1:4] == [members.count((row[0],0,old+1))*2,
                               members.count((row[0],1,old)),0], 'pending ids')
            check(all(n <= c <= 4 for n,c in zip(row[1:4],row[4:7])), 'physical vectors')
        buffers = [[old+3 if shape == 'leased' else old,16,1,2*pending,2*held,0,16,0]] if has_buffer else []
        check([row[:8] for row in snap.get(515,[])] == buffers, 'object/ref/lease')
        expected_stages = [[i,16,int(i==old+2),int(shape=='ready'),0,0,int(pending),old if pending else 0]
                           for i in stages]
        check(sorted(row[:8] for row in snap.get(517,[])) == expected_stages, 'map/hold set')


def waits(group, events, retries):
    calls = {'cpu': [(18,0),(19,0),(18,0),(18,1),(19,1)],
             'owner': [(20,0),(20,0),(20,1),(21,0),(21,0),(21,0)],
             'lost': [(22,0)] * 3}[group]
    timeline = [r for r in events if r[3] & 65535 in (410,411)]
    check(len(timeline) == 2 * len(calls), 'wait count')
    starts = {}
    for i,(ticket,ok) in enumerate(calls):
        begin,end = timeline[2*i:2*i+2]
        check(begin[3] & 65535 == 410 and end[3] & 65535 == 411, 'wait order')
        check(begin[4:7] == [ticket,3 if group=='cpu' else 4,1] and end[4:6] == [ticket,ok], 'wait result')
        first,deadline,now,sent,remaining,retry = begin[7:13]
        budget = 0 if ticket in (18,22) else 30000000000
        check(deadline == first+budget and first <= now <= end[6] and
              remaining == max(0,deadline-now) and end[7] == max(0,deadline-end[6]), 'wait deadline')
        check(retry == int(ticket in starts), 'first wait')
        if retry:
            check(starts[ticket] == first and retries.pop(0) == (ticket,sent), 'owner retry')
        else:
            check(first == now and sent == budget, 'original wait')
            starts[ticket] = first
        phases = [r[4] for r in events[begin[0]:end[0]-1] if r[3] & 65535 == 510]
        check(phases == ([] if ticket == 22 and i == 2 else [2,3] if ok or (ticket == 21 and i == 5) else [2]), 'wait locks')


def read_events(folder):
    data = bounded(folder/'owner.proof',131072)
    check(len(data) == 637*128 and struct.unpack_from('<16Q',data,636*128) == (636,9)+(0,)*14, 'independent proof tail')
    groups = {}
    offset = 0
    for name, count, window in [('cpu',93,3), ('owner',370,4), ('lost',173,5)]:
        events = []
        for seq in range(1,count+1):
            row = list(struct.unpack_from('<16Q',data,offset))
            check(row[:2] == [seq,window], 'lock sequence')
            events.append(row)
            offset += 128
        groups[name] = events
    return groups


def proof(folder, mode, fault, journal, lines, snapshot_reader):
    check(journal.count('start run=') == journal.count('end checkpoints=') == 1 and
          journal.splitlines()[-1].startswith('end checkpoints=8 '), 'unique terminal')
    check(journal.count('unwind payload=') == 1 and journal.count('latched batch=21 ') == 1, 'terminal causes')
    check(int(journal.split('fresh=')[-1]) == (9 if mode=='layout' else 0), 'fresh sequence')
    owner = one(journal,r'start run=\d+ mode=\w+ fault=[\w-]+ pid=\d+ owner=(ThreadId\(\d+\))')
    points = [r for r in lines if 'point' in r]
    count = int(lines[-1]['stops'])
    check(len(points) == count and [r['label'] for r in points] == LABELS[:count], 'ACK labels')
    times = [int(r['ns']) for r in points]
    check(times == sorted(times) and all(int(lines[0]['begin'])<=t<=int(lines[-1]['pre_exit']) for t in times), 'ACK times')
    ack = [1]*8
    if fault in ('bad','late','stop','eof','full'):
        ack = [{'bad':3,'late':4}.get(fault,2)] + [0]*7
    if fault in ('both','out'):
        ack = [0]*8
    if fault == 'last':
        ack[-1] = 3
    if fault in ('err','natural','congest'):
        ack[-2:] = [0,0]
    expected_error = {'eof':32,'stop':89,'bad':100,'late':60,'last':100,'out':100,'err':100,
                      'both':100,'congest':100,'limit':27,'full':28,'leak':9,'natural':100,'proof-fail':100}
    check(int(lines[-1]['first']) == expected_error.get(fault,0), 'parent first failure')
    check(count == (0 if fault in ('both','out') else 1 if fault in ('bad','stop','late','eof') else count if fault=='full' else 8), 'ACK count')
    if fault == 'full':
        check(count == 0, 'discard must stop acknowledgement')
    expected_transport = {
        'eof':'held/UnexpectedEof','stop':'held/UnexpectedEof','bad':'held/InvalidData',
        'late':'held/TimedOut','last':'unwind/InvalidData','out':'held/BrokenPipe',
        'err':'stderr/BrokenPipe','both':'stderr/BrokenPipe','congest':'congest/WouldBlock',
        'full':'held/UnexpectedEof','natural':'reentry/InvalidData'}
    if fault != 'proof-fail':
        error = 'None'
        if fault in expected_transport:
            where, kind = expected_transport[fault].split('/')
            error = f'Some(("{where}", {kind}))'
        check(journal.splitlines()[-1].startswith('end checkpoints=8 transport='+error+' '), 'transport cause')
    proof_count = 636 if mode == 'layout' else 0
    check(f'proof={proof_count} retries=9 ack={ack} owner={owner}' in journal.splitlines(), 'ACK result/owner')
    check(journal.count('proof=') == 1, 'proof tail')
    check(journal.count('nested_payload=') == int(fault=='natural'), 'dynamic payload count')
    if fault == 'natural':
        cap = int(one(journal,r'nested_payload=String size=24 align=8 capacity=(\d+) value=RefCell_already_borrowed drops=1'))
        check(24 <= cap <= 128, 'dynamic payload capacity')
    for i,case in enumerate(('Ready','LateError','Expired')):
        ticket = 20+i
        batch = 'SubmissionHandle { context_id: ContextId(4), generation: ContextGeneration(1), id: '+str(ticket)+' }'
        prefix = f'retire={case} ' + ('basis=lost ' if i==2 else '') + 'batch='+batch+' '
        rows = [l for l in journal.splitlines() if l.startswith(prefix)]
        check(len(rows)==1, 'retirement identity')
        old = 4*i+1
        if i==2:
            check(f'invalidated=22 old=9 readback=11 owner={owner} status=Lost' in journal.splitlines(), 'invalidation')
        else:
            check(rows[0].startswith(prefix+f'old={old} new={old+3} returned=SubmitFailed cleanup=SubmitFailed ') and
                  rows[0].endswith('nested='+str(i==0 and fault=='natural').lower()+' retained=0'), 'retirement lease')
            check(f'released={ticket} old={old} readback={old+2} new={old+3} live=0 budget=48 maps=1 owner={owner}' in journal.splitlines(), 'release tail')
    check(journal.count('released=')==2 and journal.count('invalidated=')==1, 'release uniqueness')
    offered,written,gap = one(journal,r'congestion=(\d+) written=(\d+) first_gap=(\S+)')
    if fault=='congest':
        check(int(offered)==3*1048576 and 0<=int(written)<int(offered) and gap.startswith('Some(') and int(gap[5:-1])<=int(written), 'pressure gap')
    else:
        check((offered,written,gap)==('0','0','None'), 'unexpected pressure')
    raw = bounded(folder/'owner.out',131072).decode('ascii')
    retries = []
    retry_lines = [line for line in journal.splitlines() if line.startswith('retry ')]
    check(len(retry_lines)==9, 'retry tail')
    for ticket,line in zip(RETRIES,retry_lines):
        token,budget,elapsed,sent = map(int,re.fullmatch(r'retry id=(\d+) budget=(\d+) elapsed=(\d+) sent=(\d+)',line).groups())
        check(ticket==token and budget == (0 if ticket in (18,22) else 30000000000) and sent==max(0,budget-elapsed), 'retry budget')
        retries.append((ticket,sent))
    intact = fault not in ('out','both','full')
    streamed = [l for l in raw.splitlines() if l.startswith('retry ')]
    check(streamed == retry_lines[:len(streamed)] and (not intact or len(streamed)==9), 'retry stream')
    checkpoint_lines = re.findall(r'^checkpoint=(\w+) owner=(ThreadId\(\d+\))$',raw,re.MULTILINE)
    if intact:
        check(checkpoint_lines == [(label,owner) for label in LABELS], 'owner checkpoint')
        check('test result: ok. 1 passed; 0 failed; 0 ignored' in raw, 'test terminal')
    if mode=='control':
        check('_event=' not in raw and not (folder/'owner.proof').exists(), 'control evidence')
        return
    groups = read_events(folder)
    for group,events in groups.items():
        ledger(group,events,list(snapshot_reader(events)))
        waits(group,events,retries)
    check(not retries, 'unpaired retry')
    originals = (f'{group}_event={row}' for group,events in groups.items() for row in events)
    for line in raw.splitlines():
        if '_event=' in line:
            check(next(originals,None)==line, 'stream differs from independent ledger')
    check(not intact or next(originals,None) is None, 'event tail')
