"""Acceptance predicates shared by the launcher and offline reader."""
import hashlib
import time
from contextlib import contextmanager
from contextvars import ContextVar
import json
import re
import struct
from collections import Counter

from budget import bounded, BRANCHES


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


def snapshots(events):
    current = None
    for row in events:
        kind = row[3] & 65535
        if kind == 510:
            check(current is None, "nested lock row")
            current = {510: [row[4:]], "seq": row[0]}
        if 511 <= kind <= 519:
            check(current and row[4] == current["seq"], "orphan member")
            current.setdefault(kind, []).append(row[5:])
            if kind == 519:
                yield current
                current = None
    check(current is None, "missing lock tail")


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
        check(all(n <= c and c in (0, 3) for n,c in zip(counts[:5], counts[5:10])), 'bucket capacity')
        check(all(len(snap.get(k, [])) == n for k,n in zip((512,515,516,517,518), counts)), 'bucket members')
        check(0 <= snap[510][0][10] <= snap[510][0][11] <= 32, 'command capacity')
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
    balances = {}
    previous = 0
    for i,(ticket,ok) in enumerate(calls):
        begin,end = timeline[2*i:2*i+2]
        check(begin[3] & 65535 == 410 and end[3] & 65535 == 411, 'wait order')
        check(begin[4:7] == [ticket,3 if group=='cpu' else 4,1] and end[4:6] == [ticket,ok], 'wait result')
        first,deadline,now,sent,remaining,retry = begin[7:13]
        budget = 0 if ticket in (18,22) else 30000000000
        check(deadline == first+budget and first <= now <= end[6] and
              remaining == max(0,deadline-now) and end[7] == max(0,deadline-end[6]), 'wait deadline')
        check(previous <= now and deadline < 2**64, '410/411 order')
        previous = end[6]
        check(sent <= balances.get(ticket,budget) and (remaining or not sent), 'renewed deadline')
        balances[ticket] = end[7]
        check(retry == int(ticket in starts), 'first wait')
        if retry:
            check(starts[ticket] == first and retries.pop(0) == (ticket,sent), 'owner retry')
        else:
            check(first == now and sent == budget, 'original wait')
            starts[ticket] = first
        phases = [r[4] for r in events[begin[0]:end[0]-1] if r[3] & 65535 == 510]
        check(phases == ([] if ticket == 22 and i == 2 else [2,3] if ok or (ticket == 21 and i == 5) else [2]), 'wait locks')


LENGTHS = {1:0, 2:40, 3:32, 4:24, 5:24, 404:16, 405:8, 410:72, 411:32,
           510:96, 511:88, 512:32, 513:64, 514:32, 515:72, 516:56, 517:72, 518:24, 519:8}
SEGMENTS = [('cpu',93,3,7), ('owner',370,4,8), ('lost',173,5,4)]


def read_events(folder):
    data = bounded(folder/'owner.proof',131072)
    check(len(data) == 83264 and struct.unpack_from('<16Q',data,636*128) == (636,9)+(0,)*14,
          'independent proof tail')
    groups = {}
    offset = 0
    key = 81536
    for name, count, window, keys in SEGMENTS:
        events = []
        key_start = key
        ctx = min(4, window)
        for seq in range(1,count+1):
            row = list(struct.unpack_from('<16Q',data,offset))
            kind = row[3] & 65535
            check(row[:2] == [seq,window], 'lock sequence')
            check(kind in LENGTHS and row[3] == kind | (LENGTHS[kind]<<32), 'kind/part/length')
            check(not any(row[4+LENGTHS[kind]//8:]), 'event padding')
            attempt = int(seq >= 4) + int(window == 4 and seq >= 198)
            check(row[2] == (seq<<32) + attempt, 'association attempt')
            if seq <= 4 or seq == count or window == 4 and seq == 198:
                check(kind == {1:2,2:3,3:4,count:5}.get(seq,1), 'fixed header')
            else:
                check(kind >= 404 and kind not in (516,518), 'event class')
            if kind in (404,410):
                check(struct.unpack_from('<8Q',data,key) == (window,seq,ctx,1,row[4],kind,0,0), 'J identity')
                key += 64
            events.append(row)
            offset += 128
        check(key-key_start == keys*64, 'J count')
        check([r[4] for r in events if r[3]&65535==405] == ([3,3] if name=='owner' else []), 'map order')
        check(events[0][4:9] == [ctx,1,664,8,62976] and events[1][4:8] == [40,8,40,8]
              and events[2][4:7] == [672,8,1] and events[-1][5:7] == [62976,62976], 'window layout')
        groups[name] = events
    return groups


def origin(folder, journal, lines):
    run, pid, owner = one(journal, r'start run=(\d+) mode=\w+ fault=[\w-]+ pid=(\d+) owner=(ThreadId\(\d+\))')
    check((run,pid)==(lines[0]['run'],lines[0]['child']) and 0<int(owner[9:-1])<2**64, 'T identity')
    source = hashlib.sha256(bounded(folder/'source.id',64)+f'/{run}/{pid}/{owner}'.encode()).digest()
    cap = 131072 if lines[0]['mode']=='layout' and lines[0]['fault']!='early' else 0
    expected = 'source=[' + ', '.join(f'{v:02x}' for v in source) + f'] state_cap=16384 proof_cap={cap}'
    check(journal.splitlines()[1] == expected, 'owner source')
    return source


def commitment(folder, journal, source):
    data = bounded(folder/'owner.proof',131072)
    keys = offset = 0
    for i, (_,count,window,nkeys) in enumerate(SEGMENTS):
        header = source + struct.pack('<8Q',i,window,min(window,4),1,offset,count,keys,nkeys)
        digest = hashlib.sha256(header + data[81536+64*keys:81536+64*(keys+nkeys)] +
                                data[offset:offset+128*count]).digest()
        check(data[82752+i*128:82880+i*128] == header+digest, f'segment {i} source/content')
        check(f'segment={i} count={count} keys={nkeys} sha={digest.hex()}' in journal.splitlines(), 'segment state')
        offset += 128*count
        keys += nkeys
    digest = hashlib.sha256(data[81408:81536]+data[82752:83136]).digest()
    check(data[83136:] == source+digest+bytes(64) and
          f'commitment={digest.hex()} length=83264' in journal.splitlines(), 'proof commitment')


def owner_calls(journal):
    schedule = [(18,1),(19,1),(18,1),(18,0),(19,0),(20,1),(20,1),(20,0),
                (21,1),(21,1),(21,2),(22,1),(22,1),(22,3)]
    rows = re.findall(r'^call=(\d+) start=(\d+) deadline=(\d+) begin=(\d+) end=(\d+) result=(\d+)$',journal,re.M)
    check(len(rows)==14 and all(all(len(n)<=20 and int(n)<2**64 and str(int(n))==n for n in row) for row in rows), 'call count')
    last = 0
    starts = {}
    expected = []
    for row, pair in zip(rows,schedule):
        ticket,start,deadline,begin,end,result = map(int,row)
        budget = 0 if ticket in (18,22) else 30000000000
        check((ticket,result)==pair and start+budget==deadline and last<=begin<=end<2**64
              and deadline<2**64, 'owner deadline/result')
        if ticket in starts:
            check(starts[ticket]==(start,deadline), 'owner renewal')
            expected.append(f'retry id={ticket} budget={budget} elapsed={begin-start} sent={max(0,deadline-begin)}')
        else:
            check(start==begin, 'owner start')
            starts[ticket] = start,deadline
        last=end
    check(expected==[l for l in journal.splitlines() if l.startswith('retry ')], 'owner retry elapsed/sent')
    return starts, rows


def numbers(value, count, name):
    check(type(value) is list and len(value)==count and all(type(n) is int and 0<=n<2**64 for n in value), name)
    return value


def supplement(folder,source):
    data=bounded(folder/'owner.extra',16384)
    check(len(data)==16384 and data[:8]==b'OWNER004' and data[16:48]==source,'supplement identity')
    end=int.from_bytes(data[8:16], 'little')
    check(80<end<=16384 and not any(data[end:]) and
          hashlib.sha256(data[:48]+data[80:end]).digest()==data[48:80],'supplement extent')
    rows=data[80:end].decode('ascii').splitlines(keepends=True)
    keys='cases first first first stderr pressure map stack points settled end'.split()
    check(len(rows)==len(keys) and all(row.startswith(k+'=') and row.endswith('\n') for row,k in zip(rows,keys))
          and rows[-1]=='end=7/3/8\n','supplement tail')
    fields={'first':[line[6:-1] for line in rows[1:4]]}
    for key,row in zip(keys,rows):
        if key not in ('first','end'):
            text=row[len(key)+1:-1]
            value=json.loads(text)
            check(text==json.dumps(value),'supplement syntax')
            fields[key]=value
    for key,count,width in [('cases',3,6),('stderr',7,4),('points',8,4)]:
        check(type(fields[key]) is list and len(fields[key])==count,'supplement count')
        for row in fields[key]:
            numbers(row,width,key)
    for key in ('pressure','stack'):
        numbers(fields[key],3,key)
    numbers([fields['map'],fields['settled']],2,'supplement clock')
    check(fields['cases']==[[4,1,20,1,3,0],[4,1,21,5,7,1],[4,1,22,9,11,0]],'held handles')
    return fields


FLOW_STEPS = 65536
ENTRY_STEPS = 126 * 2 * FLOW_STEPS
BATCH_STEPS = 2751 * 2 * FLOW_STEPS
_entry = ContextVar('entry', default=None)
_batch = ContextVar('batch', default=None)


class Interrupted(ValueError):
    def __init__(self, generation, stream, cut, used, limit, reason):
        super().__init__('short resource interrupted')
        self.add_note(f'generation={generation} stream={stream} cut={cut} used={used} limit={limit} reason={reason}')


class Work:
    __slots__ = ('limit','used','start','last','deadline','generation','stream','cut','depth')

    def __init__(self, limit, seconds, generation=0, stream='batch'):
        self.limit = limit
        self.used = self.cut = self.depth = 0
        self.generation, self.stream = generation, stream
        self.start = self.last = self.now()
        self.deadline = self.start + seconds*1000000000
        if self.deadline >= 2**64:
            self.stop('clock overflow')

    def stop(self, reason):
        raise Interrupted(self.generation, self.stream, self.cut, self.used, self.limit, reason)

    def now(self):
        try:
            stamp = time.monotonic_ns()
        except (Exception, KeyboardInterrupt):
            self.stop('clock unavailable')
        if type(stamp) is not int or not 0 <= stamp < 2**64:
            self.stop('clock domain')
        return stamp

    def step(self, cut):
        self.cut = cut
        now = self.now()
        for scope in (self, _entry.get(), _batch.get()):
            if scope is None:
                continue
            scope.generation, scope.stream, scope.cut = self.generation, self.stream, cut
            if not scope.last <= now < scope.deadline:
                scope.stop('deadline')
            if scope.used >= scope.limit:
                scope.stop('steps')
            scope.last = now
            scope.used += 1


@contextmanager
def work_scope(batch=False, existing=None):
    slot = _batch if batch else _entry
    current = slot.get()
    if current is not None:
        yield current
        return
    work = existing or (Work(BATCH_STEPS,1800) if batch else Work(ENTRY_STEPS,120))
    token = slot.set(work)
    try:
        yield work
    finally:
        slot.reset(token)


def segment_upper(size, minimum, blocks, quotient):
    """Largest possible limited-write count, or -1 for an empty family."""
    if not 1 <= minimum <= min(16384,size) or not 1 <= blocks <= size-minimum+1:
        return -1
    remainder = size - 17*quotient
    if not blocks <= remainder <= 17*blocks or not 0 <= quotient <= 963*blocks:
        return -1
    if quotient == 0:
        return 0 if minimum <= 17 else -1
    # Put a longest block last. Its quotient either just meets the LF
    # lower bound, or exceeds it. A top quotient leaves at most 13 bytes.
    floor = max(1, (minimum-1)//17)
    best = -1
    for exact in (True,False):
        if not exact and floor == 963:
            continue
        rest = quotient-floor if exact else quotient
        if rest < 0:
            continue
        first = (rest+962)//963 + int(exact)
        last = min(blocks, quotient-floor+int(exact), (rest+961)//962+int(exact))
        for long_count in range(first,last+1):
            if exact:
                top = int(floor==963) + max(0,rest-962*(long_count-1))
                extra = max(0,minimum-17*floor-1)
            else:
                top = max(int(floor==962),quotient-962*long_count)
                extra = 0
            short_count = blocks-long_count
            low = max(long_count+extra, remainder-17*short_count)
            high = min(17*long_count-4*top, remainder-short_count)
            if low <= high:
                best = max(best, 17*quotient + high-17*long_count)
    return best


def joint_partition(segments, reads, base, actual, work):
    # All attainable count intervals have the same lower endpoint (base).
    # A branch may use only the upper endpoint of its own block assignment.
    count = len(segments)
    if reads == count:
        expected = upper = 0
        for pos,(size,minimum) in enumerate(segments):
            work.step(pos)
            check(minimum <= size <= 16384, 'read partition')
            expected += (size-1)//17
            upper += max(0,size-17)
        check(expected == base, 'short partition base')
        return actual <= upper
    suffix = [None]*(count+1)
    suffix[count] = (0,0,0,0)
    for pos in reversed(range(count)):
        work.step(pos)
        size,minimum = segments[pos]
        low = (size+16383)//16384
        high = size-minimum+1
        few,many,remaining,maximum = suffix[pos+1]
        suffix[pos] = (few+low,many+high,remaining+size,maximum+(size-low)//17)
    # No recursion, history or byte-sized tables. Each stack frame contains
    # the residual targets, the next block count and the quotient cursor.
    stack = []
    def push(left, target, needed):
        pos = len(stack)
        work.step(pos)
        size,minimum = segments[pos]
        few,many,_,_ = suffix[pos+1]
        first = max((size+16383)//16384,left-many)
        last = min(size-minimum+1,left-few)
        stack.append([left,target,needed,first,last,None,None])
        work.depth = max(work.depth,len(stack))
    if not count:
        return False
    push(reads,base,actual)
    while stack:
        pos = len(stack)-1
        frame = stack[pos]
        left,target,needed,k,last,trial,high = frame
        size,minimum = segments[pos]
        if k > last:
            work.step(pos)
            stack.pop()
            continue
        if trial is None:
            work.step(pos)
            _,_,tail,maximum = suffix[pos+1]
            rest = left-k
            low = max(0,(size+16)//17-k,target-min(maximum,(tail-rest)//17,963*rest))
            high = min(target,(size-k)//17,963*k,target-max(0,(tail+16)//17-rest))
            frame[5],frame[6] = low,high
            trial = low
        if trial > high:
            work.step(pos)
            frame[3],frame[5] = k+1,None
            continue
        work.step(pos)
        frame[5] = trial+1
        upper = segment_upper(size,minimum,k,trial)
        if upper < 0:
            continue
        if pos+1 == count:
            if trial == target and left == k and upper >= needed:
                return True
            continue
        if needed-upper <= 17*(target-trial):
            push(left-k,target-trial,needed-upper)
    return False


def short_witness(segments, seen, reads, base, actual, generation, stream):
    try:
        work = Work(FLOW_STEPS,2,generation,stream)
    except (MemoryError, KeyboardInterrupt):
        raise Interrupted(generation,stream,0,0,FLOW_STEPS,'cancelled')
    try:
        check(len(segments)<=9 and seen <= (131072 if stream=='out' else 4987), 'short extent')
        check(base <= actual <= (seen-reads-16 if base else 0), 'short limited upper')
        check(joint_partition(segments,reads,base,actual,work), 'short joint partition')
    except (MemoryError, KeyboardInterrupt):
        work.stop('cancelled')
    except ValueError as error:
        error.add_note(f'generation={generation} stream={stream} cut={work.cut} reads={reads} base={base} actual={actual}')
        raise
    return work


def read_partition(lines, positions):
    # The cumulative coordinates belong to the entire positive read, even
    # when one scan discovers several LFs. Order events by P serial only.
    marks = next(row for row in lines if 'marks' in row)
    stats = next(row for row in lines if 'base0' in row)
    points = [row for row in lines if 'point' in row]
    for prev, point in zip(points, points[1:]):
        if int(prev['out']) >= positions[int(point['point'])-1]:
            check(prev['out']==point['out'] and prev['err']==point['err'] and
                  int(prev['order'])+1==int(point['order']), 'ACK same block')
    for index, key in enumerate(('out', 'err')):
        stream = lines[-3+index]
        seen, reads = int(stream['seen']), int(stream['reads'])
        events = [(int(marks[key+'_eof']), 'eof', seen, None)]
        for row in lines:
            if 'point' in row or 'cause' in row:
                lf = positions[int(row['point'])-1] if 'point' in row and index==0 else None
                events.append((int(row['order']), 'sample', int(row[key]), lf))
        if stream['first_lost'] != '-1':
            events.append((int(stream['order']), 'loss', int(stream['before']), None))
        cursor = least = most = block_start = 0
        segments = []
        for _,kind,offset,lf in sorted(events, key=lambda item:item[0]):
            delta = offset-cursor
            check(delta >= 0, 'read order')
            if delta:
                low, high = (delta+16383)//16384, delta
                if lf is not None:
                    check(cursor < lf <= offset and offset-lf < 16384, 'scan LF')
                    high = lf-cursor
                check(low <= high, 'read partition')
                least += low
                most += high
                block_start = cursor
                segments.append((delta,delta-high+1))
            elif lf is not None:
                check(block_start < lf <= offset and offset-lf < 16384, 'scan LF')
            cursor = offset
            if kind == 'loss':
                block = int(stream['block'])
                check(least <= block-1 <= most, 'save block')
                least = most = block
                block_start = cursor
                cursor = int(stream['crossed'])
                check(1 <= cursor-block_start <= 16384, 'save block')
        check(least <= reads <= most and cursor==seen, 'read partition')
        if lines[0]['fault']=='short':
            base = int(stats['base'+str(index)])
            check(stream['first_lost']=='-1', 'short loss')
            short_witness(segments,seen,reads,base,base+int(stats['adj'+str(index)]),
                          int(lines[0]['run']),key)


def costs(calls, fifo, extra, measured):
    for i,(encode,accounting) in enumerate(measured):
        start = 5+3*i
        gap = int(calls[start][3])-int(calls[start-1][4])
        if i==1:
            check(extra['map']+encode <= gap, 'map envelope')
        else:
            check(encode <= gap, 'encode envelope')
        room = 0
        for j in range(2):
            point = 2*i+j
            send = extra['points'][point][0]
            # Ticket 22 defers both reads until after its third wait.
            returned = (fifo[point][-1] or send) if i<2 else send
            left, right = int(calls[start+j][4]), int(calls[start+j+1][3])
            check(left <= send <= returned <= right, 'accounting order')
            room += (send-left)+(right-returned)
        check(accounting <= room < 2**64, 'accounting envelope')


def acknowledgement(journal, points, lines, raw, fault, codes, extra, caps, measured):
    starts, calls = owner_calls(journal)
    fifo = [json.loads(row[5:]) for row in journal.splitlines() if row.startswith('fifo=')]
    check(len(fifo)==8 and [f'fifo={row}' for row in fifo]==[r for r in journal.splitlines() if r.startswith('fifo=')], 'FIFO coverage')
    out,err,last=lines[-3:]
    positions = [m.end() for m in re.finditer(rb'^checkpoint=\w+ owner=ThreadId\(\d+\)\n',raw,re.M)]
    marks = next(row for row in lines if 'marks' in row)
    wait = int(marks['wait'])
    previous = (0,0,0)
    replies = []
    for index,p in enumerate(points,1):
        x,y,t,at,sent,byte,error,n = (int(p[k]) for k in ('out','err','ns','at','sent','byte','error','fifo'))
        check(index <= len(positions) and positions[index-1] <= x <= int(out['seen']) and
              previous[0]<=x and previous[1]<=y<=int(err['seen']), 'ACK prefix')
        order = int(p['order'])
        check(previous[2]<=t<=at<=int(out['eof']) and
              (order < int(marks['err_eof']) or y==int(err['seen'])), 'ACK EOF')
        if sent==1 or fault in ('stop','eof','first-fail'):
            check(order < wait, 'ACK after wait4')
        previous = x,y,at
        if fault in ('eof','stop','first-fail'):
            check((sent,byte,error)==(0,0,0), 'stop position')
        elif fault=='late':
            check(at-t>=100000000 and byte==43 and (sent,error) in ((1,0),(-1,32)), 'late ACK')
        else:
            check((sent,byte,error)==(1,45 if fault=='bad' or fault=='last' and index==8 else 43,0), 'ACK byte')
        if sent==1:
            replies.append((index,byte))
        check(len(replies)==n, 'ACK write order')
    check(len(replies)==int(last['writes']), 'ACK writes')
    settled=extra['settled']
    check(int(calls[-1][4])<=settled<=extra['points'][6][0], 'loss settlement')
    read = previous_end = previous_send = 0
    def before_release(point, consumer):
        # A byte can be consumed before P samples its post-write timestamp.
        # Only previously producible stream prefixes can be in that read.
        upper = raw.index(b'retire=Expired') if consumer in (5,6) else positions[consumer-1]
        check(int(point['out']) <= upper, 'ACK stdout upper')
        check(int(point['err']) <= caps[consumer-1], 'ACK stderr upper')
        check(int(point['order']) < int(marks['err_eof']), 'ACK after stderr EOF')
    for i,row in enumerate(fifo,1):
        numbers(row,10,'FIFO domain')
        number,offset,ok,deferred,ordinal,origin,code,begin,deadline,end = row
        send,sample,timeout,attempts=extra['points'][i-1]
        check(previous_send<=send and (i==6 or previous_end<=send),'send order')
        previous_send=send
        if i<=6:
            entry=(5,6,8,9,11,12)[i-1]
            check(int(calls[entry][4])<=send<=int(calls[entry+1][3]),'send interval')
        else:
            check(settled<=send,'post-loss send')
        check((number,ok,deferred)==(i,int(fault not in ('out','both')),int(i in (5,6))), 'checkpoint send')
        if ok:
            check(offset+64==positions[i-1], 'checkpoint offset')
        else:
            check(offset==len(raw)-64,'broken checkpoint offset')
        skip = not ok or i in (5,6) and fault in ('err','natural','congest') or read>=8 or not codes[read]
        if skip:
            check(not any(row[4:]) and not any((sample,timeout,attempts)), 'unexpected ACK consumption')
            continue
        if i<=4:
            entry=(5,6,8,9)[i-1]
            check(int(calls[entry][4])<=begin and end<=int(calls[entry+1][3]), 'checkpoint call interval')
        check(ordinal==read+1 and code==codes[read] and previous_end<=begin<=end, 'ACK read order')
        check(send<=begin and begin+100000000<2**64,'ACK checked limit')
        limit = begin+100000000
        if i<=4:
            limit=min(limit,starts[20+(i-1)//2][1])
        if i>=5:
            check(begin>=settled, 'expired ticket still held')
        if attempts:
            check(begin<=sample<deadline and sample<=end,'read sample')
        else:
            check(code==4 and sample==0,'missing read attempt')
        check((deadline<=timeout<=end and timeout>=begin) if code==4 else timeout==0, 'timeout sample')
        check(deadline==limit and (code!=4 or end>=deadline), 'ACK deadline')
        if code in (1,3):
            check(read<len(replies) and replies[read]==(origin,43 if code==1 else 45), 'ACK FIFO origin')
            before_release(points[origin-1], i)
        else:
            check(origin==0 and (code==4 or read==len(replies)), 'ACK no byte')
            if code==2:
                cause = next(row for row in lines if 'cause' in row)
                check(int(cause['order']) < wait, 'ACK after wait4')
                before_release(cause, i)
        previous_end=end
        read+=1
    check(read==sum(bool(code) for code in codes), 'ACK missing read')
    read_partition(lines, positions)
    costs(calls, fifo, extra, measured)


LIBTEST = b'\nrunning 1 test\ntest gpu_raster_vjp::option1_verify::window ... '
WAIT = 'DomainError { code: SubmitFailed, message: "submission wait timed out (caller deadline; in-flight staging retained)", context: [(Command, "wait")], retryable: true, user_action: Some(Retry), source: None }'
DENIED = 'DomainError { code: AllocationFailed, message: "preflight accounted allocation of 16 bytes would exceed scoped resident budget 48", context: [(Field, "memory.resource_budget_bytes"), (Expected, "48"), (Actual, "64"), (Command, "create"), (Resource, "spirula:gpu:buffer:short-owner")], retryable: false, user_action: None, source: None } premature=DomainError { code: InvalidArgument, message: "readback staging not ready; wait for submission first (GPU work not confirmed complete)", context: [(Field, "readback")], retryable: false, user_action: Some(CorrectInput), source: None }'
LATE = 'DomainError { code: SubmitFailed, message: "injected wgpu validation scope failure on submit path", context: [(Command, "submit")], retryable: true, user_action: Some(Retry), source: None }'
MAP = 'DomainError { code: SubmitFailed, message: "map_readback deadline (staging retained for retry)", context: [(Command, "map")], retryable: true, user_action: Some(Retry), source: None } retained_bytes=32 maps=1'
CASES = ('Ready','LateError','Expired')


def messages():
    for i,case in enumerate(CASES):
        batch='SubmissionHandle { context_id: ContextId(4), generation: ContextGeneration(1), id: '+str(20+i)+' }'
        yield (f'HOLD case={case} batch={batch} buffer={1+4*i} staging={3+4*i} original_late={str(i==1).lower()} '
               f'returned={WAIT} retained=1 budget=48 prelease={DENIED}\n').encode()
        yield f'HANDOFF case={case} batch={batch} cleanup={WAIT} retained=1 budget=48\n'.encode()
        if i==1:
            yield f'LATE batch={batch} original={LATE} returned={WAIT} cleanup={WAIT} retained=0\n'.encode()


def hook(stream,offset,native,nested,first):
    name=b"\nthread 'gpu_raster_vjp::option1_verify::window' ("
    match=re.compile(re.escape(name)+rb'([1-9][0-9]{0,19})\) panicked at ').match(stream,offset)
    check(match and int(match[1])<2**64 and native in (None,match[1]),'hook thread')
    site=b'578:36:\nRefCell already borrowed\n' if nested else b'1022:17:\nCPU-only unwind after empty ledger\n'
    body=b'crates/spirula-render/src/gpu_raster_vjp/option1_verify.rs:'+site
    if first:
        body+=b'note: run with '+bytes([96])+b'RUST_BACKTRACE=1'+bytes([96])+b' environment variable to display a backtrace\n'
    check(stream.startswith(body,match.end()),'hook site/message')
    return match.end()+len(body),match[1]


def tail_window(lines, index, width):
    parts = [row for row in lines if 'tail' in row]
    start = 2*index
    data = bytearray()
    for part in range((width+63)//64):
        row = parts[start+part]
        size = min(64,width-64*part)
        check(row['tail']==str(index) and row['part']==str(part) and
              len(row['hex'])==size*2 and re.fullmatch('[0-9a-f]+',row['hex']), 'full tail witness')
        data.extend(bytes.fromhex(row['hex']))
    check(len(data)==min(int(lines[-3+index]['seen']),width)==width, 'full tail length')
    return bytes(data)


def stderr_segments(folder,extra,fault,journal,lines):
    stream = lines[-2]
    caps = []
    data=bounded(folder/'owner.err',16777216)
    pressure=extra['pressure']
    check(all(n<=1048576 for n in pressure) and (fault=='congest' or not any(pressure)), 'pressure source')
    if fault=='congest':
        check(min(pressure)<1048576,'missing pressure gap')
        gap=sum(n for n in pressure[:next(i for i,n in enumerate(pressure) if n<1048576)+1])
        check(f'congestion=3145728 written={sum(pressure)} first_gap=Some({gap})' in journal.splitlines(),'pressure ledger')
    cursor=offered=0
    native=None
    written=[]
    gap=None
    for index,(msg,row) in enumerate(zip(messages(),extra['stderr'])):
        if index in (0,2,5):
            count=pressure[(0,2,5).index(index)]
            check(count==0 or data.startswith(b'x'*count,cursor),'pressure span')
            cursor+=count
        start,request,sent,code=row
        check((start,request)==(offered,len(msg)) and sent<=request,'stderr span')
        if fault in ('err','both'):
            check((sent,code)==(0,32),'broken stderr')
        elif fault=='congest' and sent<request:
            check(code==(35 if not sent else 0),'short stderr')
        else:
            check((sent,code)==(request,0),'stderr send')
        if sent!=request and gap is None:
            gap=row[:3]
        written.append(msg[:sent])
        visible=max(0,min(sent,len(data)-cursor))
        check(data[cursor:cursor+visible]==msg[:visible],f'stderr segment {index}')
        cursor+=sent
        offered+=request
        if index==0 and fault=='natural':
            cursor,native=hook(data,cursor,None,True,True)
        if index != 4:
            caps.append(cursor)
    caps[4:] = [cursor]*4
    if fault=='full':
        window = tail_window(lines, 1, 265)
        offset = cursor+len(window)-int(stream['seen'])
        check(len(data)==976 and len(written[0])==976 and cursor==4722 and 0<=offset<=19 and
              window[:offset]==written[-1][len(written[-1])-offset:], 'full stderr tail')
        end, native = hook(window, offset, None, False, True)
        check(end==265 and offset==20-len(native), 'full stderr tail')
    else:
        cursor,_=hook(data,cursor,native,False,native is None)
        if fault=='limit':
            n=int(one(journal,r'pressure_bytes=(\d+)'))
            check(16777216<n<=16785408 and int(stream['seen'])==cursor+n and len(data)==16777216
                  and data.count(b'x',cursor)==len(data)-cursor,'pressure suffix')
        else:
            check(cursor==len(data)==int(stream['seen']),'stderr tail')
    return b''.join(written),offered,gap,caps


def output_lines(owner,extra,groups,error,retries,fault):
    layout=bool(groups)
    enabled=str(layout).lower()
    yield 'layout word=8 align=8 ctx=944 rows=1024 vec=24 cap=62976 payload=1009664'
    yield f'tickets=8 enabled={enabled} flags=0 first_drop=0 retained=0'
    yield f'tickets=9 enabled={enabled} flags={4 if layout else 0} first_drop={232 if layout else 0} retained=0'
    yield from retries[:3]
    def abi(i):
        return f'abi=[40, 8, 40, 8] control=[672, 8, 1] fixed=722 stack_sample={extra["stack"][i]} words=[62976, 62976]'
    if layout:
        check(extra['stack'][:2]==[groups[g][-1][4] for g in ('cpu','owner')] and extra['stack'][2]>0,'stack sample')
        yield abi(0)
    else:
        check(extra['stack']==[0]*3,'control stack')
    for n,old,new in [(1,0,4),(5,4,8),(9,8,16),(17,16,32)]:
        yield f'reserve count={n} old={old} new={new} overlap={old+new} bytes={(old+new)*40}'
    if layout:
        yield from (f'cpu_event={row}' for row in groups['cpu'])
    for i,case in enumerate(CASES):
        yield f'checkpoint=held owner={owner}'
        yield retries[3+2*i]
        yield f'checkpoint=handoff owner={owner}'
        phase=None
        for j in (0,2,5)[i],(1,3,6)[i]:
            _,size,n,code=extra['stderr'][j]
            if n<size:
                phase='stderr/'+{32:'BrokenPipe',35:'WouldBlock',0:'WriteZero'}[code]
                break
        if not phase and fault=='out':
            phase='held/BrokenPipe'
        if not phase and not i and fault in ('eof','bad','late','first-fail','stop','full','natural'):
            phase=error
        expected='None'
        if phase:
            where,kind=phase.split('/')
            expected=f'Some(("{where}", {kind}))'
            yield f'first_failure={phase} case={case} retained=1 budget=48'
        check(extra['first'][i]==expected,'case failure')
        yield retries[4+2*i]
        if not i:
            yield f'map_ticket=3 phase_ns={extra["map"]} error={MAP}'
        if i<2:
            yield f'retire={case} basis=reaped old={1+4*i} new={4+4*i} generation=ContextGeneration(1) bytes_before_new=0'
        else:
            yield 'retire=Expired basis=lost generation=ContextGeneration(1) old_rejected=1'
        if layout and i==1:
            yield abi(1)
            yield from (f'owner_event={row}' for row in groups['owner'])
    if layout:
        yield 'lost_flags=8 tail=5 retained=0 bytes=0'
        yield from (f'lost_event={row}' for row in groups['lost'])
        yield 'attempt_overflow flags=4 first_drop=12 tail=6'
    yield 'X pressure original=1024 export=1024 last=8'
    yield f'checkpoint=peak owner={owner}'
    if layout:
        yield abi(2)
        yield 'pressure_done tail=7 flags=0 output_lock=503824 error_size=72 handle_size=8 ticket_size=8'
    yield f'checkpoint=unwind owner={owner}'
    if error:
        yield f'evidence_rejected={error} scope_revoked=1'
    yield 'unwind_revoked=1 fresh_tail=9' if layout else 'control_unwind=1 retained=0'


def streams(folder,journal,raw,fault,mode,owner,extra,groups,error,lines,retries):
    err,offered,gap,caps=stderr_segments(folder,extra,fault,journal,lines)
    rows=output_lines(owner,extra,groups,error,retries,fault)
    output=''.join(row+'\n' for row in rows).encode()
    check(len(output)<=131072,'stdout bound')
    cut=fault in ('out','both')
    stop=output.index(b'checkpoint=held') if cut else len(output)
    payload=output[:stop]
    if fault=='full':
        cap=16 if lines[0]['fault']=='full16' else 64
        window = tail_window(lines, 0, 101)
        size = int(lines[-3]['seen'])-len(LIBTEST)-len(payload)
        check(raw==LIBTEST[:cap] and size in (100,101) and
              window[:-size]==payload[len(payload)-(101-size):], 'full stdout tail')
        suffix = window[-size:]
    else:
        check(raw.startswith(LIBTEST+payload),'stdout business')
        suffix = raw[64+stop:]
    check(re.fullmatch(rb'ok\n\ntest result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; '
                       rb'69 filtered out; finished in (?:(?:[0-9]|[12][0-9]|3[0-4])\.[0-9]{2}|35\.00)s\n\n',
                       suffix), 'libtest suffix')
    out_gap=[stop,len(output[stop:].split(b'\n',1)[0])+1,0] if cut else None
    for index,(body,count,missing) in enumerate(((payload,len(output),out_gap),(err,offered,gap))):
        field='None' if missing is None else f'Some({missing[0]+missing[2]})'
        check(f'fixture_stream={index} offered={count} written={len(body)} first_gap={field}' in journal.splitlines(),'fixture count '+str(index))
        digest=hashlib.sha256(body).hexdigest()
        check(f'delivery={index} gap={missing or [0,0,0]} sha={digest}' in journal.splitlines(),'fixture bytes '+str(index))
    return payload, caps


def proof(folder, mode, fault, journal, lines):
    source = origin(folder,journal,lines)
    branch = BRANCHES[fault,mode]
    extra=supplement(folder,source)
    if fault=='full16':
        fault='full'
    check(journal.endswith('\n') and journal.count('causes=')==1 and
          'causes=[[20, 1, 1], [21, 1, 1], [22, 1, 1]] submit=true' in journal.splitlines(), 'business causes')
    check('original=timeout returned=wait cleanup=wait late=submit retained=0 dropped=1' in journal.splitlines()[-1], 'business return')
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
    if fault in ('bad','late','stop','eof','full','first-fail'):
        ack = [{'bad':3,'late':4}.get(fault,2)] + [0]*7
    if fault in ('both','out'):
        ack = [0]*8
    if fault == 'last':
        ack[-1] = 3
    if fault in ('err','natural','congest'):
        ack[-2:] = [0,0]
    expected_error = {'first-fail':32,'eof':32,'stop':89,'bad':100,'late':60,'last':100,'out':100,'err':100,
                      'both':100,'congest':100,'limit':27,'full':28,'leak':9,'natural':100,'proof-fail':100}
    check(int(lines[-1]['first']) == expected_error.get(fault,0), 'parent first failure')
    check(count == int(branch['ack_points']), 'ACK count')
    if fault == 'full':
        check(count == 0, 'discard must stop acknowledgement')
    expected_transport = {
        'first-fail':'held/UnexpectedEof','eof':'held/UnexpectedEof','stop':'held/UnexpectedEof','bad':'held/InvalidData',
        'late':'held/TimedOut','last':'unwind/InvalidData','out':'held/BrokenPipe',
        'err':'stderr/BrokenPipe','both':'stderr/BrokenPipe','congest':'congest/WouldBlock',
        'full':'held/UnexpectedEof','natural':'reentry/InvalidData'}
    if fault != 'proof-fail':
        error = 'None'
        if fault in expected_transport:
            where, kind = expected_transport[fault].split('/')
            error = f'Some(("{where}", {kind}))'
        check(journal.splitlines()[-1].startswith('end checkpoints=8 transport='+error+' '), 'transport cause')
    if fault=='proof-fail':
        check('proof_failed=Some(9)' in journal.splitlines(), 'proof failure witness')
        raise ValueError('independent proof tail EBADF')
    labels=['start','source'] + ['segment']*(mode=='layout') + ['cost'] + ['nested_payload']*(fault=='natural')
    labels+=['retire','released','latched','cost','retire','released']+['segment']*(mode=='layout')
    labels+=['invalidated','cost','retire']+['segment']*(mode=='layout')+['unwind']+['commitment']*(mode=='layout')
    labels+=['proof']+['call']*14+['fifo']*8+['delivery']*2+['causes']+['retry']*9+['congestion']
    labels+=['pressure_bytes']*(fault=='limit')+['fixture_stream']*2+['end']
    check([re.split('[ =]',row)[0] for row in journal.splitlines()]==labels,'state row order')
    check(journal.splitlines()[-1]==f'end checkpoints=8 transport={error} original=timeout returned=wait cleanup=wait late=submit retained=0 dropped=1 fresh={9 if mode=="layout" else 0}', 'terminal fields')
    check('latched batch=21 code=SubmitFailed command=Some("submit") returned=Some("wait") cleanup=Some("wait")' in journal.splitlines(), 'submit latch')
    check('unwind payload=static_str drop=1 empty=1 original_tail=0' in journal.splitlines(), 'unwind fields')
    measured = []
    for ticket,allocated in [(20,64),(21,128),(22,176)]:
        times=one(journal,rf'cost batch={ticket} encode_ns=(\d{{1,20}}) accounting_calls=5 accounting_ns=(\d{{1,20}}) allocated={allocated} peak=48')
        check(all(int(n)<2**64 and str(int(n))==n for n in times),'cost domain')
        measured.append(tuple(map(int,times)))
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
        transport=error if fault!='last' else 'None'
        old = 4*i+1
        expected = (f'old_rejected=1 transport={transport}' if i==2 else
                    f'old={old} new={old+3} returned=SubmitFailed cleanup=SubmitFailed transport={transport} nested={str(i==0 and fault=="natural").lower()} retained=0')
        check(rows[0]==prefix+expected, 'retirement lease/transport')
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
    expected_output = ['retire=Ready basis=reaped old=1 new=4 generation=ContextGeneration(1) bytes_before_new=0',
                       'retire=LateError basis=reaped old=5 new=8 generation=ContextGeneration(1) bytes_before_new=0',
                       'retire=Expired basis=lost generation=ContextGeneration(1) old_rejected=1']
    actual = [line for line in raw.splitlines() if line.startswith('retire=')]
    check(actual==(expected_output if intact else []), 'output retirement')
    groups=read_events(folder) if mode=='layout' else {}
    payload,caps=streams(folder,journal,raw.encode(),fault,mode,owner,extra,groups,expected_transport.get(fault),lines,retry_lines)
    acknowledgement(journal,points,lines,LIBTEST+payload,fault,ack,extra,caps,measured)
    if mode=='control':
        check('segment=' not in journal and 'commitment=' not in journal, 'control provenance')
        check('_event=' not in raw and not (folder/'owner.proof').exists(), 'control evidence')
        return
    for group,events in groups.items():
        ledger(group,events,list(snapshots(events)))
        waits(group,events,retries)
    check(not retries, 'unpaired retry')
    commitment(folder,journal,source)
    originals = (f'{group}_event={row}' for group,events in groups.items() for row in events)
    for line in raw.splitlines():
        if '_event=' in line:
            check(next(originals,None)==line, 'stream differs from independent ledger')
    check(not intact or next(originals,None) is None, 'event tail')
