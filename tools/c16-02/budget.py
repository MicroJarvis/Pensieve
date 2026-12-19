"""CPU short-window admission. Capacities are inclusive, in bytes."""
import csv
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import struct
import re
import hashlib
from pathlib import Path
import sys

K = 1 << 32
PAGE = 16384
DISK = 385366016
REGISTRY_DISK = 38535168
INDEX_DISK = 262144
M0 = (sum((128, 128, 320, 160, 320, 512, 128)) + 64) * 128 + 8 * 32768 + 256 * 64 + 1024

# The table is a build input shared with both Rust ABI tests. The two
# suballocation groups are charged once, through their enclosing pools.
CONTRACT = Path(__file__).with_name("objects.tsv")
CONTRACT_SHA = "ac58eded8e17d0652554bb30992e1af33e44fbe9d1e5da88a0fd8a9e165c756d"
GROUPS = ("B1", "B2", "V1", "V2", "V3", "V4", "V5", "V6", "V3S", "V5S")


# Each owning operation provides a fixed-size sink. Nested file exits
# propagate the original exception while reporting independent close errors.
_failure_sink = ContextVar('failure_sink', default=None)


@contextmanager
def reporting(sink):
    token = _failure_sink.set(sink)
    try:
        yield
    finally:
        _failure_sink.reset(token)


def error_number(error):
    try:
        number = error.errno if isinstance(error, OSError) else None
        if type(number) is int and -2**31 <= number < 2**31:
            return number
    except BaseException:
        pass
    return None


def report(error, action):
    sink = _failure_sink.get()
    if sink is not None:
        sink.fail(error, action)


def perform(action, function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except BaseException as error:
        report(error, action)
        raise


@contextmanager
def managed(resource, closer=None):
    close = resource.close if closer is None else closer
    try:
        yield resource
    except BaseException as primary:
        report(primary, 'operation')
        try:
            close()
        except BaseException as later:
            report(later, 'close')
            if _failure_sink.get() is None:
                try:
                    BaseException.add_note(primary, 'close errno='+str(error_number(later)))
                except BaseException:
                    pass
        raise
    else:
        perform('close', close)


def opened(path, mode, **kwargs):
    kwargs.setdefault('buffering', 8192)
    return managed(perform('open', path.open, mode, **kwargs))


def bounded(path, maximum):
    info = perform('stat', path.stat)
    length = info.st_size
    if not 0 <= length <= maximum:
        raise ValueError(f'oversized {path.name}')
    with opened(path, 'rb', buffering=0) as file:
        if isinstance(path, Path):
            def matches(current):
                return (os.path.samestat(info, current) and current.st_size == length
                        and current.st_mtime_ns == info.st_mtime_ns)
            if not matches(perform('stat', os.fstat, file.fileno())):
                raise ValueError(f'unstable {path.name}')
        data = perform('read', file.read, length)
        if len(data) != length or (isinstance(path, Path) and
                (not matches(perform('stat', os.fstat, file.fileno())) or not matches(perform('stat', path.stat)))):
            raise ValueError(f'unstable {path.name}')
    return data


def signed_rows(name):
    signatures = {'layers.tsv': 'ca12deb10ab131bd24a0e75500fcb5dc91c46d339177b77411bf8ddc7623c140', 'reserves.tsv': '5122e94437ade94053b00a9b9ca68aa944b02f0035c472d90a8127ccfabc3388', 'branches.tsv': '796dcf9c70772fcdbb99bef254548ad04be51c571d4b30c106825ab2da3158c1', 'volumes.tsv':'ad226933c5c106897e9a6f8e9750ea065c0132786d3ea1660f3cc403734a5cea'}
    raw = bounded(CONTRACT.with_name(name), 16384)
    if hashlib.sha256(raw).hexdigest() != signatures[name]:
        raise ValueError(name + " identity")
    return list(csv.DictReader(raw.decode().splitlines(), delimiter="\t"))


BRANCHES = {(r["fault"], r["mode"]): r for r in signed_rows("branches.tsv")}
LAYERS = {r["name"]: r["class"] for r in signed_rows("layers.tsv")}
EXTRA = signed_rows("reserves.tsv")


def load_contract():
    body = bounded(CONTRACT, 16384)
    if hashlib.sha256(body).hexdigest() != CONTRACT_SHA:
        raise ValueError("capacity contract identity")
    objects = {}
    totals = dict.fromkeys(GROUPS, 0)
    for line in body.decode("ascii").splitlines()[1:]:
        group, name, width, count, copies, source, lifetime = line.split()
        if name in objects or len(objects) >= 176 or not source or not lifetime:
            raise ValueError(name)
        width, count, copies = int(width), int(count), int(copies)
        if min(width, copies) < 1 or count < 0 or max(width, count, copies) > K:
            raise ValueError(name)
        charge = width * count * copies
        if charge > K - totals[group]:
            raise ValueError(name)
        totals[group] += charge
        objects[name] = (width, count, copies)
    if objects.keys() != LAYERS.keys() or len(objects) != 162:
        raise ValueError("object partition")
    names = set(objects)
    for row in EXTRA:
        group = row['group']
        width, slots, copies, align = (int(row[k]) for k in ('stride','capacity','copies','align'))
        charge = width * slots * copies
        if (row['name'] in names or min(width, slots, copies, align) < 1 or align & (align - 1)
                or width % align or charge > K - totals[group]):
            raise ValueError(row['name'])
        names.add(row['name'])
        totals[group] += charge
    if (totals.pop("V3S") > 65536 or totals.pop("V5S") > 262144
            or totals["V1"] != M0 or totals["V2"] != 512 * 32
            or totals["V3"] != 65536 or totals["V5"] < M0 + 262144
            or sum(totals.values()) != 363025865):
        raise ValueError("pool partition")
    return objects, totals


OBJECTS, ROWS = load_contract()


def disk_reservations():
    totals={'evidence':376977408,'registry':22020096,'task':0}
    for row in signed_rows('volumes.tsv'):
        width,count,copies,align=[int(row[k]) for k in ('width','capacity','copies','align')]
        if width%align or min(width,count,copies,align)<1:
            raise ValueError('volume row')
        totals[row['volume']]+=width*count*copies
    if list(totals.values())!=[DISK,REGISTRY_DISK,INDEX_DISK] or sum(totals.values())!=424163328:
        raise ValueError('volume preseal')


disk_reservations()


def check_object(name, size, align, slots):
    width, limit, _ = OBJECTS[name]
    if (size < 1 or align < 1 or align & (align - 1) or size % align
            or size > width or not 0 <= slots <= limit or size * slots > width * limit):
        raise ValueError(f"object exceeds preseal: {name}")


def fingerprint(path):
    result = hashlib.sha256()
    with opened(path, 'rb', buffering=0) as source:
        block = bytearray(262143)
        check_object('launcher_digest', 1, 1, block.__alloc__())
        while n := perform('read', source.readinto, block):
            result.update(memoryview(block)[:n])
    return result.hexdigest()


def runtime(root=None):
    raw = bounded(CONTRACT.with_name('runtime.json'),4096)
    if hashlib.sha256(raw).hexdigest() != '2015d7e6052d349b812cd6d0e56d7098864138ad2caeafc5b6b0469d4984720c':
        raise ValueError('runtime contract')
    expected = json.loads(raw)
    flags = sys.flags
    exe = Path(sys.executable).resolve(strict=True)
    if (sys.implementation.name != 'cpython' or sys.version != expected['version_text']
            or str(exe) != expected['executable'] or fingerprint(exe) != expected['sha256']
            or flags.optimize or not flags.isolated or not flags.dont_write_bytecode
            or sys.platform != 'darwin' or os.uname().machine != 'arm64'
            or os.sysconf('SC_PAGESIZE') != PAGE or struct.calcsize('P') != 8
            or sys.byteorder != 'little' or sys.getsizeof('status-first/control') != 61
            or sys.getsizeof([]) != 56 or ([0].__sizeof__()-[].__sizeof__()) != 8):
        raise ValueError('CPython measurement identity')
    if root is not None:
        def unique(pairs):
            result=dict(pairs)
            if len(result)!=len(pairs):
                raise ValueError('duplicate binding field')
            return result
        binding = json.loads(bounded(root/'binding.json',16384),object_pairs_hook=unique)
        if json.dumps(binding.get('runtime'),sort_keys=True) != json.dumps(expected,sort_keys=True):
            raise ValueError('binding runtime')
    return expected


def disk_plan(devices, free):
    if len(devices)!=3 or len(free)!=3 or any(type(v) is not int or not 0<=v<2**64 for v in devices+free):
        raise ValueError('volume type')
    totals = {}
    for device, amount in zip(devices,(DISK,REGISTRY_DISK,INDEX_DISK)):
        totals[device] = totals.get(device,0)+amount
    if any(n<totals[dev] for dev,n in zip(devices,free)):
        raise ValueError('disk reservation')
    return totals


def volumes(*paths):
    devices, free = [], []
    for path in paths:
        if path.resolve()!=path or not path.is_dir():
            raise ValueError('volume path')
        devices.append(path.stat().st_dev)
        volume=os.statvfs(path)
        free.append(volume.f_bavail*volume.f_frsize)
    disk_plan(devices,free)
    return {'devices':devices,'free':free}


def check_sources(root, reports):
    runtime(root)
    schema = bounded(CONTRACT.with_name('abi.tsv'), 16384)
    if hashlib.sha256(schema).hexdigest() != '6b4b71c70f862167a8657bfd08be9ecf5cc54f97add5976e2725eba54b4089a2':
        raise ValueError('ABI schema signature')
    expected = sorted(tuple(line.split()) for line in schema.decode('ascii').splitlines())
    binding = json.loads(bounded(root/'binding.json', 16384))
    if binding['target'] != 'aarch64-apple-darwin' or binding['contract'] != CONTRACT_SHA:
        raise ValueError('ABI target')
    if binding['names'] != 'd1af66f80470c3b4c02dd3904177020085c9df63c425fcc76eb403c6374d274f' or fingerprint(root/'names.json') != binding['names']:
        raise ValueError('CPU whitelist')
    files = {'parent','leaf','gpu-tests','abi.txt','parent.su','calls.tsv'}
    if binding['files'].keys() != files or any(fingerprint(root/name) != binding['files'][name] for name in files):
        raise ValueError('ABI binary or input mismatch')
    actual = []
    originals = []
    probes = {row[0] for row in expected}
    if set(binding['logs']) != probes:
        raise ValueError('ABI probes')
    for probe in sorted(probes):
        log = bounded(root/(probe+'.log'),16384)
        if hashlib.sha256(log).hexdigest() != binding['logs'][probe]:
            raise ValueError('probe log signature')
        text = log.decode('utf8')
        if 'running 1 test' not in text or '1 passed; 0 failed; 0 ignored' not in text:
            raise ValueError('probe result')
        for line in re.findall(r'object=\S+ size=\d+ align=\d+ slots=\d+[^\n]*',text):
            originals.append(line)
            sample = re.match(r'object=(\w+) size=(\d+) align=(\d+) slots=(\d+)',line)
            actual.append((probe,*sample.groups()))
    if sorted(actual) != expected or sorted(originals) != sorted(reports):
        raise ValueError('ABI sample multiset')


def check_abi(root):
    runtime(root)
    reports = bounded(root / "abi.txt", 16384).decode("ascii").splitlines()
    if len(reports) > 128:
        raise ValueError("ABI record capacity")
    check_sources(root, reports)
    seen = {}
    for report in reports:
        match = re.fullmatch(r"object=(\w+) size=(\d+) align=(\d+) slots=(\d+)(?: .*)?", report)
        if not match:
            raise ValueError("ABI record")
        key, size, alignment, slots = match.groups()
        check_object(key, int(size), int(alignment), int(slots))
        item = int(size), int(alignment), int(slots)
        if key in seen and seen[key][:2] != item[:2]:
            raise ValueError(f"unstable layout: {key}")
        seen[key] = max(item, seen.get(key, item))
    required = set(OBJECTS) - set(NON_RUST)
    if required != {k for k, layer in LAYERS.items() if layer == 'R'}:
        raise ValueError('Rust layer')
    if set(seen) != required:
        raise ValueError(f"ABI coverage: {sorted(required ^ set(seen))}")
    stack = bounded(root / "parent.su", 4096).decode("ascii").splitlines()
    frames = {"main": "main_frame", "launch": "launch_frame", "drain": "drain_frame"}
    functions = set()
    frames_total = 0
    for line in stack:
        site, size, mode = line.split("\t")
        name = site.rsplit(":", 1)[-1]
        if mode != "static" or len(functions) >= 19:
            raise ValueError("unbounded parent frame")
        functions.add(name)
        frames_total += int(size)
        key = frames.get(name, "p_helpers")
        check_object(key, 1, 1, int(size))
        seen[key] = (1, 1, max(int(size), seen.get(key, (1, 1, 0))[2]))
    if frames_total > 4096:
        raise ValueError('parent stack sum')
    if len(functions) != len(stack) or not functions.issuperset(frames):
        raise ValueError("missing parent stack usage")
    if len(functions - frames.keys()) > 16:
        raise ValueError("parent helper copies")
    return seen


NON_RUST = frozenset("""main_frame launch_frame drain_frame p_helpers parent blocks scratch
startup launch_env control_args arguments exception launcher_args launcher_digest launcher_paths
launcher_log launcher_state launcher_io launcher_records launcher_cases csv_fields files
parent_log receipt pending journal stdout_queue stderr_queue overflow_tail ack_queue stdio
schema_bytes schema_objects abi_input abi_rows stack_input csv_buffer abi_tables status_copy
launcher_table executable_paths alignment file_pages object_log object_table
proof_file proof_record case_list container_headers startup_fields binding evidence_parse proof_decode proof_values proof_rows stream_decode phase_scratch file_handles launch_tables evidence_sources checkpoint_log case_header queue_scratch proof_input""".split())


def admits(other, size, granularity=1):
    if min(other, size) < 0 or max(other, size) > K or granularity not in (1, PAGE):
        return False
    rounded = ((size + granularity - 1) // granularity) * granularity
    return rounded <= K - other


def capacity(rows, slots, delta):
    if rows.keys() != ROWS.keys() or not 0 <= slots <= 512 or not 0 <= delta <= 32:
        return False
    total = 0
    for key, limit in ROWS.items():
        amount = rows[key]
        if amount != limit or not admits(total, amount):
            return False
        total += amount
    return slots * delta <= rows["V2"]


def check_disk(available):
    return available >= DISK


def preflight(root):
    runtime(root)
    if (sys.platform != "darwin" or os.uname().machine != "arm64"
            or os.sysconf("SC_PAGESIZE") != PAGE or sys.byteorder != "little"
            or struct.calcsize("P") != 8 or M0 != 504832 or not capacity(ROWS, 512, 32)):
        raise ValueError("ABI or hard reservation")
    measured = check_abi(root)
    stat = os.statvfs(root)
    free = stat.f_bavail * stat.f_frsize
    if not check_disk(free):
        raise ValueError("short disk reservation")
    return free, measured


def vectors(root):
    runtime(root)
    with opened(root / "capacity.csv", "x") as out:
        writer = csv.writer(out)
        perform('write', writer.writerow, ("mode", "item", "bytes", "running", "remaining"))
        for mode in ("control", "layout"):
            total = 0
            for key, size in ROWS.items():
                total += size
                perform('write', writer.writerow, (mode, key, size, total, K-total))
        perform('flush', out.flush)
    with opened(root / "edges.csv", "x") as out:
        writer = csv.writer(out)
        perform('write', writer.writerow, ("other", "size", "unit", "pass"))
        for other in (0, sum(ROWS.values()), K, K+1, 1 << 64):
            for size in (K-other-1, K-other, K-other+1, 0, 1, 1 << 64):
                perform('write', writer.writerow, (other, size, 1, int(admits(other, size))))
        for size in (8*PAGE, 9*PAGE, 9*PAGE+1, 10*PAGE):
            perform('write', writer.writerow, (4294819840, size, PAGE, int(admits(4294819840, size, PAGE))))
        perform('flush', out.flush)
    with opened(root / "physical.csv", "x") as out:
        writer = csv.writer(out)
        perform('write', writer.writerow, ("old", "new", "delta", "pass"))
        for old, new in ((0, 512), (0, 513), (256, 256), (256, 257), (0, 1)):
            for delta in (32, 33):
                perform('write', writer.writerow, (old, new, delta, int(capacity(ROWS, old+new, delta))))
        perform('flush', out.flush)
    for key, (width, count, _) in OBJECTS.items():
        for size, slots in ((width + 1, count), (width, count + 1)):
            try:
                check_object(key, size, 1, slots)
            except ValueError:
                continue
            raise ValueError(f"missed object overflow: {key}")
    for key in ROWS:
        missing = ROWS.copy()
        del missing[key]
        if capacity(missing, 0, 0) or capacity({**ROWS, key: ROWS[key]+1}, 0, 0):
            raise ValueError(key)
    if check_disk(DISK-1) or not check_disk(DISK):
        raise ValueError("disk edge")


def role_limits(root):
    target = str(root / 'leaf')
    if not target.isascii() or any(c.isspace() for c in target):
        raise ValueError('role path')
    for key in ('target', 'attempted'):
        if sys.getsizeof(key) + sys.getsizeof(target) > 256:
            raise ValueError('role path capacity')
    role = f'role=P argc=5 env=0 run=42 target={target} attempted={target}\n'
    if len(role) > 512:
        raise ValueError('role line capacity')
