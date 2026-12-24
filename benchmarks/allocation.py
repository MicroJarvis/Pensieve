"""Sample a scanned Metal test binary, or independently verify its saved JSONL."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import time


class Usage(ctypes.Structure):
    # Darwin <sys/resource.h> rusage_info_v0. All sizes in bytes.
    _fields_ = [('uuid', ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in
        'user system pkg_wakes interrupt_wakes pageins wired rss footprint start exit'.split()]


def sample(binary, path):
    read = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True).proc_pid_rusage
    read.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(Usage)]
    read.restype = ctypes.c_int
    cmd = [binary, '--ignored', '--exact', 'allocation::profile', '--nocapture']
    with path.open('x') as out, path.with_suffix('.log').open('x') as log, subprocess.Popen(
            cmd, text=True, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=log) as child:
        for line in child.stdout:
            if '@sample ' not in line:
                log.write(line)
                continue
            row = json.loads(line.split('@sample ', 1)[1])
            if row['pid'] != child.pid:
                raise ValueError('wrong process')
            usage = Usage()
            row['utc_ns'] = time.time_ns()
            result = read(child.pid, 0, ctypes.byref(usage))
            if result:
                row.update(rss=None, footprint=None, errno=ctypes.get_errno())
            else:
                row.update(rss=usage.rss, footprint=usage.footprint)
            print(json.dumps(row), file=out, flush=True)
            child.stdin.write('\n')
            child.stdin.flush()
        if child.wait():
            raise RuntimeError(f'{path}: Metal probe failed, inspect the log')


def verify(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    stages = 'idle scalar preview retired_scalar parameters gradients first second bitmap pending warmup hold released final'.split()
    # Independent integer reference for 1M SH3, separate from measured resource sizes.
    n = 1_000_000
    param = 4 * n * (3 + 3 + 4 + 1 + 3 * 16)
    layout = [param] * 3 + [48 * n, (n + 7) // 8]
    total = sum(layout)
    active = [0, 4, 64, 60] + [60 + sum(layout[:i]) for i in range(1, 6)] + [60 + total] * 3 + [60, 0]
    calls = [0, 0, 1, 1, 2, 3, 4, 5] + [6] * 6
    seen = []
    previous = None
    peak_active = peak_reserved = peak_total = 0
    for row in rows:
        stage = row['stage']
        i = stages.index(stage)
        if not seen or seen[-1] != stage or stage not in ('warmup', 'hold'):
            seen.append(stage)
        if (row['pid'] != rows[0]['pid'] or row['registry'] != rows[0]['registry']
                or row['device'] != rows[0]['device']
                or row['layout'] != layout or row['total'] != total or row['limit'] != 4 << 30
                or row['active'] != active[i] or row['managed'] != active[i] or row['calls'] != calls[i]
                or row['reserved'] != (1 << 20 if stage == 'pending' else 0)):
            raise ValueError(f'{path}: inconsistent sample {row}')
        # This probe admits one allocation per growing stage and samples
        # after commit. Include its transient reservation in the high water.
        growth = active[i] - (previous['active'] if previous else 0)
        peak_active = max(peak_active, active[i])
        peak_reserved = max(peak_reserved, growth, row['reserved'])
        peak_total = max(peak_total, active[i] + row['reserved'])
        if (row['peak_active'], row['peak_reserved'], row['peak_total']) != (
                peak_active, peak_reserved, peak_total):
            raise ValueError(f'{path}: high water marks differ at {stage}')
        for field in ('rss', 'footprint', 'metal', 'utc_ns', 'ns', 'pid', 'registry'):
            value = row[field]
            if value is None and field in ('rss', 'footprint') and row.get('errno'):
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f'{path}: invalid {field}')
        if i and (not row['pool'] or not 0 <= row['pool']['bytes_in_use'] <= row['pool']['bytes_reserved']):
            raise ValueError(f'{path}: invalid CubeCL report')
        if previous:
            gap = row['ns'] - previous['ns']
            wall_gap = row['utc_ns'] - previous['utc_ns']
            if gap <= 0 or wall_gap <= 0:
                raise ValueError(f'{path}: non-monotone samples')
            if previous['stage'] in ('warmup', 'hold'):
                # The 100 ms sleep follows the parent handshake. Include the
                # last interval to the first sample of the following stage.
                if not (95_000_000 <= gap < 200_000_000 and 95_000_000 <= wall_gap < 200_000_000):
                    raise ValueError(f'{path}: sampling gap after {previous["stage"]}')
        previous = row
        for field in ('bytes_in_use', 'bytes_reserved'):
            row[field] = row['pool'][field] if row['pool'] is not None else None
        for index, field in enumerate(('wgpu_used', 'wgpu_reserved')):
            row[field] = row['allocator'][index] if row['allocator'] is not None else None
    if seen != stages:
        raise ValueError(f'{path}: invalid stages {seen}')
    final = rows[-1]
    if (final['peak_active'], final['peak_reserved'], final['peak_total']) != (
            total + 60, param, total + 60 + (1 << 20)):
        raise ValueError('high water marks differ')
    print(path, rows[0]['device'], 'samples', len(rows))
    for stage, end, duration in [('warmup', 'hold', 10), ('hold', 'released', 60)]:
        window = [r for r in rows if r['stage'] == stage]
        seconds = (next(r['ns'] for r in rows if r['stage'] == end) - window[0]['ns']) / 1e9
        if not (duration - .01 <= seconds <= duration + .2 and 8 <= len(window) / seconds <= 10.1):
            raise ValueError(f'{stage}: incomplete window')
        print(stage, seconds, 's', len(window) / seconds, 'Hz')
    print('bytes: metric baseline peak delta stage monotonic_ns final')
    for field in ('rss', 'footprint', 'metal', 'managed', 'wgpu_used', 'wgpu_reserved',
                  'bytes_in_use', 'bytes_reserved', 'reserved', 'active'):
        peak = max((r for r in rows if r[field] is not None), key=lambda r: r[field], default=None)
        if peak is None:
            print(field, 'unavailable')
            continue
        base = rows[0][field]
        print(field, base, peak[field], peak[field] - base if base is not None else None,
              peak['stage'], peak['ns'], final[field])
    print('ledger high water: reserved active simultaneous', final['peak_reserved'],
          final['peak_active'], final['peak_total'])
    print('static', layout, total, total / 2**20, 'MiB')
    return final['pid']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['run', 'verify'])
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    paths = [args.directory / f'round-{i}.jsonl' for i in range(1, 4)]
    if args.mode == 'run':
        # Use the existing workspace test unit after check_admission.py succeeds.
        messages = Path('target/admission/cargo-test.jsonl').read_text().splitlines()
        binary, = [Path(m['executable']) for m in map(json.loads, messages)
                   if m.get('executable') and m['target']['name'] == 'pensieve_brush']
        args.directory.mkdir(parents=True, exist_ok=False)
        with binary.open('rb') as f:
            print(binary, hashlib.file_digest(f, 'sha256').hexdigest(), flush=True)
        for path in paths:
            sample(binary, path)
    if len({verify(path) for path in paths}) != len(paths):
        raise ValueError('expected three independent processes')


if __name__ == '__main__':
    main()
