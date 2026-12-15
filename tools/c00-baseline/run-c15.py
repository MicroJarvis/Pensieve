"""Additional C15 Metal runs. Run the ordinary 201 and default 4/48/300 pairs separately."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import time


def checksum(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def cache_fixture(truck, root):
    """Keep six views, all initial points, and only tracks belonging to those views."""
    images = root / 'images'
    sparse = root / 'sparse/0'
    images.mkdir(parents=True)
    sparse.mkdir(parents=True)
    original = truck / 'sparse/0'
    shutil.copyfile(original / 'cameras.bin', sparse / 'cameras.bin')
    data = (original / 'images.bin').read_bytes()
    total, = struct.unpack_from('<Q', data)
    selected = {i * total // 6 for i in range(6)}
    image_ids = set()
    offset = 8
    with (sparse / 'images.bin').open('xb') as output:
        output.write(struct.pack('<Q', len(selected)))
        for index in range(total):
            start = offset
            name_end = data.index(0, start + 64)
            n, = struct.unpack_from('<Q', data, name_end + 1)
            offset = name_end + 9 + n * 24
            if index in selected:
                image_ids.add(struct.unpack_from('<I', data, start)[0])
                name = data[start + 64:name_end].decode()
                assert Path(name).name == name
                shutil.copyfile(truck / 'images' / name, images / name)
                output.write(data[start:offset])
    assert offset == len(data) and len(image_ids) == 6
    data = (original / 'points3D.bin').read_bytes()
    offset = 8
    with (sparse / 'points3D.bin').open('xb') as output:
        output.write(data[:8])
        for _ in range(struct.unpack_from('<Q', data)[0]):
            output.write(data[offset:offset + 43])
            n, = struct.unpack_from('<Q', data, offset + 43)
            offset += 51
            tracks = [data[i:i+8] for i in range(offset, offset + 8*n, 8)
                      if struct.unpack_from('<I', data, i)[0] in image_ids]
            output.write(struct.pack('<Q', len(tracks)))
            output.writelines(tracks)
            offset += 8*n
    assert offset == len(data)


def run(root, binary, dataset, case, steps, config, probe, repeat, *, budget=4096):
    name = f'{case}-p{probe}-r{repeat}'
    prefix = root / name
    sha = checksum(binary)
    print(time.time(), binary.name, name, sha, flush=True)
    env = dict(HOME=os.environ['HOME'], PATH='/usr/bin:/bin:/usr/sbin:/sbin',
               TMPDIR=os.environ.get('TMPDIR', '/tmp'), SPIRULA_REQUIRE_RENDER_GPU='1',
               WGPU_BACKEND='metal', SPIRULA_GPU_STAGE_TIMING=str(probe))
    options = dict(schema_version=1, preset='3dgs', quality='medium', disable_viewer=True,
                   max_steps=30000)
    options.update(config)
    options.update(output_dir_prefix=str(root), output_dir_name=name)
    assert not prefix.exists() and not prefix.with_suffix('.command').exists()
    cfg = prefix.with_suffix('.config.json')
    cfg.write_text(json.dumps(options, indent=2) + '\n')
    split = ['--eval-mode', 'interval', '--eval-interval', '8']
    if case in ('legacy', 'cache', 'relocation', 'reentry', 'million-all', 'million-growth', 'coexistence'):
        split = ['--eval-mode', 'all']
    args = ['/usr/bin/time', '-l', str(binary), 'train', '--dataset', str(dataset),
            '--steps', str(steps), '--seed', '42', '--config', str(cfg),
            *split, '--memory-budget-mib', str(budget)]
    prefix.with_suffix('.command').write_text(shlex.join(args) + '\n')
    prefix.with_suffix('.env.json').write_text(json.dumps(env, indent=2) + '\n')
    prefix.with_suffix('.binary.sha256').write_text(f'{sha}  {binary}\n')
    with prefix.with_suffix('.jsonl').open('x') as stdout, prefix.with_suffix('.stderr').open('x') as stderr:
        result = subprocess.run(args, env=env, stdout=stdout, stderr=stderr)
    prefix.with_suffix('.exit').write_text(str(result.returncode) + '\n')
    assert sha == checksum(binary)
    print('exit', result.returncode, flush=True)


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    root = Path(os.environ['C15_RUN_DIR']).resolve()
    root.mkdir()
    binaries = [Path(os.environ[k]).resolve(strict=True) for k in ('C15_BASE', 'C00_BINARY')]
    truck = Path(os.environ['TRUCK_DATASET']).resolve(strict=True)
    legacy = json.loads(Path(os.environ['C00_MILLION_CONFIG']).read_text())
    ply = Path(legacy['init_ply']).resolve(strict=True)
    assert checksum(ply) == 'e31c61c5fdc0c79ba883f2da3e3aee115aeb82c6d1d06d0f9333f84fa2f55c97'
    cache_fixture(truck, root / 'six')
    for binary in binaries:
        (root / binary.name).mkdir()
    million = dict(init_ply=str(ply), init_ply_add_points=False, min_init_fraction=0,
                   cap_max=1_000_000)
    ordinary = dict(refine_every=0, noise_lr=0, noise_lr_final=0)
    growth = dict(refine_every=2, refine_start_iter=0, refine_stop_iter=8,
                  refine_stop_num_iter=4, min_renders_per_refine=0)
    relocation = dict(growth, min_opacity=0.1, dead_criterion='opacity',
                      dead_after_epochs=0.0, cap_max=136029)
    cases = [
        ('cache', 18, {}),
        ('growth', 8, growth),
        ('relocation', 8, relocation),
        ('reentry', 8, dict(steps_per_save=4, save_only_latest_checkpoint=False)),
        ('million', 8, {**million, **ordinary}),
        ('million-noise', 8, million),
        ('million-all', 8, million),
        ('legacy', 4, legacy),
    ]
    for case, steps, config in cases:
        dataset = root / 'six' if case == 'cache' else truck
        for probe, repeat in [(0, 1), (0, 2), (0, 3), (1, 1)]:
            for binary in (binaries[::-1] if repeat == 2 else binaries):
                run(root / binary.name, binary, dataset, case, steps, config, probe, repeat)
    # Additional correctness runs beyond the 4 GiB timing matrix.
    binary = binaries[1]
    expanded = dict(million, **growth, cap_max=1_010_100, growth_factor=1.005)
    for budget, case in [(4096, 'coexistence'), (8192, 'million-growth')]:
        run(root / binary.name, binary, truck, case, 6, expanded, 1, 1, budget=budget)


if __name__ == '__main__':
    main()
