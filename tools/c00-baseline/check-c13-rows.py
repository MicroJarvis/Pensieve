"""Check actual post-Adam geometry exports, including both Metal covariance controls."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import numpy as np

MODES = ('serial', 'serial-repeat', 'batch', 'default', 'replay')
ENDPOINTS = ('3033545937', '3033545938')
LIMIT = 2e-5


def check(root, controlled=False):
    frame = json.loads((root / 'truck-frame.json').read_text())
    assert frame['frame'] == 233 and frame['count'] == 136029
    if controlled:
        assert frame['model_sha256'] == '4164fe347d2951734b3876a1cac938febaa864a4f506ff6d0ee9c9bdeb030e9f'
        assert frame['q1_sha256'] == 'd86354e8bc66cbf20598695859cf14cd09922521e2bae8e8be7fa0c70edbfa4c'
        for key in ['model', 'q1']:
            with (root / ('truck-'+key+'.bin')).open('rb') as f:
                assert hashlib.file_digest(f, 'sha256').hexdigest() == frame[key+'_sha256']
        log = root.with_suffix('.log').read_text()
        records = re.findall(r'review mode=(\S+).*?review raster=(\[.*?\]).*?review gradient=(\[.*?\])', log, re.S)
        assert [m for m, _, _ in records] == list(MODES)
        assert 'test result: ok. 1 passed' in log
        if root.name in ENDPOINTS:
            for mode, raw, gradient in records:
                cov = np.asarray(json.loads(raw), dtype='<f4').view('<u4')[6:9].tolist()
                assert cov == [int(root.name),866170373,3028943362], (mode, cov)
                print(root.name, mode, 'projection', json.loads(gradient)[4:8])
    rows = {}
    for mode in MODES:
        data = root / (mode+'-updated.bin')
        assert data.stat().st_size == 130587840
        if controlled:
            with data.open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            assert mode+' updated bytes=130587840 sha256='+digest in log
        rows[mode] = np.memmap(data, '<f4', mode='r', shape=(136029, 48))
    failed = []
    for left, right in itertools.combinations(MODES,2):
        a,b=rows[left],rows[right]
        assert np.array_equal(a[:,45:47].view('<u4'),b[:,45:47].view('<u4'))
        delta=np.abs(a[:,:11].astype(float)-b[:,:11])
        assert np.isfinite(delta).all()
        worst=np.unravel_index(delta.argmax(),delta.shape)
        print(root.name,left,right,'max',delta.max(),'rotation',delta[:,3:7].max(),'row/column',worst)
        if delta.max()>LIMIT:
            failed.append((left,right,worst,delta.max()))
    if failed:
        raise ValueError(('published update exceeds 2e-5',failed))
    return np.array([rows[m][89922,3:7] for m in MODES],dtype=float)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--controls',action='store_true')
    args=parser.parse_args()
    if args.controls:
        results=[check(args.root/name, True) for name in (*ENDPOINTS,'natural')]
        delta=np.ptp(np.vstack(results),axis=0)
        print('89922 cross-control spread',delta)
        assert delta.max()<=LIMIT
    else:
        check(args.root)
