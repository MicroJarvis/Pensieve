#!/usr/bin/env python3
"""Fresh archived Slang SH/SB forward/VJP oracle; never a Rust runtime dependency."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

PIN = '9a24f09927944a795e7ba1bd8243a625bf419479'
HERE = Path(__file__).resolve().parent

def block(text, marker):
    if text.count(marker) != 1:
        raise RuntimeError('nonunique pinned seam: ' + marker)
    start = text.index(marker)
    end = text.index('{', start) + 1
    depth = 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    repo = os.environ['SPIRULA_REFERENCE_REPO']
    slang = Path(os.environ['SLANGC']).resolve()
    paths = ['src/backend/vulkan/shaders/sh_vjp.slang', 'src/shaders/spherical_beta.slang']
    sources = [subprocess.check_output(['git','-C',repo,'show',f'{PIN}:{p}']) for p in paths]
    exact = '\n'.join([block(sources[0].decode(), 'float3 _shv_forward('),
                       block(sources[0].decode(), 'void _shv_dir_vjp('), sources[1].decode()])
    cases=[]
    for stored in range(5):
        for active in range(stored+1):
            for lobes in [0,1,4,8]:
                for probe in range(4):
                    # Non-axis directions, SH-clamped channels, negative RGB,
                    # inactive SH cells, and narrow/wide SB exponents.
                    direction=[[.3,-.7,-2.],[-1.2,.4,.9],[.8,.6,.003],[-.4,-.5,-.8]][probe]
                    row=[((j*17+probe*7)%31-15)*.03125 for j in range(120)]
                    base=stored*(stored+2)
                    for l in range(lobes):
                        row[3*(base+2*l):3*(base+2*l)+6]=[.2,-.3,.7, .3+l*.4,-.5+l*.7, -2.5+l*.4]
                    inputs=[active,lobes,base]+direction+[.4,-3.,1.1]+[.7,-.2,.5]+row
                    cases.append({'stored_sh':stored,'active_sh':active,'sb_lobes':lobes,'probe':probe,'input':inputs})
    # Exact clamp convention and zero direction are only defined here for SH0
    # without SB; production skips color evaluation for culled splats.
    cases.append({'stored_sh':0,'active_sh':0,'sb_lobes':0,'probe':4,
                  'input':[0,0,0,0,0,0,-.5/0.2820947917738781,0,1,1,2,3]+[0]*120})
    for direction in [[1e-5,0,1], [0,0,-1], [1e-3,0,1]]:
        row=[0.0]*120
        row[:6]=[.4,-.2,.7,1.5707963267948966,0,-2.5]
        cases.append({'stored_sh':0,'active_sh':0,'sb_lobes':1,'probe':5,
                      'input':[0,1,0]+direction+[-3,0,1]+[.7,-.2,.5]+row})
    with tempfile.TemporaryDirectory(prefix='spirula-view-color-') as tmp:
        root=Path(tmp)
        source=exact+'\n'+(HERE/'oracle.slang').read_text()
        (root/'oracle.slang').write_text(source)
        subprocess.run([str(slang),str(root/'oracle.slang'),'-target','cpp','-entry','observe','-stage','compute','-o',str(root/'generated.cpp')],check=True)
        subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-I'+str(root),str(HERE/'main.cpp'),'-o',str(root/'oracle')],check=True)
        payload=struct.pack('<I',len(cases))+b''.join(struct.pack('<132f',*c['input']) for c in cases)
        raw=subprocess.check_output([str(root/'oracle')],input=payload)
        if len(raw)!=len(cases)*129*4: raise RuntimeError('oracle output size')
        values=struct.unpack('<'+'I'*(len(raw)//4),raw)
        for i,c in enumerate(cases):
            c['input_bits']=list(struct.unpack('<132I',struct.pack('<132f',*c.pop('input'))))
            c['output_bits']=list(values[i*129:(i+1)*129])
        result={'schema':'spirula.view_color_fp32.v1','reference_commit':PIN,
                'source_sha256':dict(zip(paths,map(sha,sources))), 'component_seam_sha256':sha(exact.encode()),
                'observer_sha256':sha((HERE/'oracle.slang').read_bytes()),
                'driver_sha256':sha((HERE/'main.cpp').read_bytes()),
                'slangc_sha256':sha(slang.read_bytes()),
                'slang_version':subprocess.check_output([str(slang),'-version'],stderr=subprocess.STDOUT,text=True).strip(),
                'compiler':subprocess.check_output(['c++','--version'],text=True).splitlines()[0],
                'profile':'actual production _shv_forward/_shv_dir_vjp/sb_lobe_color/sb_lobe_vjp; Slang CPU cpp; O3 no fast-math; wrapper clamp/composition; not native GPU proof',
                'cases':cases}
        json.dump(result,sys.stdout,indent=2); print()

if __name__=='__main__': main()
