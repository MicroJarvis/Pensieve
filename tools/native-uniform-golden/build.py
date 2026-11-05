#!/usr/bin/env python3
"""Offline exact DataManager CPU/uniform/B1 oracle; never a Rust runtime dependency."""
import argparse, hashlib, json, os, runpy, shlex, subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=runpy.run_path(str(HERE.parent/'native-sampler-golden/build.py'))
sha=BASE['sha']; PIN=BASE['PIN']
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--compile-build',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    root=args.root.resolve()
    repo=Path(os.environ['SPIRULA_REFERENCE_REPO']).resolve(strict=True)
    if root.is_relative_to(repo) or root.is_relative_to(HERE.parents[1]):
        ap.error('--root must be outside both repositories')
    root.mkdir(parents=True,exist_ok=False)
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(repo),'diff','HEAD','--'])
    source,archive_hash,count=BASE['archive_source'](repo,root,False)
    build=args.compile_build.resolve(strict=True)
    commands=json.loads((build/'compile_commands.json').read_text())
    command=next(x for x in commands if x['file'].endswith('/data/DataManager.cpp'))
    original=Path(command['file']); assert original.read_bytes()==(source/'src/data/DataManager.cpp').read_bytes()
    original_source=original.parents[2]
    # Verify the entire reused source tree against the same immutable archive,
    # not only the DataManager source mentioned on the compile command line.
    for p in source.rglob('*'):
        if p.is_file():
            other=original_source/p.relative_to(source)
            assert other.is_file() and not other.is_symlink() and p.read_bytes()==other.read_bytes(), str(p)
    tokens=shlex.split(command['command'])
    def compile_file(src,out):
        cmd=list(tokens); cmd[cmd.index('-c')+1]=str(src); cmd[cmd.index('-o')+1]=str(out)
        cmd=[t.replace(str(original_source),str(source)) for t in cmd]
        with (root/(out.stem+'.compile.log')).open('w') as log:
            subprocess.run(cmd,cwd=build,stdout=log,stderr=subprocess.STDOUT,check=True)
        return cmd
    obj=root/'DataManager.cpp.o'; native_cmd=compile_file(source/'src/data/DataManager.cpp',obj)
    obs=root/'observer.o'; observer_cmd=compile_file(HERE/'main.cpp',obs)
    objects=sorted((build/'CMakeFiles/csrc_portable.dir').rglob('*.o'))
    objects=[p for p in objects if not str(p).endswith('/data/DataManager.cpp.o')]
    lib=root/'libportable.a'
    subprocess.run(['ar','rcs',str(lib),*[str(p) for p in objects],str(obj)],check=True)
    mvk=Path(os.environ['MOLTENVK_DIR']).resolve(strict=True)/'MoltenVK/static/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a'
    binary=root/'observe'
    link=['c++','-O3',str(obs),str(lib),str(build/'libss_backend_vulkan.a'),str(build/'libss_i18n.a'),str(mvk)]
    for name in ['Metal','Foundation','QuartzCore','IOSurface','IOKit','CoreGraphics','AppKit','CoreFoundation']:
        link+=['-framework',name]
    link+=['-o',str(binary)]
    with (root/'link.log').open('w') as log: subprocess.run(link,stdout=log,stderr=subprocess.STDOUT,check=True)
    raw=subprocess.check_output([str(binary),str(root/'media')],stderr=(root/'capture.log').open('w'))
    (root/'capture.json').write_bytes(raw)
    sdk=Path(subprocess.check_output(['xcrun','--show-sdk-path'],text=True).strip())/'usr/include/c++/v1'
    headers=['__algorithm/shuffle.h','__random/uniform_int_distribution.h','__random/mersenne_twister_engine.h']
    prov={'reference_commit':PIN,'archive_sha256':archive_hash,'verified_source_files':count,
          'profile':'Apple libc++ DataManager CPU/uniform/B1; no validation fetches, deficit, progressive or DISK consumption equivalence',
          'data_manager_sha256':sha(source/'src/data/DataManager.cpp'), 'data_manager_object_sha256':sha(obj),
          'observer_sha256':sha(HERE/'main.cpp'),'build_script_sha256':sha(Path(__file__)),
          'binary_sha256':sha(binary),'portable_archive_sha256':sha(lib),
          'compiler':subprocess.check_output(['c++','--version'],text=True).splitlines()[0],
          'libcpp_header_sha256':{h:sha(sdk/h) for h in headers}}
    (root/'build-provenance.json').write_text(json.dumps({'provenance':prov,'data_manager_compile':native_cmd,'observer_compile':observer_cmd,'link':link,'reused_object_sha256':{str(p.relative_to(build)):sha(p) for p in objects}},indent=2)+'\n')
    args.out.write_text(json.dumps({'schema':'spirula.native_uniform_schedule.v1','provenance':prov,'capture':json.loads(raw)},separators=(',',':'))+'\n')
    print(json.dumps({'out':str(args.out),'sha256':sha(args.out),'cases':len(json.loads(raw)['cases'])}))
if __name__=='__main__': main()
