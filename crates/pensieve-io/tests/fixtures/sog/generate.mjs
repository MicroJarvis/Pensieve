import { Column, DataTable, MemoryFileSystem, writeSog } from './package/dist/index.mjs';
import { writeFileSync } from 'node:fs';
const names = ['x','y','z','rot_0','rot_1','rot_2','rot_3','scale_0','scale_1','scale_2','f_dc_0','f_dc_1','f_dc_2','opacity',...Array.from({length:9},(_,i)=>'f_rest_'+i)];
const rows = Array.from({length:257}, (_,i) => {
    const t = i / 256, a = i * 0.04;
    return [t*4 - 2, -t, t*2, Math.cos(a), 0, -Math.sin(a), 0, -1-t, -2+t, -2-t, t, -t, t*0.5, 6*t-3, ...Array.from({length:9},(_,j)=>0.02*(j+1)*Math.cos(a+j))];
});
for (const version of [2,3]) {
    const dataTable = new DataTable(names.map((name,i)=>new Column(name,Float32Array.from(rows,row=>row[i]))));
    const fs = new MemoryFileSystem();
    const filename = 'playcanvas-v'+version+'.sog';
    await writeSog({version, dataTable, filename, bundle:true, iterations:4, paletteSize:64, logging:'silent'}, fs);
    writeFileSync(filename, fs.results.get(filename));
}
