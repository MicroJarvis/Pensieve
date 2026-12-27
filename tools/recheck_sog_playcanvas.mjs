// Optional native cross-check of the same files as recheck_sog.py.
// Pass the installed splat-transform ESM entry point and a profile directory.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [modulePath, run] = process.argv.slice(2);
const pc = await import(pathToFileURL(resolve(modulePath)));
const fixtures = fileURLToPath(new URL('../crates/pensieve-io/tests/fixtures/sog/', import.meta.url));

function linear(dc) {
    const value = 0.5 + dc / Math.sqrt(4 * Math.PI);
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
}

async function verify(version, upstream) {
    const name = upstream ? `upstream-v${version}` : `v${version}`;
    const input = JSON.parse(readFileSync(join(run, name + '.json'), 'utf8'));
    const mem = new pc.MemoryReadFileSystem();
    mem.set(name, new Uint8Array(readFileSync(join(upstream ? fixtures : run, name + '.sog'))));
    const zip = new pc.ZipReadFileSystem(await mem.createSource(name));
    try {
        const table = await pc.readSog(zip, 'meta.json', { logging: 'silent' });
        const count = upstream ? 128 : 261;
        const k = upstream || version === 2 ? 16 : 25;
        assert.equal(table.numRows, count);
        assert.equal(input.sh.length, count * k * 3);
        const max = { dc_coeff: 0, dc_linear: 0, ac: 0, degrees: 0 };
        for (let i = 0; i < count; ++i) {
            const row = table.getRow(i);
            const q = input.transforms.slice(10*i + 3, 10*i + 7);
            const r = [row.rot_0, row.rot_1, row.rot_2, row.rot_3];
            const dot = q.reduce((sum, v, j) => sum + v*r[j], 0);
            const cosine = Math.abs(dot) / (Math.hypot(...q) * Math.hypot(...r));
            max.degrees = Math.max(max.degrees, 360 / Math.PI * Math.acos(Math.min(1, cosine)));
            for (let c = 0; c < 3; ++c) {
                const raw = row['f_dc_' + c];
                const reference = input.sh[i*k*3 + c];
                max.dc_coeff = Math.max(max.dc_coeff, Math.abs(raw - reference));
                max.dc_linear = Math.max(max.dc_linear, Math.abs(linear(raw) - linear(reference)));
                for (let j = 1; j < k; ++j) {
                    const ac = row['f_rest_' + (c*(k-1) + j-1)];
                    max.ac = Math.max(max.ac, Math.abs(ac - input.sh[(i*k+j)*3 + c]));
                }
            }
        }
        const first = table.getRow(0);
        const limits = { dc_coeff: 0.5, dc_linear: 0.02, ac: 0.5, degrees: 1.2 };
        console.log(JSON.stringify({
            playcanvas: pc.version, revision: pc.revision, name, count, k,
            host_dc: input.sh.slice(0, 3), wire_dc: [first.f_dc_0, first.f_dc_1, first.f_dc_2],
            max, limits
        }));
        for (const [key, limit] of Object.entries(limits)) {
            assert.ok(max[key] <= limit, `${name} ${key} exceeded ${limit}`);
        }
    } finally {
        zip.close();
    }
}

for (const version of [2, 3]) {
    await verify(version, true);
    await verify(version, false);
}
