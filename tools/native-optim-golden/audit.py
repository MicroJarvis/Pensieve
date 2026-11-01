#!/usr/bin/env python3
"""Independent observation checks, never part of the Rust training runtime."""
import argparse
import json
import math
from pathlib import Path
import struct


def floats(bits):
    return struct.unpack('<' + 'f' * len(bits), struct.pack('<' + 'I' * len(bits), *bits))


def check(cases):
    total = 0
    for c in cases:
        n, cap = c['count'], c['capacity']
        widths = [3, 4, 3, 1, 3, 3 * (c['sh'] * (c['sh'] + 2) + 2 * c['sb'])]
        names = ['means', 'quats_wxyz', 'scales_log', 'opacities_logit', 'features_dc', 'features_sh']
        for stage in ['input', 'grad', 'm1', 'm2', 'output', 'output_grad', 'output_m1', 'output_m2']:
            assert set(c[stage]) == set(names), (c['name'], stage)
            for name, width in zip(names, widths):
                v = c[stage][name]
                assert len(v) == cap * width, (c['name'], stage, name)
                assert all(math.isfinite(x) for x in floats(v)), (c['name'], stage, name)
                assert all(x == 0 for x in v[n * width:]), (c['name'], stage, name, 'padding')
                if stage.startswith('output'):
                    total += len(v)
        for field in ['radii', 'steps', 'visits', 'output_score', 'output_visits']:
            assert len(c[field]) == cap, (c['name'], field)
            assert all(x == 0 for x in c[field][n:]), (c['name'], field, 'padding')
        assert all(math.isfinite(x) for x in floats(c['output_score']))
    return total


def sam_error(c, scale_stage, quat_stage='input', opacity_stage='input'):
    """Compare geometric SAM moments against pre/post snapshots, in f64.

    This diagnostic is not an alternative native oracle. It names the concrete
    buffer-read timing seen in dumped MSL and rejects competing interpretations.
    """
    n = c['count']
    g = floats(c['grad']['means'])
    previous = floats(c['m1']['means'])
    actual = floats(c['output_m1']['means'])
    scales = floats(c[scale_stage]['scales_log'])
    quats = floats(c[quat_stage]['quats_wxyz'])
    opacity = floats(c[opacity_stage]['opacities_logit'])
    beta = floats([0x3f666666])[0]
    errors = []
    score_errors = []
    scores = floats(c['output_score'])
    for i in range(n):
        q = quats[4*i:4*i+4]
        norm = math.sqrt(sum(x*x for x in q))
        w, x, y, z = [v / norm for v in q]
        r = [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
             [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
             [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
        v = [c['config']['grad_scale'] * x for x in g[3*i:3*i+3]]
        sv = [sum(r[j][k] * v[j] for j in range(3)) * math.exp(scales[3*i+k]) for k in range(3)]
        factor = math.sqrt(2 * math.log(max(255 / (1+math.exp(-opacity[i])), 1.00001)))
        prediction = [beta*previous[3*i+j] + (1-beta)*factor*sum(r[j][k]*sv[k] for k in range(3)) for j in range(3)]
        errors += [abs(prediction[j]-actual[3*i+j]) for j in range(3)]
        score_errors.append(abs(math.exp(max(scales[3*i:3*i+3])) * math.sqrt(sum(x*x for x in v)) - scores[i]))
    return {'mean_m1_max_abs': max(errors), 'score_max_abs': max(score_errors)}


def audit(data):
    cases = data['cases']
    total = check(cases)
    low = next(c for c in cases if c['name'] == 'sam_lr_scale_zero')
    high = next(c for c in cases if c['name'] == 'sam_lr_scale_large')
    assert low['count'] == high['count'] and low['repeats'] == high['repeats'] == 1
    assert low['config']['scale_agnostic'] and high['config']['scale_agnostic']
    assert {k for k in low['config'] if low['config'][k] != high['config'][k]} == {'lr_scales'}
    for field in ['input', 'grad', 'm1', 'm2', 'radii', 'steps', 'visits']:
        assert low[field] == high[field], ('uncontrolled input difference', field)
    assert low['output_m1']['means'] != high['output_m1']['means']
    alternatives = {
        'pre_scale_pre_quat_pre_opacity': sam_error(high, 'input'),
        'post_scale_pre_quat_pre_opacity': sam_error(high, 'output'),
        'post_scale_post_quat_pre_opacity': sam_error(high, 'output', 'output'),
        'post_scale_pre_quat_post_opacity': sam_error(high, 'output', 'input', 'output'),
    }
    best = alternatives['post_scale_pre_quat_pre_opacity']
    assert best['mean_m1_max_abs'] < 2e-8 and best['score_max_abs'] < 2e-8, alternatives
    assert alternatives['pre_scale_pre_quat_pre_opacity']['mean_m1_max_abs'] > 1e-4, alternatives
    for name in ['post_scale_post_quat_pre_opacity', 'post_scale_pre_quat_post_opacity']:
        assert alternatives[name]['mean_m1_max_abs'] > 10 * best['mean_m1_max_abs'], alternatives
    return {'cases': len(cases), 'finite_output_parameter_gradient_moment_floats': total,
            'controlled_pair': [low['name'], high['name']], 'sam_read_timing_diagnostic': alternatives}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--repeat', type=Path)
    args = parser.parse_args()
    data = json.loads(args.capture.read_text())
    result = audit(data)
    if args.repeat:
        assert data['cases'] == json.loads(args.repeat.read_text())['cases'], 'native recapture differs'
        result['native_recapture_bit_identical'] = True
    print(json.dumps(result, indent=2))
