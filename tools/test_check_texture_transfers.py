#!/usr/bin/env python3
"""Corrupt individual records in memory after checking the intact Metal captures."""
from pathlib import Path
import re
import sys

from check_deps import require
from check_model_transfers import check as model
from check_texture_transfers import check


def corrupt(verifier, log, pattern, replacement):
    edited, count = re.subn(pattern, replacement, log, count=1, flags=re.M)
    require(count == 1 and edited != log, f"missing control input: {pattern}")
    try:
        list(verifier(edited))
    except ValueError as error:
        print(f"rejected {pattern}: {error}")
    else:
        raise ValueError(f"accepted corruption: {pattern}")


if __name__ == "__main__":
    chart, training, transfers = [Path(p).read_text() for p in sys.argv[1:]]
    list(check(chart, False))
    list(check(training, True))
    list(model(transfers))
    for pattern, replacement in [
        (r"^hit device_create_bind_group 2 4 \d+", "hit device_create_bind_group 2 4 1"),
        (r"^hit render_pass_set_bind_group 1 \d+", "hit render_pass_set_bind_group 1 1"),
        (r"^hit command_encoder_begin_render_pass 1 \d+", "hit command_encoder_begin_render_pass 1 1"),
        (r"^hit texture_create_view \d+", "hit texture_create_view 1"),
        (r"^hit command_encoder_copy_texture_to_texture\n", ""),
        (r"^hit command_encoder_copy_buffer_to_texture\n", ""),
        (r"^hit queue_write_texture .*\n", ""),
        (r"^pixel frame=1 x=0 y=0 .*\n", ""),
        ("case=texture", "case=chart"),
        ("case=buffer", "case=chart"),
    ]:
        corrupt(lambda text: check(text, False), chart, pattern, replacement)
    for pattern in [r"^viewport pair generation=1 slot=1 .*\n",
                    r"^viewport notify generation=1 event=Render.*\n",
                    r"^viewport notify generation=1 event=Release.*\n",
                    r"^viewport unregister image=.*\n", r"^viewport read generation=1 .*\n"]:
        corrupt(lambda text: check(text, True), training, pattern, "")
    corrupt(model, transfers, r"^probe_queue_write_staging_buffer .*\n", "")
    corrupt(model, transfers, r"^viewport complete binding=.*\n", "")
    corrupt(model, transfers, r"^frame=2 dispatches=", "frame=3 dispatches=")
    corrupt(model, transfers, r"hit count = 12$", "hit count = 13")
