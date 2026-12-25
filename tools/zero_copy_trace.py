"""Emit the LLDB command file for the pinned arm64 debug ABI."""
# Read only initialized descriptor fields. A zero size denotes an unsized binding.
ENTRY = ('*[f"{r(a+40,4)}:{r(a)}:{r(a+8)}:{r(a+16) if r(a)==0 else 0}:'
         '{r(a+32) if r(a)==0 and r(a+24)==1 else 0}" '
         'for a in range(r(d+8),r(d+8)+48*r(d+16),48)]')
EXTENT = "r(x(4),4),r(x(4)+4,4),r(x(4)+8,4)"
PROBES = {
    "adapter_request_device": "x(1)",
    "device_create_texture": "x(1)",
    "texture_create_view": "x(1)",
    "device_create_buffer": "x(1)",
    "device_create_bind_group": "x(1),r(d+16)," + ENTRY,
    "compute_pass_set_bind_group": "x(2),x(3),x(5)",
    "compute_pass_dispatch_workgroups": "x(2),x(3),x(4)",
    "command_encoder_begin_render_pass": "r(d+16),r(r(d+8))",
    "render_pass_set_bind_group": "x(2),x(3),x(5)",
    "render_pass_draw": "x(2),x(3),x(4),x(5)",
    "render_pass_draw_indexed": "x(2),x(3),x(4),x(5),x(6)",
    "register_native_texture_with_sampler_options": "",
    "queue_write_buffer": "x(1),x(2),x(3),x(5)",
    "queue_validate_write_buffer": "x(1),x(2),x(3),x(4)",
    "queue_write_staging_buffer": "x(1),x(2),x(3)",
    "queue_write_texture": "x(1),r(d),x(4),r(x(6),4),r(x(6)+4,4),r(x(6)+8,4)",
    "command_encoder_copy_buffer_to_buffer": "x(2),x(3),x(4),x(5),x(6),x(7)",
    "command_encoder_copy_texture_to_texture": "r(d),r(x(3))," + EXTENT,
    "command_encoder_copy_texture_to_buffer": "r(d),r(x(3)),r(x(3)+8),r(x(3)+16),r(x(3)+24)," + EXTENT,
    "command_encoder_copy_buffer_to_texture": "r(d),r(d+8),r(d+16),r(d+24),r(x(3))," + EXTENT,
    "buffer_map_async": "x(1)",
    "device_poll": "x(1)",
    "queue_submit": "x(1),x(3)",
}


def symbol(name):
    owner = "egui_wgpu::renderer::Renderer" if name.startswith("register_") else "wgpu_core::global::Global"
    return f"<{owner}>::{name}"


def commands():
    for i, (name, args) in enumerate(PROBES.items(), 1):
        yield f"breakpoint set -n '{symbol(name)}' -K false"
        body = ('p=frame.GetThread().GetProcess(); x=lambda i:frame.FindRegister("x"+str(i)).unsigned; '
                'r=lambda a,n=8:p.ReadUnsignedFromMemory(a,n,lldb.SBError()); d=x(2); '
                f'print("hit {name}",{args + "," if args else ""}flush=True); return False')
        yield f"breakpoint command add -s python -o '{body}' {i}"
    yield "run"
    yield "breakpoint list"


if __name__ == "__main__":
    print(*commands(), sep="\n")
