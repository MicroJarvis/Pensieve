# S13.2：optimizer state migration seam

`NativeFp32Optimizer::migrate_relocation_state` implements the state half of revised
relocation for full-capacity rows. It validates unique live donor/destination indices and
active count before mutation, then clears destination moments and bias step, resets source
and destination visit counters, and carries the source score lane to the destination.
Cancellation and invalid maps leave the owner unchanged.

Model parameter geometry, appearance/SH values, quantized codecs, generation publication
and growth rollback remain separate S13.2/S15 work. Focused migration unit coverage passes
with the existing optimizer and GPU gates; this seam does not claim full relocation.
