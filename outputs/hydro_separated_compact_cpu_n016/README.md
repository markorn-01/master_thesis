# Separated hydro/analysis pilot: CPU validation

16³ cells, five events through t=0.10, JAX 0.6.2 CPU. Both online and retained-state
modes reuse one explicitly compiled hydro advance; the analyzer is compiled and
called separately. The complete padded loop carry, including OU phases, pattern
index, key and amplitude, persists between host-dispatched intervals.

Normal compact mode captures no full online event states; it compares all 235 saved fields and the final full gas state. Intermediate full-state equality is not claimed.

Both modes take 14 hydro steps, grouped as [2,3,4,5]. The driving histories and
final gas states are exact. Audit and normal compact saved products also match
exactly across their separate CPU runs. No step observer or barrier is enabled.
49 relevant tests pass, including preserved carry versus deliberate reseeding,
a zero-driving physical control and double-precision compatibility with the
existing scheduled solver before the first OU switch.

The new mode is not assumed to be bytewise equivalent to the old whole-program
solver. The audit directory's legacy_compatibility_probe.json preserves negative
8³ comparisons: small float32 differences, and larger double-precision divergence
near a pattern switch with different iteration counts. Those results remain
failures; no tolerance was relaxed. Shared-executable online/offline consistency
is an execution check, not independent physics validation or proof of a specific
compiler optimization. This CPU result does not establish a GPU fix.

No existing public time-integration default or imported driver was changed by
this new mode. The unsplit dt_max behavior, short startup scope, nonwrapping
shock finder and source-free hydro restriction remain. Host dispatch costs need
fresh measurement; prior performance figures do not apply.
