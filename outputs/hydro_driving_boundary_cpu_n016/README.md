# Compact hydro/driving boundary: paired CPU control

Two fresh processes, 16³ cells, five events through t=0.10, JAX 0.6.2 CPU.
The control uses the existing default; the candidate enables only the explicit
hydro/driving compiler barrier. All other recorded settings and source hashes
match. Neither process uses per-step observation or full online event capture.

Both configurations pass 235 saved-field checks at rtol=1e-6, atol=1e-8,
with exact histogram counts and exact final gas-state comparisons. Their final
state hashes also match each other. Intermediate complete online states were
not captured or compared. This CPU result does not show that the boundary is
necessary or that it removes the GPU discrepancy.

Forty-four relevant unique tests pass across the boundary control, state and
step verification, product audits, pilot, driver and callback timing. The four
boundary tests include a one-step physical kick reference, rejection without
driving, an earlier diagnostic error with matching final states, and a final
state error outside a saved slice.

The imported upstream driver, physics and acceptance policy are unchanged.
The unsplit dt_max behavior is preserved for this comparison. Performance,
full-trajectory agreement, stationary turbulence, physical convergence and
periodic shock completeness are not established. The opt-in barrier remains
disabled by default pending the paired GPU control.
