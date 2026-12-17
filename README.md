# Detection, Tracking, and Visualization of Shocks in Hydrodynamic Simulations

**Master's thesis — Quang Minh Ngo**<br>
M.Sc. Data and Computer Science, Heidelberg University · December 2026<br>
Supervisor: Dr. Tobias Buck · Second supervisor: Prof. Filip Sadlo

This repository contains the implementation, experiments, validation tests, and visualization products developed for my master's thesis. The project extends a two-dimensional shock finder from a preceding practicum into an online three-dimensional shock-analysis workflow built on the JAX-based hydrodynamics framework `astronomix`.

The workflow detects shock surfaces, estimates their local strength, groups nearby surface samples, tracks geometric structures across simulation time, and measures irreversible thermalization power and accumulated dissipated energy with explicit area and time coverage.

[How to run](#how-to-run) · [Research roadmap](#research-roadmap) · [Key results](#key-results) · [Repository layout](#repository-layout)

![Animated evolution of four stellar winds in driven hydrodynamic turbulence](outputs/phase6_four_wind_gpu_validation/four_winds_turbulence_n064.gif)

*Animated evolution of the matched-budget 64³ four-wind turbulence control run.*

![Gas density, detected shocks and geometric segments at three times](outputs/phase6_four_wind_snapshots_n256/three_times_comparison.png)

*Final 256³ four-wind turbulence simulation: gas density, detected shock surfaces and geometric tracking segments before and after wind activation (thesis Figure 6.2).*

## How to run

Run commands from the repository root. The version of `astronomix` used in the experiments is included in this repository; no separate installation of astronomix is required.

### 1. Environment setup

The thesis GPU runs used Python 3.12 and CUDA-enabled JAX. The commands below use Bash.

```bash
git clone https://github.com/markorn-01/master_thesis.git
cd master_thesis
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For a compatible NVIDIA GPU/CUDA 12 environment:

```bash
python -m pip install -r cluster/requirements-helix.txt
```

Alternatively, for small CPU experiments, adapt the checked-in GPU requirements to use CPU JAX:

```bash
sed 's/^jax\[cuda12\]/jax/' cluster/requirements-helix.txt > .venv/requirements-cpu.txt
python -m pip install -r .venv/requirements-cpu.txt
```

Install only the requirements for your intended backend. The CPU adaptation is not a separately validated lockfile. See [IWR GPU notes](cluster/IWR.md) and [Helix setup](cluster/HELIX.md) for cluster-specific guidance. The Helix job documents the isolated-bubble workflow, not the final turbulence run.

### 2. Quick start: isolated wind bubble on CPU

Run a small 32³ bubble with online diagnostics and stored-state verification:

```bash
JAX_PLATFORMS=cpu python -m experiments.wind_bubble.run_online_bubble \
  --num-cells 32 --num-analysis 5 --t-end 0.20 \
  --save-surfaces --track-shocks --integrate-energy --verify-offline \
  --output-dir outputs/readme_single_bubble_n032
```

Run controlled opposing-front tests:

```bash
JAX_PLATFORMS=cpu python -m experiments.shock.check_colliding_shocks \
  --resolutions 32 64 \
  --output-dir outputs/readme_colliding_shocks
```

Use a new output directory for each run. These small experiments are intended for development and correctness checks, not production-resolution validation. See [online single-bubble analysis](experiments/wind_bubble/ONLINE_ANALYSIS.md) and [temporal measurements](experiments/wind_bubble/ONLINE_TEMPORAL.md).

### 3. Reproduce the final 256³ turbulence experiment on GPU

Activate your CUDA-enabled environment on a GPU machine. Request or select an authorized GPU; do not run production jobs on a login node.

```bash
git rev-parse HEAD
nvidia-smi
# Keep the GPU assignment provided by your scheduler.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m experiments.wind_bubble.check_gpu_environment
```

The following configuration follows thesis Sections 5.2.1 and 6.1. The committed 32³ metadata file supplies the reference discrete injection budget, allowing the prescribed source mass rates and mechanical powers to be matched across resolutions.

```bash
BUDGET=outputs/phase6_four_wind_gpu_validation/n032_metadata.json
RUN="four_wind_n256_$(date +%Y%m%d_%H%M%S)"
OUT="outputs/$RUN"

python -u -m experiments.turbulence.run_four_wind_pilot \
  --num-cells 256 --num-analysis 73 --t-end 0.45 \
  --pressure 0.5 --cfl 0.4 --dt-max 0.005 \
  --driving-velocity 2.0 --seed 42 \
  --source-strengths 1.5 1.0 0.75 0.75 \
  --source-start-times 0.25 0.27 0.29 0.31 \
  --wind-radius 0.0625 --wind-velocity 10.0 \
  --match-source-budget "$BUDGET" \
  --require-gpu --output-dir "$OUT"
```

Tracking and thermalization measurements are enabled by default in this runner. The 256³ experiment is computationally demanding, especially the CPU-side temporal matcher. For an initial GPU trial, use 32³ or 64³ and a different output directory. Use a persistent terminal session or cluster scheduler for long runs.

Check completion:

```bash
python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path
run = Path(sys.argv[1])
meta = json.loads((run / 'metadata.json').read_text())
checks = json.loads((run / 'checks.json').read_text())
times = meta['actual_times']
assert meta['status'] == 'complete', meta['status']
assert checks['passed'], 'Run checks failed'
assert len(times) == 73 and abs(times[-1] - 0.45) < 1e-6
print(f'Checks passed: {len(times)} events, t={times[-1]:.5f}')
PY
```

The workflow saves scalar histories, histograms, selected gas slices, sparse surface catalogs, group associations, power, energy and coverage records instead of retaining a full gas snapshot at every analysis event. See [four-wind development and verification notes](experiments/turbulence/FOUR_WIND_APPLICATION.md), which document the earlier 32³/64³ experiments.

### 4. Generate figures and animations

Copy the completed run directory from the GPU host if needed and set `OUT` to its local path. These scripts read saved diagnostics without evolving the gas again.

```bash
python -m experiments.turbulence.plot_four_wind_snapshots \
  "$OUT/online" "$OUT/three_times_comparison.png"

python -m experiments.turbulence.plot_four_wind_snapshots \
  "$OUT/online" "$OUT/final_slices.png" --final-slices

python -m experiments.turbulence.plot_four_wind_segment \
  "$OUT/online" "$OUT/segment_t72_history.png" --segment 72
```

T72 is the segment analyzed in the thesis. For a different run, choose a segment ID from `$OUT/online/tracking/energy/history.csv`.

#### Optional animation for a verified pilot

The animation checks the online run against an offline replay. It requires `equivalence.json`, `tracking_equivalence.json`, and `energy_equivalence.json`. The 256³ run above omits these offline reports. Stored-state verification is limited to grids of 64³ or smaller.

For a separate 32³ pilot, run both commands from the same checkout on the GPU host so the recorded source and input paths remain available.

```bash
PILOT="outputs/readme_pilot_n032_$(date +%Y%m%d_%H%M%S)"
python -m experiments.turbulence.run_four_wind_pilot \
  --num-cells 32 --num-analysis 73 --t-end 0.45 \
  --pressure 0.5 --cfl 0.4 --dt-max 0.005 \
  --driving-velocity 2.0 --seed 42 \
  --verify-offline --require-gpu --output-dir "$PILOT"

python -m experiments.turbulence.animate_four_wind \
  "$PILOT" --fps 3 --output-dir "${PILOT}_animation"
```

### 5. Tests and performance benchmark

```bash
JAX_PLATFORMS=cpu python -m unittest \
  tests.experiments.test_four_wind_turbulence \
  tests.experiments.test_periodic_group_energy \
  tests.experiments.test_four_wind_production
```

The full suite also includes historical checks that require the exact source files recorded for a saved experiment. For example, the [three-bubble collision audit](experiments/wind_bubble/COLLISION_DETECTION_AUDIT.md#matching-replay) compares source hashes against commit `af1c786`. Its fingerprint test fails on the current code. Keep the original manifests intact when reproducing these experiments.

To repeat the 256³ diagnostics-only versus full tracking benchmark in the GPU environment:

```bash
python -m experiments.turbulence.benchmark_four_wind \
  --num-cells 256 --num-analysis 73 --t-end 0.45 \
  --pressure 0.5 --cfl 0.4 --dt-max 0.005 \
  --driving-velocity 2.0 --seed 42 \
  --source-strengths 1.5 1.0 0.75 0.75 \
  --source-start-times 0.25 0.27 0.29 0.31 \
  --wind-radius 0.0625 --wind-velocity 10.0 \
  --match-source-budget outputs/phase6_four_wind_gpu_validation/n032_metadata.json \
  --repeats 3 --require-gpu \
  --output-dir outputs/readme_four_wind_benchmark_n256
```

The benchmark runs both modes with a warmup and three measured repetitions per mode and verifies the products outside the timed interval. Inspect `summary.csv` and `benchmark.json`. Use a smaller grid for preliminary benchmarks; the production benchmark takes many hours on the tested hardware.

## Research roadmap

The project progressed from controlled reference problems to interacting wind bubbles and finally a turbulent periodic domain. Each stage introduced a new challenge in detection, tracking or measurement.

```mermaid
flowchart TD
    A["2D shock finder (practicum)"] --> B["3D shock detection and validation"]
    B --> C["Isolated wind bubble: online analysis and front histories"]
    C --> D["Two interacting bubbles: grouping and association"]
    D --> E["Three bubbles: streaming tracking and surface visualization"]
    E --> F["Four bubbles: unequal strengths, staggered starts and energy"]
    F --> G["Four winds in driven turbulence (256³)"]
```

### 1. Extending the 2D shock finder to 3D

The thesis extends representative surface selection to three dimensions, refines surface positions below the grid-cell scale, and samples the upstream and downstream gas along continuous normals beyond the numerical shock zone. Sampled pressure jumps provide local Mach estimates through the Rankine–Hugoniot relations. Controlled tests examine recovery of nearby opposing fronts.

![Controlled opposing shocks and corrected recovery](outputs/colliding_shocks_correction_review_n032_n064/corrected_close_fronts.png)

*Development-stage controlled tests at 32³/64³; thesis Chapter 3 reports the final 256³ validation.*

[Shock finder implementation](astronomix/_physics_modules/_shock_finder/) · [Shared analyzer](experiments/shock/analyze_state.py) · [Opposing-front experiments](experiments/shock/COLLIDING_SHOCKS.md)

### 2. Isolated stellar-wind bubble

The isolated bubble introduces curved forward and reverse shocks and provides a controlled reference for radius and Mach estimates. The analysis develops from saved snapshots into scheduled online diagnostics, radial front histories and thermalization measurements.

![Single-bubble shock evolution](outputs/single_bubble_evolution_iwr_n064/shock_evolution.gif)

*64³ isolated-bubble animation.*

<details>
<summary>Mach and sampled density-ratio distributions (GIF)</summary>

![Single-bubble shock distributions](outputs/single_bubble_distributions_iwr_n064/shock_distributions.gif)

</details>

[256³ radial profiles](outputs/single_bubble_energy_n256/radial_verification_profiles.png) · [Resolution study](outputs/wind_bubble_convergence_gpu/wind_bubble_convergence.png) · [Online workflow](experiments/wind_bubble/ONLINE_ANALYSIS.md)

### 3. Two interacting wind bubbles

When expanding bubbles meet, radial labels are no longer sufficient. This stage explores spatial grouping, compatible surface normals, changing connectivity and associations between successive catalogs.

![Two interacting bubbles: detected surfaces and group histories](outputs/two_bubbles_event_history_surfaces_v1_n128/event_history_surfaces.gif)

*128³ two-bubble experiment.*

[Controlled tracking](experiments/astrolink/CONTROLLED_TRACKING.md) · [Temporal associations](experiments/astrolink/TEMPORAL_ASSOCIATIONS.md) · [Event tracking application](experiments/wind_bubble/EVENT_TRACKING_APPLICATION.md)

### 4. Three wind bubbles

The three-source experiments extend streaming tracking to more complex connectivity. Surface reconstruction provides an additional visualization layer for inspecting interacting fronts.

![Three-bubble online tracking](outputs/three_bubble_online_tracking_demo_n064/animation/three_bubble_group_evolution.gif)

![Three-bubble display mesh cutaway](outputs/three_bubble_adaptive_sequence_final_n064/thesis_smooth_mesh_cutaway.png)

*64³ three-bubble experiment. The second image shows a display mesh (thesis Figure 5.3). Quantitative measurements use the original detected samples rather than reconstructed triangles.*

[Online three-bubble demo](experiments/wind_bubble/ONLINE_THREE_BUBBLE_DEMO.md) · [Surface reconstruction notes](experiments/wind_bubble/SURFACE_DISPLAY_RESEARCH.md)

### 5. Four interacting wind bubbles

The four-source experiments progress from simultaneous equal-strength sources to unequal strengths and staggered activation. Tracking accounts for one-to-one continuations, combinations and separations. Measured thermalization power is integrated along accepted continuation segments using usable-surface and strict coverage policies.

![Equal and unequal wind strengths compared](outputs/four_bubbles_equal_unequal_comparison_n064/event_0016_comparison.png)

<details>
<summary>Unequal-strength four-bubble tracking (GIF)</summary>

![Unequal four-bubble geometric histories](outputs/four_bubbles_unequal_surfaces_history_n064/surfaces_and_history.gif)

</details>

![Four bubbles with staggered starts](outputs/four_bubbles_staggered_combined_animation_n064/staggered_bubbles_combined.gif)

*64³ controlled experiments in an initially uniform medium, without turbulent driving.*

[Equal-strength pilot](experiments/wind_bubble/FOUR_BUBBLE_PILOT.md) · [Unequal-strength pilot](experiments/wind_bubble/FOUR_BUBBLE_UNEQUAL_PILOT.md) · [Staggered starts and energy accounting](experiments/wind_bubble/STAGGERED_FOUR_BUBBLES.md)

### 6. Four winds in driven hydrodynamic turbulence

The final application combines periodic shock detection, geometric grouping and temporal tracking, online power and energy measurement, and visualization. Turbulent driving starts before the first wind activates.

| Parameter | Final application |
| --- | --- |
| Grid | 256³ uniform Cartesian cells |
| Domain | Periodic unit cube |
| Gas | Adiabatic ideal gas, γ = 5/3 |
| Initial density / pressure | 1 / 0.5 (code units) |
| Driving velocity parameter / seed | 2 / 42 |
| Relative wind strengths | 1.5, 1.0, 0.75, 0.75 |
| Activation times | 0.25, 0.27, 0.29, 0.31 |
| Injection radius / terminal speed | 0.0625 / 10 |
| Analysis schedule | 73 events, t = 0–0.45, interval 0.00625 |

![Final density slices with shock samples colored by geometric segment](outputs/phase6_four_wind_snapshots_n256/final_slices_n256.png)

*Final 256³ density slices at t = 0.45 (thesis Figure 6.1). Gold stars indicate wind-source positions.*

[Four-wind runner](experiments/turbulence/run_four_wind_pilot.py) · [Final 256³ figures](outputs/phase6_four_wind_snapshots_n256/) · [32³/64³ GPU validation artifacts](outputs/phase6_four_wind_gpu_validation/)

## Key results

| Experiment | Observation reported in the thesis |
| --- | --- |
| Isolated 256³ wind bubble | Forward-shock radius differs from the analytic expansion reference by approximately 0.54%; pressure-jump Mach estimate is about 5.6% lower than the expansion-speed estimate. |
| Prescribed planar fronts | Both opposing fronts recovered at a separation of two grid spacings. |
| 256³ turbulent application | Dominant geometric segment T72 exists before wind activation and persists through the final time. |
| T72 thermalization | The measured dissipated energy reaches 0.8912 code units. The usable-surface policy accepts all 36 intervals, with 99.48% to 99.93% usable area. The strict policy accepts none. |

![T72 power, accumulated energy, area and time coverage](outputs/phase6_four_wind_snapshots_n256/segment_t72_history.png)

*Energy history of T72 (thesis Figure 6.3). Full temporal coverage does not imply full spatial coverage.*

### Computational performance

The timings below come from the 256³ benchmark reported in the thesis. The committed 32³ and 64³ pilot results cover separate runs. The 256³ benchmark used an NVIDIA TITAN Xp with three measured trials per configuration. Compilation, warmup and final verification were excluded from the measured runtime.

| Configuration | Median runtime | Range |
| --- | ---: | ---: |
| Diagnostics only | 61.40 min | 61.39–61.45 min |
| Diagnostics + tracking and energy | 593.25 min | 590.44–593.68 min |

The tracked workflow took **9.66×** as long as diagnostics alone. Final gas and driving states, solver iteration counts and diagnostic schedules matched across the tested configurations. Profiling one consecutive event pair identified host-side candidate processing and bookkeeping as priorities for optimization. These timings are specific to the tested configuration.

### Interpretation and limitations

- Geometric groups may contain several physical shock fronts. Segment IDs describe geometric continuity, not material trajectories or source ownership.
- Energy integrates measured power over usable patches and accepted intervals; missing patches are not extrapolated. Area coverage is not an uncertainty bound on energy.
- T72 predates wind activation. Its thermalization cannot be attributed exclusively to stellar winds. A matched wind-free control would help investigate their contribution.
- Hydrodynamics and local shock diagnostics run on the GPU; grouping, temporal matching and energy accounting run on the host. Display meshes are not used in quantitative measurements.

## Repository layout

| Directory | Contents |
| --- | --- |
| [astronomix/](astronomix/) | Hydrodynamic framework, driving, stellar-wind injection and shock finding |
| [experiments/shock/](experiments/shock/) | Controlled shock tests and shared analyzer |
| [experiments/wind_bubble/](experiments/wind_bubble/) | Isolated and interacting bubbles, online analysis and visualization |
| [experiments/astrolink/](experiments/astrolink/) | Exploratory grouping and temporal-association studies |
| [experiments/fuzzycat/](experiments/fuzzycat/) | Exploratory clustering studies |
| [experiments/turbulence/](experiments/turbulence/) | Periodic analysis, final application, tracking, energy, plots and benchmarks |
| [tests/](tests/) | Unit tests and experiment verification |
| [cluster/](cluster/) | GPU environment and cluster execution notes |
| [outputs/](outputs/) | Selected experiment evidence, figures, GIFs and validation reports |
| [reports/](reports/) | Earlier research reports |

The repository preserves development experiments as well as the final workflow. Some exploratory methods and historical results are not part of the final thesis algorithm. Large raw production runs may need to be regenerated; committed figures and curated evidence can be viewed without running a simulation.

## Citation and acknowledgements

> Ngo, Quang Minh (2026). *Detection, Tracking, and Visualization of Shocks in Hydrodynamic Simulations*. Master's thesis, Heidelberg University. [Source code](https://github.com/markorn-01/master_thesis).

The work was supervised by Dr. Tobias Buck, with suggestions and advice from Prof. Filip Sadlo. I thank Leonard Storcks for laying the groundwork for the astronomix simulation setup and turbulent driving. I used the IWR cluster for the GPU experiments.
