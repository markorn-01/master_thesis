"""Reproduce configuration preparation only; no hydro evolution or GPU claim.

Run from the repository root with a fresh destination:
python outputs/hydro_tracking_n064_preparation/reproduce_preflight.py NEW_DIR
"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.turbulence.run_tracked_pilot import argument_parser, run
from experiments.astrolink.surface_history import HistorySettings


def prepare(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    common = ['--num-analysis', '81', '--t-end', '0.50', '--pressure', '0.50',
              '--cfl', '0.4', '--seed', '42', '--driving-velocity', '2',
              '--periodic-analysis', '--track-shocks', '--support-backend', 'batched',
              '--verify-offline', '--preflight-only']
    plans = {}
    for cells in (32, 64):
        args = argument_parser().parse_args(['--num-cells', str(cells), *common])
        with contextlib.redirect_stdout(io.StringIO()):
            plans[cells] = run(args)
        (destination/f'plan_n{cells:03d}.json').write_text(json.dumps(plans[cells], indent=2)+'\n')
    differences = {k: {'n032': plans[32][k], 'n064': plans[64][k]}
                   for k in plans[32] if plans[32][k] != plans[64][k]}
    if set(differences) != {'num_cells'}:
        raise AssertionError(differences)
    report = dict(preparation_passed=True, simulation_evolved=False, gpu_run_completed=False,
                  commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  plan_differences=differences, events=len(plans[64]['requested_times']),
                  tracking_settings=vars(HistorySettings(max_partners=5)),
                  analysis_grid_shape=[96]*3, physical_grid_shape=[64]*3,
                  reference_gas_snapshot_payload_bytes=81*5*64**3*4,
                  scope='Configuration preflight only. GPU memory feasibility, evolution, product agreement and physical identities are not established.')
    (destination/'setup_comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    prepare(sys.argv[1])
