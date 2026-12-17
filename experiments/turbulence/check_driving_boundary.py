"""Paired compact-output control of an opt-in hydro/driving compiler boundary."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def run(args):
    if args.num_cells not in (8,16,32):
        raise ValueError('This bounded comparison supports only 8, 16 or 32 cubed.')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    results={}
    metadata={}
    script=Path(__file__)
    source_hash=hashlib.sha256(script.read_bytes()).hexdigest()
    for side in ('control','boundary'):
        folder=args.output_dir/side
        command=[sys.executable,'-m','experiments.turbulence.run_hydro_pilot',
            '--num-cells',str(args.num_cells),'--num-analysis','5','--t-end','0.10',
            '--verify-offline','--output-dir',str(folder)]
        if side=='boundary':
            command.append('--hydro-driving-barrier')
        if args.require_gpu:
            command.append('--require-gpu')
        print(f'Running {side} in a fresh process (compact output; no step observer)...',flush=True)
        completed=subprocess.run(command,check=False)
        def read(name):
            path=folder/name
            return json.loads(path.read_text()) if path.exists() else {}
        meta=read('metadata.json');equivalence=read('equivalence.json');checks=read('checks.json')
        metadata[side]=meta
        expected_exit=(completed.returncode==0 and meta.get('status')=='complete' and equivalence.get('passed') is True
            or completed.returncode==1 and meta.get('status')=='failed' and equivalence.get('passed') is False
            and meta.get('error','').startswith('Strict equivalence failed;'))
        comparison_complete=bool(expected_exit and checks.get('passed') is True
            and meta.get('source_files_unchanged') is True and (folder/'verification_detailed.json').is_file()
            and meta.get('verification_only_full_state_capture') is False
            and meta.get('validation_step_trace') is False
            and not (folder/'step_trace').exists() and not (folder/'validation_states').exists())
        results[side]=dict(returncode=completed.returncode,comparison_complete=comparison_complete,
                           equivalence=equivalence,error=meta.get('error'))
    keys=('backend','jax','python','upstream_commit','num_cells','mhd','winds',
          'equation_of_state','gamma','boundary','seed','t_end','dt_max','requested_times',
          'initial_pressure','driving_velocity','solenoidal_weight','amplitude_auto_adjust',
          'turnover_time','pattern_update_interval','solver_split','max_adaptive_timestep_option','source_sha256')
    setting_differences=[key for key in keys if key not in metadata['control']
                        or metadata['control'][key]!=metadata['boundary'].get(key)]
    setting_differences += (["hydro_driving_barrier"] if not (
        metadata['control'].get('hydro_driving_barrier') is False
        and metadata['boundary'].get('hydro_driving_barrier') is True) else [])
    unchanged=hashlib.sha256(script.read_bytes()).hexdigest()==source_hash
    complete=bool(unchanged and not setting_differences and all(x['comparison_complete'] for x in results.values()))
    passes={name:value['equivalence'].get('passed') for name,value in results.items()}
    if not complete:
        finding='comparison_incomplete'
    elif passes==dict(control=False,boundary=True):
        finding='boundary_candidate_passes_while_matched_control_fails'
    elif all(passes.values()):
        finding='both_pass_boundary_not_shown_necessary_on_this_backend'
    elif passes['control']:
        finding='boundary_candidate_regresses_control'
    else:
        finding='boundary_candidate_does_not_remove_mismatch'
    report=dict(experiment_completed=complete,finding=finding,
        boundary_candidate_passed=passes['boundary'],control_passed=passes['control'],
        settings_differing_beyond_boundary=setting_differences,results=results,
        comparison_source_sha256=source_hash,comparison_source_unchanged=unchanged,
        acceptance_tolerances_changed=False,per_step_host_recording=False,
        scope='Compact products and final-state agreement only. Not full-trajectory or physical validation; no performance claim or automatic default change.')
    (args.output_dir/'boundary_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not complete:
        raise RuntimeError('Paired comparison incomplete; see boundary_comparison.json.')
    return report


def argument_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-cells',type=int,default=32)
    parser.add_argument('--require-gpu',action='store_true')
    parser.add_argument('--output-dir',type=Path,required=True)
    return parser


if __name__=='__main__':
    run(argument_parser().parse_args())
