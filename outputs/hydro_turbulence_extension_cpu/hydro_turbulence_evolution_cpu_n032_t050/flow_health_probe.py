"""Reproduce the failed default trajectory without calling a shock finder.

Run from the repository root with: python path/to/this/file.py
"""
import json
from pathlib import Path
import jax
import numpy as np
from experiments.turbulence.run_separated_pilot import argument_parser
from experiments.turbulence.run_hydro_pilot import build_problem
from experiments.turbulence.separate_evolution import HydroAdvance

args=argument_parser().parse_args(['--num-cells','32','--num-analysis','21',
                                 '--t-end','.50','--periodic-analysis'])
state,config,params,rv=build_problem(args)
engine=HydroAdvance(state,config,params,rv)
time=0.;carry=engine.initial;events=[]
for i,target in enumerate(np.asarray(params.snapshot_timepoints)):
    if i:time,carry,steps=engine.advance(carry,time,target)
    gas=np.asarray(engine.physical(carry));fields={}
    for key,field in zip(('density','velocity_x','velocity_y','velocity_z','pressure'),gas):
        finite=np.isfinite(field)
        fields[key]=dict(nonfinite_cells=int((~finite).sum()),
            finite_minimum=float(field[finite].min()) if finite.any() else None,
            nonpositive_finite_cells=int((finite & (field<=0)).sum()))
    valid=bool(np.isfinite(gas).all() and (gas[[0,4]]>0).all())
    events.append(dict(event=i,requested_time=float(target),
        actual_time=float(time) if np.isfinite(float(time)) else None,
        flow_valid=valid,fields=fields))
    print(i,float(time),valid,flush=True)
    if not valid:break
report=dict(backend=jax.default_backend(),num_cells=32,cfl=float(params.C_cfl),
    shock_analysis_executed=False,same_separated_hydro_engine=True,events=events,
    first_invalid_event=next((e['event'] for e in events if not e['flow_valid']),None),
    scope='CPU hydro-only reproduction with matching initial conditions and event boundaries; no shock finder calls. Not identification of the first invalid internal solver step.')
Path(__file__).with_name('hydro_only_probe.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
