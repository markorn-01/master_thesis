"""Experimental source-free hydro evolution, compiled independently of analysis.

Uses the existing integrator core. Full loop carry (including OU phases, key
and pattern index) is preserved across host-dispatched analysis intervals.
This is in-memory continuation, not the public disk/restart API.
"""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from astronomix.option_classes.simulation_config import FORWARDS,ON_DEVICE,PERIODIC_ROLL
from astronomix.data_classes.simulation_helper_data import get_helper_data
from astronomix.time_stepping.time_integration import (
    _prepare_padded_state,_build_initial_loop_state,_integrate_core)
from astronomix.time_stepping._utils import _unpad


class HydroAdvance:
    """One compiled executable shared by online, retained-state and repeat runs."""

    def __init__(self,state,config,params,registry):
        if (not config.turbulence_driving_config.turbulence_driving
                or config.wind_config.stellar_wind or config.fixed_timestep
                or config.snapshot_storage_mode!=ON_DEVICE
                or config.differentiation_mode!=FORWARDS or config.runtime_debugging
                or config.turbulence_driving_barrier or float(params.t_start)!=0.):
            raise ValueError('Separated pilot requires fresh, adaptive, source-free in-memory driving without barrier/debug modes.')
        self.config=config._replace(return_snapshots=False,activate_snapshot_callback=False,
            use_specific_snapshot_timepoints=False,exact_end_time=True,progress_bar=False,
            print_elapsed_time=False,donate_state=False)
        self.dtype=state.dtype
        self.end=float(params.t_end)
        padded=_prepare_padded_state(state,self.config,params,registry)
        self.initial=_build_initial_loop_state(padded,self.config,params)
        helper=get_helper_data(self.config,padded=self.config.boundary_handling!=PERIODIC_ROLL)
        def advance(carry,time,target):
            interval=params._replace(t_start=time,t_end=target)
            final_time,final_carry,_,iterations=_integrate_core(
                self.config,interval,registry,helper,None,carry,state.shape)
            return final_time,final_carry,iterations
        # Explicit compilation prevents an outer caller from tracing analysis
        # together with this numerical update. No donation of the initial carry.
        zero=jnp.asarray(0.,dtype=self.dtype)
        self.compiled=jax.jit(advance).lower(self.initial,zero,
            jnp.asarray(params.t_end,dtype=self.dtype)).compile()
        self.call_count=0

    def physical(self,carry):
        return _unpad(carry.primitive_state,self.config)

    def advance(self,carry,time,target):
        self.call_count+=1
        return self.compiled(carry,jnp.asarray(time,dtype=self.dtype),jnp.asarray(target,dtype=self.dtype))


def evolve_events(engine,requested_times,*,consume=None,retain_states=False):
    """Start a realization once, preserve the entire carry, record actual times."""
    targets=np.asarray(requested_times,dtype=engine.dtype)
    if (targets.ndim!=1 or targets.size<2 or not np.isfinite(targets).all()
            or targets[0]!=0 or np.any(np.diff(targets)<=0)
            or targets[-1]!=np.asarray(engine.end,dtype=engine.dtype)):
        raise ValueError('Separated pilot times must strictly increase from zero to t_end.')
    carry=engine.initial
    time=jnp.asarray(0.,dtype=engine.dtype)
    iterations=0
    states=[];actual=[];driving=[]
    segment_iterations=[]
    for index,target in enumerate(targets):
        if index:
            time,carry,count=engine.advance(carry,time,target)
            count=int(count)
            iterations+=count
            segment_iterations.append(count)
        physical=engine.physical(carry)
        actual_time=float(time)
        actual.append(actual_time)
        driving.append(carry.driving_state)
        if retain_states:
            states.append(physical)
        if consume is not None:
            consume(actual_time,physical)
    jax.block_until_ready(carry)
    return SimpleNamespace(states=tuple(states),time_points=np.asarray(actual,dtype=engine.dtype),
        final_state=engine.physical(carry),num_iterations=iterations,
        segment_iterations=segment_iterations,driving_states=tuple(driving),final_carry=carry)


def compare_driving_histories(actual,reference):
    """Compare the complete stochastic carry at each event, not only its index."""
    from experiments.turbulence.audit_pilot_comparison import array_difference
    a,b=actual.driving_states,reference.driving_states
    if len(a)!=len(b) or not a:
        return dict(passed=False,exact=False,reason='missing_or_different_driving_histories')
    rows=[]
    for i,(x,y) in enumerate(zip(a,b)):
        fields={name:array_difference(getattr(x,name),getattr(y,name),exact=name=='step')
                for name in ('ou_phases','step','amplitude_adjustment')}
        fields['key']=array_difference(jax.random.key_data(x.key),jax.random.key_data(y.key),exact=True)
        rows.append(dict(event=i,fields=fields))
    return dict(passed=all(r['passed'] for row in rows for r in row['fields'].values()),
                exact=all(r['exact'] for row in rows for r in row['fields'].values()),events=rows)
