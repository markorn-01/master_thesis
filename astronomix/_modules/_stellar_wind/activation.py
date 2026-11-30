"""Land on wind activation events independently of diagnostic output times."""
import jax.numpy as jnp


def limit_wind_timestep(time, dt, starts):
    if not starts:
        return dt
    starts = jnp.asarray(starts, dtype=jnp.result_type(time, jnp.float32))
    remaining = jnp.where(starts > time, starts-time, jnp.inf)
    return jnp.minimum(dt, jnp.min(remaining))
