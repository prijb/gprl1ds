# Signal functions for GPR mean
import numpy as np
import numba

import jax
import jax.numpy as jnp

@numba.njit
def CB_pdf(x, a, mu, sigma, n, alpha):
    """
    One sided Crystal-Ball
    Args:
        par: mu > 0, sigma > 0, n > 1, alpha > 0
    """
    # Piece wise definition
    y = np.zeros(len(x))
    t = (x - mu) / max(sigma, 1E-12)
    
    ind_0 = (-alpha <= t)
    ind_1 = t < -alpha

    y[ind_0] = np.exp(- 0.5 * t[ind_0]**2)
    y[ind_1] = np.exp(- 0.5 * alpha**2)  * (alpha / n   * (n / alpha   - alpha  - t[ind_1]))**(-n)

    y = y / np.trapezoid(y=y, x=x)
    
    return a * y

def CB_pdf_jax(params, x):
    """
    One sided Crystal-Ball
    Args:
        par: mu > 0, sigma > 0, n > 1, alpha > 0
    """
    a = params["a"]
    mu = params["mu"]
    sigma = params["sigma"]
    n = params["n"]
    alpha = params["alpha"]

    # Piece wise definition
    y = 0.0
    #t = (x - mu) / jnp.max(sigma, EPS)
    t = (x - mu)/sigma

    core = jnp.exp(-0.5 * t**2)
    tail_low = (
        jnp.exp(-0.5 * alpha**2)
        * (alpha / n * (n / alpha - alpha - t)) ** (-n)
    )

    y = jnp.where(
        t < -alpha,
        tail_low,
        core,
    )

    y = y / np.trapezoid(y=y, x=x)

    return a*y

@numba.njit
def DSCB_pdf(x, a, mu, sigma, n_low, alpha_low, n_high, alpha_high):
    """
    Double sided Crystal-Ball
    Args:
        par: mu > 0, sigma > 0, n_low > 1, alpha_low > 0, n_high > 1, alpha_high > 0
    """
    # Piece wise definition
    y = np.zeros(len(x))
    t = (x - mu) / max(sigma, 1E-12)
    
    ind_0 = (-alpha_low <= t) & (t <= alpha_high)
    ind_1 = t < -alpha_low
    ind_2 = t >  alpha_high

    y[ind_0] = np.exp(- 0.5 * t[ind_0]**2)
    y[ind_1] = np.exp(- 0.5 * alpha_low**2)  * (alpha_low / n_low   * (n_low / alpha_low   - alpha_low  - t[ind_1]))**(-n_low)
    y[ind_2] = np.exp(- 0.5 * alpha_high**2) * (alpha_high / n_high * (n_high / alpha_high - alpha_high + t[ind_2]))**(-n_high)
    
    y = y / np.trapezoid(y=y, x=x)

    return a * y

def DSCB_pdf_jax(params, x):
    """
    Double sided Crystal-Ball
    Args:
        par: mu > 0, sigma > 0, n_low > 1, alpha_low > 0, n_high > 1, alpha_high > 0
    """
    a = params["a"]
    mu = params["mu"]
    sigma = params["sigma"]
    n_low = params["n_low"]
    n_high = params["n_high"]
    alpha_low = params["alpha_low"]
    alpha_high = params["alpha_high"]

    # Piece wise definition
    y = 0.0
    #t = (x - mu) / jnp.max(sigma, EPS)
    t = (x - mu)/sigma

    core = jnp.exp(-0.5 * t**2)
    tail_low = (
        jnp.exp(-0.5 * alpha_low**2)
        * (alpha_low / n_low * (n_low / alpha_low - alpha_low - t)) ** (-n_low)
    )
    tail_high = (
        jnp.exp(-0.5 * alpha_high**2)
        * (alpha_high / n_high * (n_high / alpha_high - alpha_high + t)) ** (-n_high)
    )

    y = jnp.where(
        t < -alpha_low,
        tail_low,
        jnp.where(t > alpha_high, tail_high, core),
    )

    y = y / np.trapezoid(y=y, x=x)

    return a*y

