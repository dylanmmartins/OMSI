# -*- coding: utf-8 -*-
"""
one MH sweep over the spike train.

DMM, Feb 2026
"""

import numpy as np
from numba import njit

from .spike_operations import replace_spike, add_spike, remove_spike


@njit(cache=True, fastmath=True)
def get_next_spikes(curr_spikes, n_spikes, curr_calcium, calcium_signal,
                    ef_h, ef_d, ef_nh, ef_nd,
                    tau, calcium_noise_var, lam_val,
                    proposal_std, add_move, dt, A):
    """time-shift each spike, then 2*add_move birth/death attempts (50/50).

    lam_val: poisson rate per frame. proposal_std in frames.
    -> si, n_spikes, new_calcium, moves (3x2 [acc, prop] for shift/birth/death)
    """

    T = len(calcium_signal)

    # NaN frames dropped, not imputed
    ff = ~np.isnan(calcium_signal)

    # alias, edited in place
    si = curr_spikes
    new_calcium = curr_calcium

    # -sse; norm const cancels in MH
    logC = -np.sum((new_calcium[ff] - calcium_signal[ff]) ** 2)

    # [acc, prop]
    time_moves = np.array([0, 0])
    add_moves  = np.array([0, 0])
    drop_moves = np.array([0, 0])

    # time shifts
    for ni in range(n_spikes):
        tmpi = si[ni]
        tmpi_ = si[ni] + proposal_std * np.random.randn()

        # reflect into [0, T]
        if tmpi_ < 0:
            tmpi_ = -tmpi_
        elif tmpi_ > T:
            tmpi_ = 2 * T - tmpi_

        _, delta_ll = replace_spike(
            si, new_calcium, logC, ef_h, ef_d, ef_nh, ef_nd,
            tau, calcium_signal, tmpi, ni, tmpi_, dt, A, check_only=True
        )
        logC_ = logC + delta_ll

        # symmetric proposal -> ratio = lik ratio
        ratio = np.exp((logC_ - logC) / (2 * calcium_noise_var))

        if np.random.rand() < ratio:

            new_calcium, logC = replace_spike(
                si, new_calcium, logC, ef_h, ef_d, ef_nh, ef_nd,
                tau, calcium_signal, tmpi, ni, tmpi_, dt, A, check_only=False
            )
            time_moves[0] += 1

        time_moves[1] += 1

    # birth/death: coin flip per attempt so move probs cancel (fixed birth-then-death
    # isn't invariant). death w/ no spikes = reject
    for ii in range(2 * add_move):

        if np.random.rand() < 0.5:

            tmpi = T * dt * np.random.rand()

            _, _, _, delta_ll = add_spike(
                si, n_spikes, new_calcium, logC, ef_h, ef_d, ef_nh, ef_nd,
                tau, calcium_signal, tmpi, dt, A, check_only=True
            )
            logC_ = logC + delta_ll

            # fprob: uniform time, rprob: pick it for removal. lam_val = poisson prior
            fprob = 1.0 / (T * dt)
            rprob = 1.0 / (n_spikes + 1)

            ratio = np.exp((logC_ - logC) / (2 * calcium_noise_var)) * (rprob / fprob) * lam_val

            if np.random.rand() < ratio:

                si, n_spikes, new_calcium, logC_ = add_spike(
                    si, n_spikes, new_calcium, logC, ef_h, ef_d, ef_nh, ef_nd,
                    tau, calcium_signal, tmpi, dt, A, check_only=False
                )

                logC = logC_
                add_moves[0] += 1
            add_moves[1] += 1

        elif n_spikes > 0:
            tmpi_idx = np.random.randint(0, n_spikes)
            tmpi_val = si[tmpi_idx]

            _, _, delta_ll = remove_spike(
                si, n_spikes, new_calcium, logC, ef_h, ef_d, ef_nh, ef_nd,
                tau, calcium_signal, tmpi_val, tmpi_idx, dt, A, check_only=True
            )

            logC_ = logC + delta_ll

            # roles flipped vs birth
            rprob = 1.0 / (T * dt)
            fprob = 1.0 / n_spikes

            ratio = (np.exp((logC_ - logC) / (2 * calcium_noise_var))
                     * (rprob / fprob) * (1.0 / lam_val))

            if np.random.rand() < ratio:

                n_spikes, new_calcium, logC_ = remove_spike(
                    si, n_spikes, new_calcium, logC, ef_h, ef_d, ef_nh, ef_nd,
                    tau, calcium_signal, tmpi_val, tmpi_idx, dt, A, check_only=False
                )
                logC = logC_
                drop_moves[0] += 1

            drop_moves[1] += 1

    moves = np.vstack((time_moves, add_moves, drop_moves))

    return si, n_spikes, new_calcium, moves
