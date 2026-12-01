# -*- coding: utf-8 -*-
"""
MCMC init via block NNLS (or FOOPSI).

DMM, Feb 2026
"""

import numpy as np
from scipy.optimize import nnls as scipy_nnls, minimize as _sp_minimize
from scipy.linalg import toeplitz as sp_toeplitz, solve_triangular
from scipy.signal import lfilter


def _get_sn(y, range_ff):
    """noise std from high-freq PSD band range_ff (in [0, 0.5]), geometric mean"""

    L = len(y)
    xdft = np.fft.rfft(y)
    psd = (1.0 / L) * np.abs(xdft) ** 2
    psd[1:-1] *= 2
    ff = np.linspace(0, 0.5, len(psd))
    ind = (ff > range_ff[0]) & (ff <= range_ff[1])
    if not np.any(ind):
        return float(np.std(y))
    # white-noise bins are exponential -> geo mean biased by exp(-euler_gamma), undo
    return float(np.sqrt(np.exp(np.mean(np.log(psd[ind] / 2.0)) + np.euler_gamma)))


def _otsu_1d(x):
    """otsu threshold"""

    xs = np.sort(np.asarray(x, dtype=float))
    n = len(xs)
    csum = np.cumsum(xs)
    total = csum[-1]
    i = np.arange(1, n)
    w0, w1 = i / n, 1.0 - i / n
    mu0 = csum[:-1] / i
    mu1 = (total - csum[:-1]) / (n - i)
    best = int(np.argmax(w0 * w1 * (mu0 - mu1) ** 2))
    return 0.5 * (xs[best] + xs[best + 1])


def _amplitude_given_spikes(Y, centers, h, ge, T):
    """A from lstsq of Y on [h*s, 1, ge] (theta | s step, Pnevmatikakis 2013).
    prior dropped, A > 0 only. None if not positive
    """

    imp = np.zeros(T)
    idx = np.clip(np.round(centers).astype(int), 0, T - 1)
    np.add.at(imp, idx, 1.0)
    x = np.convolve(imp, h)[:T]
    X = np.column_stack([x, np.ones(T), ge])
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return float(coef[0]) if coef[0] > 0 else None


def _init_score(Y, centers, h, sn, T):
    """BIC-ish: sse/sn^2 + log(T) per spike. lower = better"""

    imp = np.zeros(T)
    idx = np.clip(np.round(centers).astype(int), 0, T - 1)
    np.add.at(imp, idx, 1.0)
    x = np.convolve(imp, h)[:T]
    X = np.column_stack([x, np.ones(T)])
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    sse = float(np.sum((Y - X @ coef) ** 2))
    return sse / max(sn, 1e-12) ** 2 + len(centers) * np.log(T)


def _estimate_time_constants(y, p, sn, lags=5):
    """AR(p) coeffs via yule-walker, noise removed from lag 0"""

    lags = lags + p
    yn = y - np.mean(y)
    xc = np.zeros(lags + 2)
    for k in range(lags + 2):
        xc[k] = np.dot(yn[k:], yn[:len(yn) - k])
    xc /= len(y)
    # rows lags 0..lags-1, target 1..lags (as constrained_foopsi). noise only on lag 0
    col = xc[0:lags]
    row = xc[0:p]
    A = sp_toeplitz(col, row) - (sn ** 2) * np.eye(lags, p)
    try:
        g = np.linalg.pinv(A) @ xc[1:lags + 1]
    except Exception:
        g = np.array([0.0])
    return g


def _ar_kernel(g, K):
    """AR(p) impulse response, max len K, cut at 1% of peak"""

    g = np.atleast_1d(g).flatten()
    h = np.zeros(K)
    h[0] = 1.0
    for k in range(1, K):
        for j, gj in enumerate(g):
            km = k - j - 1
            if km >= 0:
                h[k] += gj * h[km]
    thresh = 0.01 * np.max(np.abs(h))
    below = np.where(np.abs(h) < thresh)[0]
    if len(below) > 0:
        h = h[:below[0]]
    return h


def _block_nnls_deconv(y_corr, h, T, block_size=400, lam=0.0):
    """blockwise NNLS, carries spillover tail into next block.

    lam > 0: L1 folds into target, y -> y - lam/2 * H^-T 1, still plain NNLS
    """

    K = len(h)
    sp = np.zeros(T)
    spillover = np.zeros(T + K)
    w_cache = {}

    for start in range(0, T, block_size):
        end = min(start + block_size, T)
        B = end - start

        h_col = np.zeros(B)
        h_col[:min(K, B)] = h[:min(K, B)]
        H_block = sp_toeplitz(h_col, np.zeros(B))

        y_block = y_corr[start:end] - spillover[start:end]
        if lam > 0:
            if B not in w_cache:
                w_cache[B] = solve_triangular(H_block.T, np.ones(B), lower=False)
            y_block = y_block - 0.5 * lam * w_cache[B]

        sp_block, _ = scipy_nnls(H_block, y_block)
        sp[start:end] = sp_block

        if K > 1 and np.any(sp_block > 0):
            tail = np.convolve(sp_block, h)[B:]
            tail_len = min(len(tail), T + K - end)
            spillover[end:end + tail_len] += tail[:tail_len]

    return sp


def _noise_constrained_nnls(y_corr, h, T, sn, block_size=400, n_iter=12):
    """min sum(s) s.t. rss <= T*sn^2, s >= 0 (constrained_foopsi, NNLS version).

    bisect log(lam) on L1 NNLS. plain NNLS overfits noise w/ tiny events
    """

    target = T * sn ** 2

    def _rss(sp):
        return float(np.sum((y_corr - np.convolve(sp, h)[:T]) ** 2))

    sp0 = _block_nnls_deconv(y_corr, h, T, block_size)
    if _rss(sp0) >= target:
        return sp0

    # lam >= 2 max(H^T y) zeros everything
    lam_hi = 2.0 * float(np.max(np.correlate(y_corr, h, mode='full')[len(h) - 1:]))
    if lam_hi <= 0:
        return sp0
    lo, hi = np.log(lam_hi) - 12.0, np.log(lam_hi)
    best = sp0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        sp = _block_nnls_deconv(y_corr, h, T, block_size, lam=np.exp(mid))
        if _rss(sp) > target:
            hi = mid
        else:
            lo, best = mid, sp
    return best


def _foopsi_deconv(y, g_decay, lam):
    """AR(1) FOOPSI, L-BFGS-B, L1 weight lam"""

    T = len(y)
    g = float(g_decay)

    def _fwd(s):
        return lfilter([1.0], [1.0, -g], s)

    def _adj(v):
        return lfilter([1.0], [1.0, -g], v[::-1])[::-1]

    def _obj(s):
        c    = _fwd(s)
        res  = c - y
        f    = 0.5 * float(np.dot(res, res)) + lam * float(s.sum())
        grad = _adj(res) + lam
        return f, grad

    result = _sp_minimize(
        _obj, np.zeros(T), method='L-BFGS-B', jac=True,
        bounds=[(0.0, None)] * T,
        options={'maxiter': 300, 'ftol': 1e-9, 'gtol': 1e-6},
    )
    return np.maximum(result.x, 0.0)


def get_init_sample(Y, params):
    """init for cont_ca_sampler: noise, g, baseline, then NNLS/FOOPSI spikes.

    params used: p, g, sn, b, c1, f, bas_nonneg, init_method ('foopsi'),
    ar_lags (5), init_sparse (False), init_filter (True), init_amp ('regress' | 'mass')
    -> lam_, spiketimes_, A_, b_, C_in, sg, g
    """

    options = {'p': params.get('p', 1)}

    required_keys = ['c', 'b', 'c1', 'g', 'sn', 'sp']

    Y = np.atleast_1d(Y).flatten()
    T = len(Y)

    if not any(params.get(k) is None for k in required_keys):
        c   = params['c']
        b   = float(params['b'])
        c1  = float(params['c1'])
        g   = np.atleast_1d(params['g']).flatten()
        sn  = float(params['sn'])
        sp  = params['sp']

    else:
        if params.get('g') is not None:
            g = np.atleast_1d(params['g']).flatten()
        else:
            p = options['p']
            sn_tmp = _get_sn(Y, [0.25, 0.5])
            g = _estimate_time_constants(Y, p, sn_tmp, lags=params.get('ar_lags', 5))

            roots = np.roots(np.concatenate([[1.0], -g]))
            roots = np.real(roots).clip(0.01, 0.999)
            g = -np.poly(roots)[1:]
        g = np.atleast_1d(g).flatten()

        if params.get('sn') is not None:
            sn = float(params['sn'])
        else:
            # fast sensors leak signal into PSD band -> sn too high, A_lb too high.
            # use MAD of diffs instead
            _roots_abs = np.abs(np.roots(np.concatenate([[1.0], -g])))
            _g_d = float(np.max(_roots_abs)) if len(_roots_abs) > 0 else float(np.max(g))
            _tau_d_s = -1.0 / (np.log(max(min(_g_d, 0.9999), 1e-6)) * float(params.get('f', 30.0)))
            if _tau_d_s < 0.6:
                sn = float(np.median(np.abs(np.diff(Y))) / (0.6745 * np.sqrt(2.0)))
            else:
                sn = _get_sn(Y, [0.25, 0.5])

        bas_nonneg = params.get('bas_nonneg', 0)
        if params.get('b') is not None:
            b = float(params['b'])
        else:
            b = float(np.nanpercentile(Y, 8))
            if bas_nonneg:
                b = max(b, 0.0)

        c1 = float(params['c1']) if params.get('c1') is not None \
             else max(float(Y[0]) - b, 0.0)

        roots_abs = np.abs(np.roots(np.concatenate([[1.0], -g])))
        g_decay = float(np.max(roots_abs)) if len(roots_abs) > 0 else float(np.max(g))
        g_decay = min(g_decay, 0.9999)
        ge = g_decay ** np.arange(T)

        y_corr = Y - b - c1 * ge

        tau_frames = max(1.0, -1.0 / np.log(max(g_decay, 1e-6)))

        if params.get('init_method') == 'foopsi':
            sp = _foopsi_deconv(y_corr, g_decay, lam=sn)
        else:
            K  = min(T, max(50, int(np.ceil(5 * tau_frames))))
            h  = _ar_kernel(g, K)
            if params.get('init_sparse', False):
                sp = _noise_constrained_nnls(y_corr, h, T, sn, block_size=min(400, T))
            else:
                sp = _block_nnls_deconv(y_corr, h, T, block_size=min(400, T))

        c = lfilter([1.0], np.concatenate([[1.0], -g]), sp)

    dt = 1.0
    sp_max = float(np.max(sp)) if len(sp) > 0 else 0.0

    # keep frames > 15% of peak
    s_in = (sp > 0.15 * sp_max) if sp_max > 0 else np.zeros(T, dtype=bool)
    indices = np.where(s_in)[0]

    # merge contiguous frames into one event (smear from too-fast kernel); mass sets amplitude
    if len(indices) > 0:
        breaks = np.where(np.diff(indices) > 1)[0] + 1
        groups = np.split(indices, breaks)
        masses = np.array([sp[grp].sum() for grp in groups])
        centers = np.array([np.sum(grp * sp[grp]) / sp[grp].sum() for grp in groups])
    else:
        masses = np.array([])
        centers = np.array([])

    # NNLS fits noise w/ small events. otsu split helps if masses bimodal, hurts if not.
    # score both w/ BIC, keep better
    if params.get('init_filter', True) and len(masses) >= 4:
        keep = masses > _otsu_1d(masses)
        if 0 < keep.sum() < len(masses):
            h_init = _ar_kernel(g, min(T, max(50, int(np.ceil(5 * tau_frames)))))
            score_all = _init_score(Y, centers, h_init, sn, T)
            score_hi  = _init_score(Y, centers[keep], h_init, sn, T)
            if score_hi < score_all:
                masses, centers = masses[keep], centers[keep]

    # centroid -> sampler time (1-based, so lands at frame j-1; ok, NNLS lags ~1 frame).
    # reflect out of bounds
    spiketimes_ = np.abs(dt * centers)
    oob = spiketimes_ >= T * dt
    spiketimes_[oob] = 2.0 * T * dt - spiketimes_[oob]

    SAM = {}
    SAM['lam_'] = len(spiketimes_) / (T * dt)
    SAM['spiketimes_'] = spiketimes_

    SAM['A_'] = None
    if params.get('init_amp', 'regress') == 'regress' and len(centers) > 0:
        h_amp = _ar_kernel(g, min(T, max(50, int(np.ceil(5 * tau_frames)))))
        SAM['A_'] = _amplitude_given_spikes(Y, centers, h_amp, ge, T)
    if SAM['A_'] is None and len(masses) > 0:
        # lower quartile of masses ~ single spike (bursts are multiples)
        SAM['A_'] = float(np.percentile(masses, 25))
    if SAM['A_'] is None:
        SAM['A_'] = sn

    if len(g) == 2:
        # AR(2) impulse peak != 1, rescale
        denom = g[0] ** 2 + 4 * g[1]
        if denom > 0:
            SAM['A_'] = SAM['A_'] / np.sqrt(denom)

    y_range = float(np.max(Y)) - float(np.min(Y))
    SAM['b_']   = max(b, float(np.min(Y)) + y_range / 25.0)
    SAM['C_in'] = max(c1, (float(Y[0]) - b) / 10.0)
    SAM['sg']   = sn
    SAM['g']    = g

    return SAM
