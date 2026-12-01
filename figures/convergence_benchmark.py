# -*- coding: utf-8 -*-
"""
figures/convergence_benchmark.py

Checks OMSI's auto-stop rule against conventional multi-chain MCMC diagnostics.

DMM, September 2026
"""

import os

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import glob
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib as mpl
from scipy.stats import rankdata, norm, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import OMSI.helpers as helpers
from OMSI.sampler import cont_ca_sampler
from OMSI.get_init_sample import get_init_sample
from OMSI.deconv import spikes_from_samples
from OMSI._win_perf import no_power_throttling

_DEFAULT_DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'data', 'convergence')
_DEFAULT_ALLEN_H5 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'data', 'fig3', 'allen_aggregated_data.h5')

mpl.rcParams['axes.spines.top']   = False
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype']  = 42
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['font.size']    = 7

BETA     = 0.5
BIN_S    = 0.100
RHAT_THR = 1.01
ESS_THR  = 400
RHAT_CAP = 1000.0
SPREAD_CAP = 100.0

EXAMPLE_CELLS = 'snr3:1,low_fs_snr5:2,fast_tau_snr2:13'

SYNTH_CONDITIONS = {
    'snr3':          {'fs': 30.0, 'tau': 1.2, 'snr': 3.0},
    'snr2':          {'fs': 30.0, 'tau': 1.2, 'snr': 2.0},
    'fast_tau_snr2': {'fs': 30.0, 'tau': 0.4, 'snr': 2.0},
    'low_fs_snr5':   {'fs': 7.5,  'tau': 1.2, 'snr': 5.0},
}

GROUP_ORDER  = ['snr3', 'snr2', 'fast_tau_snr2', 'low_fs_snr5', 'allen_slow', 'allen_fast']
GROUP_NAMES  = {
    'snr3':          'SNR 3',
    'snr2':          'SNR 2',
    'fast_tau_snr2': 'fast tau, SNR 2',
    'low_fs_snr5':   '7.5 Hz, SNR 5',
    'allen_slow':    'Allen slow',
    'allen_fast':    'Allen fast',
}
GROUP_COLORS = {
    'snr3':          '#C0182B',
    'snr2':          '#E0B000',
    'fast_tau_snr2': '#EE6FA8',
    'low_fs_snr5':   '#8C5A3C',
    'allen_slow':    '#5A0F2E',
    'allen_fast':    '#C8A77E',
}

METHOD_COLORS = {'OMSI': '#4C72B0', 'CaImAn': '#DD8452'}

INIT_LABELS = ['nnls', 'empty', 'foopsi', 'dense']

SCALAR_KEYS = ['ns', 'Am', 'Cb', 'sg', 'tau_decay', 'loglik', 'logpost']

DEFAULT_STARTS = ('nnls', 'nnls_jit')

EVENT_GAP_S = 0.100

SWEEP_CHECKPOINTS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]

RESULT_VERSION = 5

FRAME_P_MIN    = 0.01
EXTEND_SWEEPS  = 10000

FRAME_EXAMPLES = 'snr3:1,low_fs_snr5:typical,fast_tau_snr2:13'
FRAME_WINDOW_S = 10.0
FRAME_MED_CAP  = 1.2
FRAME_P95_CAP  = 2.0
AGREE_KEYS = ('mae', 'mae_all', 'max_abs', 'spearman', 'pearson')

PERTURB_COND   = {'fs': 30.0, 'tau': 1.2, 'snr': 6.0}
PERTURB_SHIFTS = [-2, -1, 0, 1, 2]
PERTURB_CELLS  = 20
PERTURB_SWEEPS = 750
PERTURB_TOL    = 0.150
BURSTY_MIN_PAIRS = 3
PERTURB_METHOD_NAMES = {'omsi': 'OMSI', 'caiman': 'CaImAn'}


def _split_chains(x):
    half = x.shape[1] // 2
    return np.concatenate([x[:, :half], x[:, x.shape[1] - half:]], axis=0)


def _rank_normalize(x):
    r = rankdata(x, method='average').reshape(x.shape)
    return norm.ppf((r - 0.375) / (x.size + 0.25))


def _rhat_basic(x):
    x = np.asarray(x, dtype=float)
    n = x.shape[1]
    means = x.mean(axis=1)
    W = x.var(axis=1, ddof=1).mean(axis=0)
    B = n * means.var(axis=0, ddof=1)
    var_plus = (n - 1) / n * W + B / n
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.sqrt(var_plus / W)
    r = np.where((W == 0) & (B == 0), np.nan, r)
    r = np.where((W == 0) & (B > 0), np.inf, r)
    return r if r.ndim else float(r)


def rhat_rank(x):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return np.nan
    xs = _split_chains(x)
    bulk = _rhat_basic(_rank_normalize(xs))
    fold = _rhat_basic(_rank_normalize(np.abs(xs - np.median(xs))))
    return float(min(np.nanmax([bulk, fold]), RHAT_CAP))


def _ess_core(x):
    x = np.asarray(x, dtype=float)
    C, n = x.shape
    if n < 4:
        return np.nan

    y = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(y, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conjugate(f), n=2 * n, axis=1)[:, :n].real / n

    chain_var = acov[:, 0] * n / (n - 1)
    mean_var = chain_var.mean()
    var_plus = mean_var * (n - 1) / n
    if C > 1:
        var_plus += x.mean(axis=1).var(ddof=1)
    if var_plus <= 0:
        return np.nan

    rho = 1.0 - (mean_var - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0

    pairs = []
    t = 0
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p < 0:
            break
        pairs.append(p)
        t += 2
    if not pairs:
        return float(C * n)
    pairs = np.minimum.accumulate(np.array(pairs))
    tau = max(-1.0 + 2.0 * pairs.sum(), 1.0 / np.log10(C * n))
    return float(C * n / tau)


def ess_bulk(x):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return np.nan
    return _ess_core(_rank_normalize(_split_chains(x)))


def ess_tail(x):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return np.nan
    xs = _split_chains(x)
    out = []
    for q in (0.05, 0.95):
        ind = (xs <= np.quantile(x, q)).astype(float)
        if np.ptp(ind) == 0:
            continue
        out.append(_ess_core(ind))
    return float(np.nanmin(out)) if out else np.nan


def iat(x):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return np.nan
    e = _ess_core(x[None, :])
    return float(len(x) / e) if e and np.isfinite(e) else np.nan


def mean_acf(x, max_lag):
    x = np.asarray(x, dtype=float)
    n = x.shape[1]
    max_lag = min(max_lag, n - 1)
    y = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(y, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conjugate(f), n=2 * n, axis=1)[:, :max_lag + 1].real
    with np.errstate(divide='ignore', invalid='ignore'):
        acf = acov / acov[:, :1]
    return np.nanmean(acf, axis=0)


def _binned_counts(ss, n_frames, bin_frames):
    n_bins = int(np.ceil(n_frames / bin_frames))
    n_sw = len(ss)
    lens = np.array([len(s) for s in ss], dtype=np.int64)
    if lens.sum() == 0:
        return np.zeros((n_sw, n_bins), dtype=np.uint8)
    t = np.concatenate([np.asarray(s, dtype=float) for s in ss])
    b = np.clip((t // bin_frames).astype(np.int64), 0, n_bins - 1)
    sweep = np.repeat(np.arange(n_sw, dtype=np.int64), lens)
    counts = np.bincount(sweep * n_bins + b, minlength=n_sw * n_bins)
    return np.minimum(counts, 255).astype(np.uint8).reshape(n_sw, n_bins)


def _loglik(sse, n_valid, sg):
    sg = np.asarray(sg, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        ll = -sse / (2.0 * sg ** 2) - 0.5 * n_valid * np.log(2.0 * np.pi * sg ** 2)
    return np.where(sg > 0, ll, np.nan)


def _scalar_traces(chain, fs, lam_scale):
    ns = np.asarray(chain['ns'], dtype=float)
    ll = _loglik(chain['sse'], chain['n_valid'], chain['sg'])
    lam_val = np.maximum(np.asarray(chain['lam'], dtype=float) * lam_scale, 1e-300)
    return {
        'ns':        ns,
        'Am':        np.asarray(chain['Am'], dtype=float),
        'Cb':        np.asarray(chain['Cb'], dtype=float),
        'sg':        np.asarray(chain['sg'], dtype=float),
        'tau_decay': np.asarray(chain['tau'], dtype=float)[:, 1] / fs,
        'loglik':    ll,
        'logpost':   ll + ns * np.log(lam_val),
    }


def _convergence_sweep(traces, step, thr):
    N = next(iter(traces.values())).shape[1]
    grid = np.arange(max(step, 40), N + 1, step)
    rmax = np.full(len(grid), np.nan)
    for gi, n in enumerate(grid):
        vals = [rhat_rank(tr[:, n // 2:n]) for tr in traces.values()]
        vals = [v for v in vals if np.isfinite(v) or v == np.inf]
        rmax[gi] = max(vals) if vals else np.nan

    ok = ~(rmax > thr)
    bad = np.where(~ok)[0]
    if len(bad) == 0:
        return float(grid[0]), grid, rmax
    if bad[-1] == len(grid) - 1:
        return np.nan, grid, rmax
    return float(grid[bad[-1] + 1]), grid, rmax


def _prob_corr(p1, p2, bin_frames):
    n = (min(len(p1), len(p2)) // bin_frames) * bin_frames
    if n == 0:
        return np.nan
    a = np.asarray(p1[:n], dtype=float).reshape(-1, bin_frames).sum(axis=1)
    b = np.asarray(p2[:n], dtype=float).reshape(-1, bin_frames).sum(axis=1)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _occ_counts(ss, n_frames):

    out = np.zeros(n_frames, dtype=np.int64)
    for sp in ss:
        if len(sp) == 0:
            continue
        # Same frame convention as spikes_from_samples: 1-based sampler times.
        f = np.clip(np.floor(np.asarray(sp, dtype=float) - 1.0).astype(np.int64),
                    0, n_frames - 1)
        out[np.unique(f)] += 1
    return out


def _frame_rhat(chains, n_frames, p_min=FRAME_P_MIN):

    if len(chains) < 2:
        return np.array([])
    L = min(len(c) for c in chains)
    n = L // 2
    if n < 4:
        return np.array([])

    c = np.stack([_occ_counts(ch[s:s + n], n_frames)
                  for ch in chains for s in (0, L - n)]).astype(float)
    p = c / n
    per_chain = p.reshape(len(chains), 2, n_frames).mean(axis=1)
    active = per_chain.max(axis=0) >= p_min
    p = p[:, active]

    W = (p * (1.0 - p) * n / (n - 1)).mean(axis=0)
    B = n * p.var(axis=0, ddof=1)
    var_plus = (n - 1) / n * W + B / n
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.sqrt(var_plus / W)
    # W = B = 0 on an active frame: every half spikes every sweep -- full agreement.
    r = np.where((W == 0) & (B == 0), 1.0, r)
    r = np.where((W == 0) & (B > 0), np.inf, r)
    return r


def _rhat_summary(r):

    if r.size == 0:
        return {'median': np.nan, 'p95': np.nan, 'frac_gt_101': np.nan,
                'frac_gt_105': np.nan, 'n_frames': 0, 'n_inf': 0}
    # Cap before percentiles so inf frames don't turn interpolation into NaN.
    rc = np.minimum(r, RHAT_CAP)
    return {
        'median':      float(np.median(rc)),
        'p95':         float(np.percentile(rc, 95)),
        'frac_gt_101': float(np.mean(r > RHAT_THR)),
        'frac_gt_105': float(np.mean(r > 1.05)),
        'n_frames':    int(r.size),
        'n_inf':       int(np.sum(np.isinf(r))),
    }


def _trace_agree(a, b, p_min=FRAME_P_MIN):

    out = {k: np.nan for k in AGREE_KEYS}
    out['n_frames'] = 0
    if a is None or b is None:
        return out
    n = min(len(a), len(b))
    a = np.asarray(a[:n], dtype=float)
    b = np.asarray(b[:n], dtype=float)
    d = np.abs(a - b)
    active = np.maximum(a, b) >= p_min
    out['mae_all'] = float(d.mean()) if n else np.nan
    out['n_frames'] = int(active.sum())
    if active.sum() == 0:
        return out
    out['mae'] = float(d[active].mean())
    out['max_abs'] = float(d[active].max())
    if active.sum() >= 3 and np.ptp(a[active]) > 0 and np.ptp(b[active]) > 0:
        out['spearman'] = float(spearmanr(a[active], b[active])[0])
        out['pearson'] = float(np.corrcoef(a[active], b[active])[0, 1])
    return out


def _pairwise_agree(traces):

    pairs = [_trace_agree(traces[i], traces[j])
             for i in range(len(traces)) for j in range(i + 1, len(traces))]
    out = {}
    for k in AGREE_KEYS:
        v = np.array([p[k] for p in pairs], dtype=float)
        v = v[np.isfinite(v)]
        out[k] = float(np.mean(v)) if len(v) else np.nan
    return out


def _finite_median(v):

    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else np.nan


def _auto_median(r, key, m):

    return _finite_median([a[key][m] for a in r['auto'] if key in a])


def _score(ref_sp, pred_sp, fs):
    def _fb(p, r):
        b2 = BETA ** 2
        denom = b2 * p + r
        return (1 + b2) * p * r / denom if denom > 0 else 0.0

    ref_sp, pred_sp = np.asarray(ref_sp), np.asarray(pred_sp)
    p, r, _ = helpers.compute_accuracy_window([ref_sp], [pred_sp])
    p, r = float(p[0]), float(r[0])
    ps, rs, _ = helpers.compute_accuracy_strict([ref_sp], [pred_sp], tolerance=0.1)
    cos = float(helpers.compute_cosmic([ref_sp], [pred_sp], fs)[0])
    return {'precision': p, 'recall': r, 'fbeta': _fb(p, r),
            'fbeta_strict': _fb(float(ps[0]), float(rs[0])), 'cosmic': cos}


def _pairwise(items, fn):
    vals = [fn(items[i], items[j])
            for i in range(len(items)) for j in range(i + 1, len(items))]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def _events(sp):
    sp = np.sort(np.asarray(sp, dtype=float))
    if len(sp) < 2:
        return sp
    groups = np.concatenate([[0], np.cumsum(np.diff(sp) > EVENT_GAP_S)])
    return np.array([sp[groups == g].mean() for g in range(groups[-1] + 1)])


def _event_agree(a, b):
    ea, eb = _events(a), _events(b)
    if len(ea) == 0 and len(eb) == 0:
        return 1.0
    if len(ea) == 0 or len(eb) == 0:
        return 0.0
    return float(helpers.compute_accuracy_strict([ea], [eb], tolerance=0.1)[2][0])


def _log_idx(n, n_pts=400):
    idx = np.unique(np.geomspace(1, n, n_pts).astype(int) - 1)
    return idx[idx < n]


def _make_inits(y, params, seeds):
    T = len(y)
    np.random.seed(seeds[0])
    base = get_init_sample(y, dict(params))

    inits, labels = [], []
    for k, seed in enumerate(seeds):
        np.random.seed(seed)
        sam = dict(base)
        label = INIT_LABELS[k] if k < len(INIT_LABELS) else 'nnls_jit'
        if label == 'nnls':
            sp = base['spiketimes_']
        elif label == 'empty':
            sp = np.empty(0)
        elif label == 'foopsi':
            sp = get_init_sample(y, dict(params, init_method='foopsi'))['spiketimes_']
        elif label == 'dense':
            n_extra = max(len(base['spiketimes_']), int(0.02 * T))
            sp = np.concatenate([base['spiketimes_'], np.random.rand(n_extra) * T])
        else:
            sp = get_init_sample(y, dict(params))['spiketimes_']
        sam['spiketimes_'] = np.sort(np.asarray(sp, dtype=np.float64))
        inits.append(sam)
        labels.append(label)
    return inits, labels


def _run_chain(y, params, seed, init=None, n_sweeps=None, extra=None):
    p = dict(params)
    p['seed'] = int(seed)
    p['return_full'] = True
    if init is not None:
        p['init'] = init
    if n_sweeps is None:
        p['auto_stop'] = True
    else:
        p['auto_stop'] = False
        p['Nsamples'] = int(n_sweeps)
        p['B'] = 0
    if extra:
        p.update(extra)

    p_in = p.get('p', 2)
    np.random.seed(seed)
    t0 = time.time()
    S = cont_ca_sampler(y, p)
    elapsed = time.time() - t0
    if 'chain' not in S:
        return None
    return {
        'chain': S['chain'],
        'time': elapsed,
        'p_switched': bool(p.get('p', p_in) != p_in),
        'lam_scale': float(p['lam_scale']),
    }


def _run_extended(y, params, seed, auto_ch, auto_prob, ref_prob, n_sweeps, fs):

    T = len(y)
    r = _run_chain(y, params, seed, extra={'max_sweeps': int(n_sweeps), 'conv_tol': 0.0})
    if r is None:
        return None, None, None
    ch = r['chain']
    b0, stop = auto_ch['B_final'], auto_ch['stop_idx']

    b0_ext = ch['B_final']
    ext_ss = ch['ss'][b0_ext:]
    ext_prob = spikes_from_samples(ext_ss, T, fs)[0]

    n_win = stop - b0
    nxt = ch['ss'][stop:stop + n_win]
    nxt_prob = spikes_from_samples(nxt, T, fs)[0] if len(nxt) >= max(8, n_win // 2) else None

    info = {
        'ext_prefix_match': bool(np.array_equal(ch['ns'][:stop], auto_ch['ns'][:stop])),
        'ext_B_final': int(b0_ext),
        'ext_stop':    int(ch['stop_idx']),
        'ext_time':    r['time'],
        'vs_ext':      _trace_agree(auto_prob, ext_prob),
        'vs_next':     _trace_agree(auto_prob, nxt_prob),
        'ext_vs_ref':  _trace_agree(ext_prob, ref_prob),
    }
    return info, ext_prob, ext_ss


def _run_cell(task):
    y = np.asarray(task['dff'], dtype=np.float64)
    fs = float(task['fs'])
    params = task['params']
    T = len(y)
    bin_frames = max(1, int(round(BIN_S * fs)))
    lag_s = 0.0
    true_sp = np.asarray(task['true_spikes'], dtype=float)
    M, N, K = task['n_chains'], task['n_sweeps'], task['n_auto']
    seeds = task['seeds']
    t_cell = time.time()

    result = {
        'group': task['group'], 'cell_idx': task['cell_idx'], 'fs': fs,
        'n_frames': T, 'n_true': len(true_sp), 'n_chains': M, 'n_sweeps': N,
        'n_extend': task['n_extend'], 'extend_sweeps': task['extend_sweeps'],
        'skipped': False, 'version': RESULT_VERSION,
    }

    inits, labels = _make_inits(y, params, seeds[:M])
    refs = []
    for k in range(M):
        r = _run_chain(y, params, seeds[k], init=inits[k], n_sweeps=N)
        if r is None:
            result['skipped'] = True
            np.save(task['out_path'], np.array(result, dtype=object), allow_pickle=True)
            return '{} cell {}: skipped by SNR gate.'.format(task['group'], task['cell_idx'])
        refs.append(r)

    result['init_labels'] = labels
    result['p_switched'] = any(r['p_switched'] for r in refs)
    result['ref_time'] = float(np.mean([r['time'] for r in refs]))

    w0 = int(task['warmup_frac'] * N)
    tr_each = [_scalar_traces(r['chain'], fs, r['lam_scale']) for r in refs]
    tr_full = {k: np.stack([t[k] for t in tr_each]) for k in SCALAR_KEYS}
    del tr_each
    tr_post = {k: v[:, w0:] for k, v in tr_full.items()}
    result['rhat']     = {k: rhat_rank(v) for k, v in tr_post.items()}
    result['ess_bulk'] = {k: ess_bulk(v) for k, v in tr_post.items()}
    result['ess_tail'] = {k: ess_tail(v) for k, v in tr_post.items()}
    result['iat']      = {k: float(np.nanmedian([iat(c) for c in v]))
                          for k, v in tr_post.items()}
    finite = [v for v in result['rhat'].values() if not np.isnan(v)]
    result['rhat_max'] = max(finite) if finite else np.nan

    dflt = [i for i, l in enumerate(labels) if l in DEFAULT_STARTS]
    result['default_idx'] = dflt
    if len(dflt) >= 2:
        result['rhat_default'] = {k: rhat_rank(v[dflt]) for k, v in tr_post.items()}
        finite = [v for v in result['rhat_default'].values() if not np.isnan(v)]
        result['rhat_default_max'] = max(finite) if finite else np.nan
    else:
        result['rhat_default'] = {k: np.nan for k in tr_post}
        result['rhat_default_max'] = np.nan
    result['acf_ns']     = mean_acf(tr_post['ns'], 300)
    result['acf_loglik'] = mean_acf(tr_post['loglik'], 300)
    if dflt:
        result['ess_bulk_default'] = {k: ess_bulk(v[dflt]) for k, v in tr_post.items()}
        result['acf_ns_default']     = mean_acf(tr_post['ns'][dflt], 300)
        result['acf_loglik_default'] = mean_acf(tr_post['loglik'][dflt], 300)
        result['frozen_default'] = float(np.mean([np.ptp(c) == 0 for c in tr_post['ns'][dflt]]))
    else:
        result['ess_bulk_default'] = {k: np.nan for k in tr_post}
        result['acf_ns_default'] = result['acf_loglik_default'] = np.full(301, np.nan)
        result['frozen_default'] = np.nan

    step = max(50, N // 60)
    for thr, key in [(RHAT_THR, 'n_conv'), (1.05, 'n_conv_105')]:
        n_conv, grid, rmax = _convergence_sweep(tr_full, step, thr)
        result[key] = n_conv
    result['conv_grid'] = grid
    result['conv_rmax'] = rmax

    counts = np.stack([_binned_counts(r['chain']['ss'][w0:], T, bin_frames)
                       for r in refs])
    active = counts.max(axis=(0, 1)) > 0
    result['n_bins_active'] = int(active.sum())
    for tag, arr in [('bin', counts[:, :, active].astype(np.float32)),
                     ('occ', (counts[:, :, active] > 0).astype(np.float32))]:
        rb = _rhat_basic(_split_chains(arr)) if active.any() else np.array([])
        rb = np.where(np.isnan(rb), 1.0, rb)
        result[tag + '_frac_101'] = float(np.mean(rb < RHAT_THR)) if rb.size else np.nan
        result[tag + '_frac_105'] = float(np.mean(rb < 1.05)) if rb.size else np.nan
        result[tag + '_rhat_max'] = float(np.max(rb)) if rb.size else np.nan
    p_bin = (counts > 0).mean(axis=1)
    spread = p_bin.max(axis=0) - p_bin.min(axis=0)
    result['bin_disagree'] = int(np.sum(spread[active] > 0.5))
    del counts

    per_chain = [spikes_from_samples(r['chain']['ss'][w0:], T, fs, lag_s=lag_s) for r in refs]
    ref_probs = [pr for pr, _ in per_chain]
    ref_spikes = [sp for _, sp in per_chain]
    best = int(np.nanargmax(np.nanmean(tr_post['logpost'], axis=1)))
    result['ref_best'] = best
    result['ref_best_label'] = labels[best]
    result['ref_chain_score'] = [_score(true_sp, sp, fs) for sp in ref_spikes]
    result['ref_best_score'] = result['ref_chain_score'][best]
    result['ref_chain_ns'] = [float(v) for v in tr_post['ns'].mean(axis=1)]
    result['ref_spikes'] = [np.asarray(sp, dtype=np.float32) for sp in ref_spikes]
    result['true_spikes'] = true_sp.astype(np.float32)
    result['dff'] = y.astype(np.float32)
    result['ref_chain_logpost'] = [float(v) for v in np.nanmean(tr_post['logpost'], axis=1)]
    result['ref_ref_cosmic'] = _pairwise(
        ref_spikes, lambda a, b: _score(a, b, fs)['cosmic'])
    result['ref_ref_probcorr'] = _pairwise(
        ref_probs, lambda a, b: _prob_corr(a, b, bin_frames))
    result['event_agree_all'] = _pairwise(ref_spikes, _event_agree)
    result['event_agree_default'] = _pairwise([ref_spikes[i] for i in dflt], _event_agree)
    result['ref_default_score'] = {
        m: float(np.median([result['ref_chain_score'][i][m] for i in dflt]))
        for m in ('fbeta', 'fbeta_strict', 'cosmic')} if dflt else None

    post_ss = [r['chain']['ss'][w0:] for r in refs]
    result['ref_prob'] = np.stack(ref_probs).astype(np.float32)
    frame_r = {'all': _frame_rhat(post_ss, T),
               'default': _frame_rhat([post_ss[i] for i in dflt], T)}
    del post_ss
    ref_dflt_probs = [ref_probs[i] for i in dflt] if dflt else ref_probs
    pooled_ref = np.mean(ref_dflt_probs, axis=0)
    result['ref_ref_frame'] = _pairwise_agree(ref_dflt_probs)

    grid = [c for c in SWEEP_CHECKPOINTS if c < N] + [N]
    result['sweep_grid'] = np.array([0] + grid)
    sweep_score = {m: np.full((M, len(grid) + 1), np.nan)
                   for m in ('fbeta', 'fbeta_strict', 'cosmic')}
    for k, r in enumerate(refs):
        init_sp = np.clip(inits[k]['spiketimes_'] - 1.0 - lag_s * fs, 0, T - 1) / fs
        sc = _score(true_sp, init_sp, fs)
        for m in sweep_score:
            sweep_score[m][k, 0] = sc[m]
        for gi, n in enumerate(grid, 1):
            _, sp = spikes_from_samples(r['chain']['ss'][n // 2:n], T, fs, lag_s=lag_s)
            sc = _score(true_sp, sp, fs)
            for m in sweep_score:
                sweep_score[m][k, gi] = sc[m]
    result['sweep_score'] = sweep_score

    tidx = _log_idx(N)
    result['trace_idx'] = tidx
    result['ref_traces'] = {k: tr_full[k][:, tidx].astype(np.float32)
                            for k in ('ns', 'loglik', 'Am')}
    del refs, per_chain

    true_counts = np.bincount(np.clip(np.floor(true_sp * fs).astype(int), 0, T - 1),
                              minlength=T).astype(float)

    autos, auto_ss = [], []
    ext_idx, ext_ss, ext_probs, auto_probs = [], [], [], []
    for j in range(K):
        r = _run_chain(y, params, seeds[M + j])
        if r is None:
            continue
        ch = r['chain']
        b0, stop = ch['B_final'], ch['stop_idx']
        prob, sp = spikes_from_samples(ch['ss'][b0:stop], T, fs, lag_s=lag_s)
        tr = _scalar_traces(ch, fs, r['lam_scale'])
        autos.append({
            'B_final': b0, 'stop_idx': stop, 'time': r['time'],
            'hit_max': stop >= int(params.get('max_sweeps', 3000)),
            'vs_ref_frame': _trace_agree(prob, pooled_ref),
            'prob': prob, 'spikes': sp,
            'score': _score(true_sp, sp, fs),
            'event_vs_truth': _event_agree(true_sp, sp),
            'probcorr_vs_truth': _prob_corr(prob, true_counts, bin_frames),
            'vs_best_cosmic': _score(ref_spikes[best], sp, fs)['cosmic'],
            'vs_best_probcorr': _prob_corr(prob, ref_probs[best], bin_frames),
            'vs_chains_cosmic': float(np.nanmean(
                [_score(rs, sp, fs)['cosmic'] for rs in ref_spikes])),
            'vs_chains_probcorr': float(np.nanmean(
                [_prob_corr(prob, rp, bin_frames) for rp in ref_probs])),
            'ns_mean': float(np.mean(tr['ns'][b0:stop])),
            'logpost_mean': float(np.nanmean(tr['logpost'][b0:stop])),
            'kept': {k: tr[k][b0:stop] for k in SCALAR_KEYS},
            'trace_idx': _log_idx(stop),
            'trace_ns': tr['ns'][_log_idx(stop)].astype(np.float32),
        })
        auto_ss.append(ch['ss'][b0:stop])

        if j < task['n_extend']:
            info, e_prob, e_ss = _run_extended(
                y, params, seeds[M + j], ch, prob, pooled_ref, task['extend_sweeps'], fs)
            if info is not None:
                autos[-1].update(info)
                ext_idx.append(len(autos) - 1)
                auto_probs.append(prob)
                ext_probs.append(e_prob)
                ext_ss.append(e_ss)
        del ch, r

    frame_r['auto'] = _frame_rhat(auto_ss, T)
    frame_r['ext'] = _frame_rhat(ext_ss, T)
    del auto_ss, ext_ss
    result['frame_rhat'] = {k: _rhat_summary(v) for k, v in frame_r.items()}
    result['frame_rhat_vals'] = {k: v.astype(np.float32) for k, v in frame_r.items()}
    result['ext_ext_frame'] = _pairwise_agree(ext_probs)

    result['ext_idx'] = ext_idx
    result['auto_prob'] = (np.stack(auto_probs).astype(np.float32) if auto_probs
                           else np.zeros((0, T), dtype=np.float32))
    result['ext_prob'] = (np.stack(ext_probs).astype(np.float32) if ext_probs
                          else np.zeros((0, T), dtype=np.float32))

    result['auto'] = [{k: v for k, v in a.items() if k not in ('prob', 'spikes', 'kept')}
                      for a in autos]
    result['auto_auto_cosmic'] = _pairwise(
        [a['spikes'] for a in autos], lambda a, b: _score(a, b, fs)['cosmic'])
    result['auto_auto_probcorr'] = _pairwise(
        [a['prob'] for a in autos], lambda a, b: _prob_corr(a, b, bin_frames))
    result['event_agree_auto'] = _pairwise([a['spikes'] for a in autos], _event_agree)

    if len(autos) >= 2:
        L = min(len(a['kept']['ns']) for a in autos)
        result['auto_rhat'] = {
            k: rhat_rank(np.stack([a['kept'][k][:L] for a in autos])) if L >= 8 else np.nan
            for k in SCALAR_KEYS}
    else:
        result['auto_rhat'] = {k: np.nan for k in SCALAR_KEYS}
    finite = [v for v in result['auto_rhat'].values() if not np.isnan(v)]
    result['auto_rhat_max'] = max(finite) if finite else np.nan

    result['cell_time'] = time.time() - t_cell
    np.save(task['out_path'], np.array(result, dtype=object), allow_pickle=True)
    return ('{} cell {}: max R-hat {:.3f}, n_conv {}, auto stop {}, per-frame R-hat p95 {:.3f}, '
            'auto vs ext MAE {:.4f} ({:.0f}s).').format(
        task['group'], task['cell_idx'], result['rhat_max'], result['n_conv'],
        [a['stop_idx'] for a in autos], result['frame_rhat']['default']['p95'],
        _auto_median(result, 'vs_ext', 'mae'), result['cell_time'])


def _synthetic_tasks(n_cells, duration, seed):
    from simulation_helpers import generate_synthetic_data

    tasks = []
    for gi, (group, cond) in enumerate(SYNTH_CONDITIONS.items()):
        print('Generating {} cells for {}...'.format(n_cells, group))
        np.random.seed(seed + gi)
        dff, true_spikes, _, _, _, _ = generate_synthetic_data(
            n_cells=n_cells, fs=cond['fs'], duration=duration,
            tau=cond['tau'], snr=cond['snr'])
        params = {'f': cond['fs'], 'p': 2}
        for i in range(n_cells):
            tasks.append({'group': group, 'gi': gi, 'cell_idx': i, 'dff': dff[i],
                          'true_spikes': true_spikes[i], 'fs': cond['fs'],
                          'params': params})
    return tasks


def _allen_tasks(h5_path, n_cells, seed):
    from allen_ground_truth import load_aggregated_data, _EXCLUDED_DATASETS

    slow, fast = load_aggregated_data(h5_path)
    rng = np.random.default_rng(seed)
    tasks = []
    for gi, (group, groups) in enumerate([('allen_slow', slow), ('allen_fast', fast)]):
        pool = []
        for (exp_name, _, _), gd in groups.items():
            if exp_name in _EXCLUDED_DATASETS:
                continue
            kurt = helpers.compute_kurtosis(gd['dff'])
            for i in np.where(kurt >= 0.5)[0]:
                pool.append((gd, int(i)))
        n_take = min(n_cells // 2, len(pool))
        print('Sampling {} of {} eligible {} cells...'.format(n_take, len(pool), group))
        for ci, pi in enumerate(rng.choice(len(pool), size=n_take, replace=False)):
            gd, i = pool[pi]
            fs, tau = float(gd['fs']), float(gd['tau'])
            tau_rise = 0.05
            g_rise  = float(np.exp(-1.0 / (tau_rise * fs)))
            g_decay = float(np.exp(-1.0 / (tau * fs)))
            params = {
                'f': fs, 'p': 2, 'marg': 0, 'upd_gam': 1,
                'g': [g_rise + g_decay, -g_rise * g_decay], 'defg': [g_rise, g_decay],
                'TauStd': [tau_rise * fs, tau * fs], 'lam_scale': 1.0,
            }
            tasks.append({'group': group, 'gi': 10 + gi, 'cell_idx': ci,
                          'dff': gd['dff'][i], 'true_spikes': gd['spikes_list'][i],
                          'fs': fs, 'params': params})
    return tasks


def run_test(data_dir=_DEFAULT_DATA_DIR, n_cells=16, duration=300.0, n_chains=10,
             n_sweeps=10000, n_auto=10, warmup_frac=0.5, n_allen=16,
             allen_h5=_DEFAULT_ALLEN_H5, workers=None, seed=0, overwrite=False,
             n_extend=None, extend_sweeps=EXTEND_SWEEPS):
    n_extend = n_auto if n_extend is None else min(int(n_extend), n_auto)
    cell_dir = os.path.join(data_dir, 'cells')
    os.makedirs(cell_dir, exist_ok=True)

    tasks = _synthetic_tasks(n_cells, duration, seed)
    if n_allen > 0:
        if os.path.exists(allen_h5):
            tasks += _allen_tasks(allen_h5, n_allen, seed)
        else:
            print('No Allen file at {} -- skipping Allen cells.'.format(allen_h5))

    todo = []
    for t in tasks:
        t['out_path'] = os.path.join(cell_dir, '{}_{:03d}.npy'.format(t['group'], t['cell_idx']))
        if os.path.exists(t['out_path']) and not overwrite:
            prev = np.load(t['out_path'], allow_pickle=True).item()
            same = (prev.get('n_sweeps') == n_sweeps and prev.get('n_chains') == n_chains
                    and len(prev.get('auto', [])) == n_auto
                    and prev.get('n_extend') == n_extend
                    and prev.get('extend_sweeps') == extend_sweeps)
            if prev.get('version') == RESULT_VERSION and (prev.get('skipped') or same):
                continue
        rng = np.random.default_rng([seed, t['gi'], t['cell_idx']])
        t['seeds'] = [int(s) for s in rng.integers(0, 2 ** 31 - 1, size=n_chains + n_auto)]
        t.update({'n_chains': n_chains, 'n_sweeps': n_sweeps, 'n_auto': n_auto,
                  'warmup_frac': warmup_frac, 'n_extend': n_extend,
                  'extend_sweeps': int(extend_sweeps)})
        todo.append(t)

    print('{} cells total, {} to run ({} already done).'.format(
        len(tasks), len(todo), len(tasks) - len(todo)))
    if not todo:
        return

    todo.sort(key=lambda t: -len(t['dff']))
    workers = workers or os.cpu_count()
    t0 = time.time()
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futures = {ex.submit(_run_cell, t): t for t in todo}
        for n_done, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            try:
                msg = fut.result()
            except Exception as exc:
                msg = '{} cell {} failed: {}'.format(t['group'], t['cell_idx'], exc)
            print('  [{}/{}] {}'.format(n_done, len(todo), msg), flush=True)
    print('Finished in {:.1f} min. Results in {}.'.format((time.time() - t0) / 60, cell_dir))


def _median_signed_error(true_sp, pred_sp):
    it, ip = _match(true_sp, pred_sp)
    if len(it) == 0:
        return np.nan
    return float(np.median(pred_sp[ip] - true_sp[it])) * 1000.0


def _match(t, p):
    from timing_calibration import _match_pairs
    return _match_pairs(np.asarray(t, dtype=float), np.asarray(p, dtype=float), PERTURB_TOL)


def _perturb_tasks(n_cells, duration, seed):
    from simulation_helpers import generate_synthetic_data

    cond = PERTURB_COND
    fs = cond['fs']
    np.random.seed(seed + 100)
    dff, true_spikes, _, _, _, _ = generate_synthetic_data(
        n_cells=int(np.ceil(n_cells * 1.5)), fs=fs, duration=duration,
        tau=cond['tau'], snr=cond['snr'])

    burst_isi = 2.0 / (10.0 * fs)
    params = {'f': fs, 'p': 2}
    tasks = []
    for i in range(len(true_spikes)):
        t = np.sort(np.asarray(true_spikes[i], dtype=float))
        if np.sum(np.abs(np.diff(t) - burst_isi) < 1e-9) >= BURSTY_MIN_PAIRS or len(t) == 0:
            continue
        y = np.asarray(dff[i], dtype=np.float64)
        np.random.seed(seed + 1000 + i)
        base = get_init_sample(y, dict(params))
        inits = []
        for sh in PERTURB_SHIFTS:
            sam = dict(base)
            sam['spiketimes_'] = np.clip(np.asarray(base['spiketimes_'], dtype=float) + sh,
                                         1e-3, len(y))
            inits.append(sam)
        tasks.append({'cell_idx': i, 'dff': y, 'true_spikes': t, 'fs': fs,
                      'params': params, 'inits': inits, 'seed': seed + 2000 + i})
        if len(tasks) == n_cells:
            break
    return tasks


def _perturb_cell_omsi(task):
    fs, t, idx = task['fs'], task['true_spikes'], task['sweep_idx']
    out = np.full((len(PERTURB_SHIFTS), len(idx) + 1), np.nan)
    for k, init in enumerate(task['inits']):
        out[k, 0] = _median_signed_error(t, (np.sort(init['spiketimes_']) - 1.0) / fs)
        r = _run_chain(task['dff'], task['params'], task['seed'] + k, init=dict(init),
                       n_sweeps=task['n_sweeps'])
        if r is None:
            continue
        ss = r['chain']['ss']
        for j, i in enumerate(idx):
            if i < len(ss):
                out[k, j + 1] = _median_signed_error(
                    t, (np.sort(np.asarray(ss[i], dtype=float)) - 1.0) / fs)
    return out


def run_perturb(data_dir=_DEFAULT_DATA_DIR, n_cells=PERTURB_CELLS, duration=120.0,
                n_sweeps=PERTURB_SWEEPS, workers=None, seed=0, run_matlab=True):
    os.makedirs(data_dir, exist_ok=True)
    tasks = _perturb_tasks(n_cells, duration, seed)
    idx = _log_idx(n_sweeps, 60)
    print('Perturbation test: {} cells x {} shifts x {} sweeps...'.format(
        len(tasks), len(PERTURB_SHIFTS), n_sweeps))

    for t in tasks:
        t.update({'n_sweeps': n_sweeps, 'sweep_idx': idx})
    out = {'shifts': np.array(PERTURB_SHIFTS), 'sweep_idx': np.asarray(idx),
           'fs': np.array([tasks[0]['fs']]), 'cell_idx': np.array([t['cell_idx'] for t in tasks])}

    print('Running OMSI...')
    t0 = time.time()
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count(), mp_context=ctx) as ex:
        res = list(ex.map(_perturb_cell_omsi, tasks))
    out['omsi'] = np.stack(res, axis=1)
    print('  OMSI took {:.1f} min.'.format((time.time() - t0) / 60))

    if run_matlab:
        from run_pnev_MCMC import run_matlab_pnevMCMC

        print('Running CaImAn (MATLAB) from its own shifted starts...')
        dff = np.stack([t['dff'] for t in tasks for _ in PERTURB_SHIFTS])
        shifts = [float(sh) for _ in tasks for sh in PERTURB_SHIFTS]
        _, _, _, _, samples, init_sp = run_matlab_pnevMCMC(
            dff, fs=tasks[0]['fs'], tau=PERTURB_COND['tau'],
            n_sweeps=n_sweeps, return_samples=True, init_shifts=shifts, burn_in=0,
            verbose=False)
        cai = np.full((len(PERTURB_SHIFTS), len(tasks), len(idx) + 1), np.nan)
        fs = tasks[0]['fs']
        for c, t in enumerate(tasks):
            for k in range(len(PERTURB_SHIFTS)):
                row = c * len(PERTURB_SHIFTS) + k
                ss = samples[row]
                cai[k, c, 0] = _median_signed_error(t['true_spikes'], np.sort(init_sp[row]) / fs)
                for j, i in enumerate(idx):
                    if i < len(ss):
                        cai[k, c, j + 1] = _median_signed_error(
                            t['true_spikes'], np.sort(ss[i]) / fs)
        out['caiman'] = cai

    out_path = os.path.join(data_dir, 'perturb.npz')
    np.savez(out_path, **out)
    print('Saved {}.'.format(out_path))


def _load_results(data_dir):
    paths = sorted(glob.glob(os.path.join(data_dir, 'cells', '*.npy')))
    res = [np.load(p, allow_pickle=True).item() for p in paths]
    stale = [r for r in res if r['group'] not in GROUP_ORDER]
    if stale:
        print('Ignoring {} result files from groups no longer in the benchmark ({}).'.format(
            len(stale), ', '.join(sorted({r['group'] for r in stale}))))
    res = [r for r in res if r['group'] in GROUP_ORDER]
    order = {g: i for i, g in enumerate(GROUP_ORDER)}
    res.sort(key=lambda r: (order.get(r['group'], 99), r['cell_idx']))
    return res


def _by_group(results, fn):
    out = {}
    for g in GROUP_ORDER:
        vals = [fn(r) for r in results if r['group'] == g and not r['skipped']]
        if vals:
            out[g] = np.asarray(vals, dtype=float)
    return out


def _strip(ax, series, ylabel, hline=None, log=False):
    rng = np.random.default_rng(0)
    groups = [g for g in GROUP_ORDER if any(g in d for _, d, _ in series)]
    n_s = len(series)
    width = 0.8 / n_s
    for si, (label, data, style) in enumerate(series):
        for xi, g in enumerate(groups):
            v = data.get(g, np.array([]))
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            xc = xi - 0.4 + width * (si + 0.5)
            kw = dict(s=6, linewidths=0.6)
            kw.update(style)
            c = kw.pop('color', GROUP_COLORS[g])
            if kw.pop('filled', True):
                kw.update(color=c)
            else:
                kw.update(facecolors='none', edgecolors=c)
            ax.scatter(xc + rng.uniform(-width / 3, width / 3, len(v)), v, **kw)
            ax.plot([xc - width / 2.2, xc + width / 2.2], [np.median(v)] * 2, color='k', lw=0.8)
    if hline is not None:
        for h in np.atleast_1d(hline):
            ax.axhline(h, color='0.5', lw=0.6, ls='--')
    if log:
        ax.set_yscale('log')
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([GROUP_NAMES[g] for g in groups], rotation=30, ha='right', fontsize=6)
    ax.set_ylabel(ylabel)
    if n_s > 1:
        for label, _, style in series:
            filled = style.get('filled', True)
            c = style.get('color', '0.3')
            ax.scatter([], [], s=8, marker=style.get('marker', 'o'), linewidths=0.6,
                       facecolors=c if filled else 'none', edgecolors=c, label=label)
        ax.legend(frameon=False, fontsize=5.5, handletextpad=0.2, borderaxespad=0.1)


def _plot_example(fig, spec, r, window_s=20.0):
    fs = r['fs']
    dflt = r['default_idx']
    color = GROUP_COLORS[r['group']]
    sub = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=spec, hspace=0.15,
                                           height_ratios=[1.3, 0.45, 0.8, 1.0])

    ax_n = fig.add_subplot(sub[0])
    tidx = r['trace_idx']
    for k in dflt:
        ax_n.plot(tidx + 1, r['ref_traces']['ns'][k], color=color, lw=0.6, alpha=0.8)
    ax_n.axvspan(r['n_sweeps'] // 2, r['n_sweeps'], color='0.5', alpha=0.1, linewidth=0)
    ax_n.set_xscale('log')
    ax_n.set_ylim(bottom=0)
    ax_n.set_xlabel('sweep', labelpad=1)
    ax_n.set_ylabel('spike count')
    ax_n.set_title('{} #{}\n$\\hat{{R}}$ = {:.1f}, event agreement = {:.2f}'.format(
        GROUP_NAMES[r['group']], r['cell_idx'], r['rhat_default_max'],
        r['event_agree_default']), fontsize=6.5)

    true_sp = np.asarray(r['true_spikes'], dtype=float)
    dur = r['n_frames'] / fs
    w = min(window_s, dur)
    starts = np.arange(0.0, dur - w + 1e-9, 1.0)
    t0 = starts[int(np.argmax([np.sum((true_sp >= s) & (true_sp < s + w)) for s in starts]))]

    ax_y = fig.add_subplot(sub[2])
    t = np.arange(r['n_frames']) / fs
    m = (t >= t0) & (t < t0 + w)
    ax_y.plot(t[m] - t0, r['dff'][m], color='0.3', lw=0.5)
    ax_y.set_xlim(0, w)
    ax_y.tick_params(axis='x', bottom=False, labelbottom=False)
    ax_y.set_yticks([])
    ax_y.spines['left'].set_visible(False)
    ax_y.spines['bottom'].set_visible(False)

    ax_r = fig.add_subplot(sub[3], sharex=ax_y)
    rows = [('true', true_sp, 'k')] + [('', np.asarray(r['ref_spikes'][k], dtype=float), color)
                                       for k in dflt]
    for i, (_, sp, c) in enumerate(rows):
        sp = sp[(sp >= t0) & (sp < t0 + w)] - t0
        ax_r.vlines(sp, i + 0.1, i + 0.9, color=c, lw=0.6)
    ax_r.set_ylim(len(rows), 0)
    ax_r.set_yticks([0.5, len(rows) / 2 + 0.5])
    ax_r.set_yticklabels(['true', 'chains'], fontsize=5.5)
    ax_r.tick_params(axis='y', length=0)
    ax_r.set_xlabel('time (s)', labelpad=1)
    ax_r.spines['left'].set_visible(False)
    return ax_n, ax_y, ax_r


def plot_figure(data_dir=_DEFAULT_DATA_DIR, examples=None):
    from caiman_convergence import _load as _load_caiman, _keys, _shared_max

    results = _load_results(data_dir)
    done = [r for r in results if not r['skipped'] and r['group'] in SYNTH_CONDITIONS]
    if not done:
        raise FileNotFoundError('No results in {}. Run --mode test first.'.format(data_dir))
    old = [r for r in done if r.get('version') != RESULT_VERSION]
    if old:
        raise RuntimeError('{} result files are from an older version -- rerun --mode test.'.format(
            len(old)))

    cai = {k: v for k, v in _load_caiman(data_dir, fixed=False).items()
           if k[0] in SYNTH_CONDITIONS}
    if not cai:
        print('No CaImAn results in {} -- plotting OMSI only.'.format(data_dir))
    keys = _keys(cai) if cai else SCALAR_KEYS
    cai_cells = [cai[(r['group'], r['cell_idx'])] for r in done
                 if (r['group'], r['cell_idx']) in cai]

    exs = []
    for e in (examples or EXAMPLE_CELLS).split(','):
        g, i = e.split(':')
        exs.append(next(r for r in done if r['group'] == g and r['cell_idx'] == int(i)))
    print('Example cells: {}.'.format(', '.join(
        '{}:{}'.format(r['group'], r['cell_idx']) for r in exs)))
    groups = [g for g in GROUP_ORDER if any(r['group'] == g for r in done)]

    def _spread(r):
        ns = np.asarray(r.get('ref_chain_ns', r.get('chain_ns')))[r['default_idx']]
        return min(100.0 * np.std(ns, ddof=1) / max(np.mean(ns), 1.0), SPREAD_CAP)

    omsi_kw = {'color': METHOD_COLORS['OMSI']}
    cai_kw = {'color': METHOD_COLORS['CaImAn']}

    fig = plt.figure(figsize=(6.5, 9.4), dpi=300)
    gs = gridspec.GridSpec(4, 1, figure=fig, hspace=0.6, height_ratios=[1.9, 0.9, 0.9, 0.9])
    gs_ex = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.35)
    for j, r in enumerate(exs):
        _plot_example(fig, gs_ex[0, j], r)

    ax_e = fig.add_subplot(gs[1])
    ess = [
        ('OMSI, spike count', _by_group(done, lambda r: r['ess_bulk_default']['ns']),
         dict(omsi_kw, filled=False)),
        ('OMSI, log-lik.', _by_group(done, lambda r: r['ess_bulk_default']['loglik']), omsi_kw),
    ]
    if cai:
        ess += [
            ('CaImAn, spike count', _by_group(cai_cells, lambda r: r['ess_bulk_default']['ns']),
             dict(cai_kw, filled=False)),
            ('CaImAn, log-lik.', _by_group(cai_cells, lambda r: r['ess_bulk_default']['loglik']),
             cai_kw),
        ]
    _strip(ax_e, ess, 'bulk ESS', hline=ESS_THR, log=True)
    ax_e.minorticks_off()
    ax_e.set_xticklabels([GROUP_NAMES[g] for g in groups], rotation=0, ha='center', fontsize=6)
    ax_e.legend(frameon=False, fontsize=6, handletextpad=0.2, loc='upper left',
                bbox_to_anchor=(1.0, 1.0))

    gs_mix = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[2], wspace=0.5)
    gs_agr = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[3], wspace=0.5)

    ax_c = fig.add_subplot(gs_mix[0, 0:2])
    rhat = [('OMSI, auto-stop', _by_group(done, lambda r: _shared_max(r['auto_rhat'], keys)),
             omsi_kw)]
    if cai:
        rhat.append(('CaImAn', _by_group(cai_cells, lambda r: _shared_max(
            r['rhat_default'], keys)), cai_kw))
    _strip(ax_c, rhat, 'max split $\\hat{R}$', hline=RHAT_THR, log=False)
    ax_c.set_ylim(0., 6)
    ax_c.set_xticklabels([GROUP_NAMES[g] for g in groups], rotation=0, ha='center', fontsize=6)
    for xi, g in enumerate(groups):
        n_nan = sum(int(np.sum(np.isnan(d[g]))) for _, d, _ in rhat if g in d)
        if n_nan:
            ax_c.text(xi, 0.75, '{} identical'.format(n_nan), ha='center', va='bottom',
                      fontsize=5, color='0.4')
    ax_c.legend(frameon=False, fontsize=6, handletextpad=0.2, loc='upper left')

    ax_s = fig.add_subplot(gs_mix[0, 2])
    spread = [('OMSI', _by_group(done, _spread), omsi_kw)]
    if cai:
        spread.append(('CaImAn', _by_group(cai_cells, _spread), cai_kw))
    _strip(ax_s, spread, 'spike-count spread\nbetween chains (% of count)')
    ax_s.set_ylim(0, SPREAD_CAP * 1.05)
    ax_s.set_yticks([0, 25, 50, 75, 100])
    ax_s.set_yticklabels(['0', '25', '50', '75', '$\\geq$100'])

    ax_f = fig.add_subplot(gs_agr[0, 2])
    for g in groups:
        acfs = np.stack([r['acf_ns_default'] for r in done if r['group'] == g])
        with np.errstate(all='ignore'):
            med = np.nanmedian(acfs, axis=0)
        ax_f.plot(np.arange(len(med)), med, color=GROUP_COLORS[g], lw=0.9,
                  label=GROUP_NAMES[g])
    ax_f.axhline(0, color='0.5', lw=0.6, ls='--')
    ax_f.set_xlabel('lag (sweeps)')
    ax_f.set_ylabel('spike-count ACF')
    ax_f.set_ylim(-0.2, 1.02)
    ax_f.legend(frameon=False, fontsize=5.5, loc='upper left', bbox_to_anchor=(1.02, 1.0),
                handlelength=1.2)

    ax_g = fig.add_subplot(gs_agr[0, 0])
    _strip(ax_g, [('', _by_group(done, lambda r: r['event_agree_auto']), {})],
           'event agreement\nbetween runs (F1)')
    ax_h = fig.add_subplot(gs_agr[0, 1])
    _strip(ax_h, [('', _by_group(done, lambda r: r['auto_auto_probcorr']), {})],
           'spike prob. correlation\nbetween runs')
    for ax in (ax_g, ax_h):
        ax.set_ylim(0, 1.03)


    for ext in ('png', 'svg'):
        out = os.path.join(data_dir, 'convergence_benchmark.{}'.format(ext))
        fig.savefig(out, bbox_inches='tight')
        print('Saved {}.'.format(out))
    plt.close(fig)


def _busiest_window(true_sp, dur, w):

    starts = np.arange(0.0, dur - w + 1e-9, 1.0)
    counts = [np.sum((true_sp >= s) & (true_sp < s + w)) for s in starts]
    return float(starts[int(np.argmax(counts))])


def _plot_frame_example(fig, spec, r, window_s=FRAME_WINDOW_S, first=True):

    fs = r['fs']
    T = r['n_frames']
    dflt = r['default_idx'] or list(range(r['n_chains']))
    color = GROUP_COLORS[r['group']]
    true_sp = np.asarray(r['true_spikes'], dtype=float)
    w = min(window_s, T / fs)
    t0 = _busiest_window(true_sp, T / fs, w)
    t = np.arange(T) / fs
    m = (t >= t0) & (t < t0 + w)
    tw = t[m] - t0

    sub = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=spec, hspace=0.12,
                                           height_ratios=[0.7, 0.15, 1.0, 1.0])

    ax_y = fig.add_subplot(sub[0])
    ax_y.plot(tw, r['dff'][m], color='0.3', lw=0.5)
    ax_y.set_xlim(0, w)
    ax_y.set_yticks([])
    for s in ('left', 'bottom'):
        ax_y.spines[s].set_visible(False)
    fr = r['frame_rhat']['default']
    ax_y.set_title('{} #{}\nper-frame $\\hat{{R}}$, {} chains: median {:.3f}, '
                   '95th pct {:.3f}'.format(
                       GROUP_NAMES[r['group']], r['cell_idx'], len(dflt),
                       fr['median'], fr['p95']), fontsize=6, pad=2)

    ax_t = fig.add_subplot(sub[1], sharex=ax_y)
    sp = true_sp[(true_sp >= t0) & (true_sp < t0 + w)] - t0
    ax_t.vlines(sp, 0.1, 0.9, color='k', lw=0.6)
    ax_t.set_ylim(0, 1)
    ax_t.set_yticks([0.5])
    ax_t.set_yticklabels(['true'] if first else [''], fontsize=5)
    ax_t.tick_params(axis='y', length=0)
    for s in ('left', 'bottom'):
        ax_t.spines[s].set_visible(False)

    # Each chain's own trace, min-max band across chains, and median.
    ax_p = fig.add_subplot(sub[2], sharex=ax_y)
    P = np.asarray(r['ref_prob'])[dflt][:, m]
    for k, row in enumerate(P):
        ax_p.plot(tw, row, color=color, lw=0.35, alpha=0.6,
                  label='single chain' if k == 0 else None)
    ax_p.fill_between(tw, P.min(axis=0), P.max(axis=0), color=color, alpha=0.25,
                      linewidth=0, label='min-max across chains')
    ax_p.plot(tw, np.median(P, axis=0), color='k', lw=0.5, label='median')
    # Legends say which panel is ref. chains vs one seed.
    if first:
        ax_p.set_ylabel('spike prob.', fontsize=6)
        ax_p.legend(frameon=False, fontsize=5, loc='upper left', handlelength=1.0,
                    labelspacing=0.2, borderaxespad=0.1)

    ax_a = fig.add_subplot(sub[3], sharex=ax_y)
    top = float(P.max()) if P.size else 1.0
    if len(r['ext_idx']):
        a = r['auto'][r['ext_idx'][0]]
        pe = np.asarray(r['ext_prob'][0])[m]
        pa = np.asarray(r['auto_prob'][0])[m]
        ax_a.plot(tw, pe, color='k', lw=1.0, alpha=0.35,
                  label='extended, {} samples'.format(a['ext_stop'] - a['ext_B_final']))
        ax_a.plot(tw, pa, color=METHOD_COLORS['OMSI'], lw=0.6,
                  label='auto-stop, {} samples'.format(a['stop_idx'] - a['B_final']))
        ax_a.text(1.0, 1.0, 'MAE {:.3f}\nSpearman {:.3f}'.format(
            a['vs_ext']['mae'], a['vs_ext']['spearman']),
            transform=ax_a.transAxes, ha='right', va='top', fontsize=5)
        ax_a.legend(frameon=False, fontsize=5, loc='upper left', handlelength=1.0,
                    labelspacing=0.2, borderaxespad=0.1)
        top = max(top, float(pe.max()), float(pa.max()))
    if first:
        ax_a.set_ylabel('spike prob.', fontsize=6)
    ax_a.set_xlabel('time (s)', labelpad=1, fontsize=6)
    ax_a.tick_params(labelsize=5.5)
    ax_p.tick_params(labelsize=5.5)

    for ax in (ax_p, ax_a):
        ax.set_ylim(0, max(1.0, top) * 1.15)
        ax.set_yticks([0, 1])
        if not first:
            ax.set_yticklabels([])
    for ax in (ax_y, ax_t, ax_p):
        ax.tick_params(axis='x', bottom=False, labelbottom=False)


def _typical_cell(cells):

    cells = [r for r in cells if r['ext_idx'] and np.isfinite(r['frame_rhat']['default']['p95'])]
    if not cells:
        return None
    v = np.array([r['frame_rhat']['default']['p95'] for r in cells])
    return cells[int(np.argmin(np.abs(v - np.median(v))))]


def plot_frame_figure(data_dir=_DEFAULT_DATA_DIR, examples=None):

    results = _load_results(data_dir)
    done = [r for r in results if not r['skipped'] and r['group'] in SYNTH_CONDITIONS]
    if not done:
        raise FileNotFoundError('No results in {}. Run --mode test first.'.format(data_dir))
    old = [r for r in done if r.get('version') != RESULT_VERSION]
    if old:
        raise RuntimeError('{} result files are from an older version -- rerun --mode test.'.format(
            len(old)))

    exs = []
    for e in (examples or FRAME_EXAMPLES).split(','):
        g, i = e.split(':')
        if i == 'typical':
            ex = _typical_cell([r for r in done if r['group'] == g])
        else:
            ex = next((r for r in done if r['group'] == g and r['cell_idx'] == int(i)), None)
        if ex is None:
            raise ValueError('Example cell {} not in synthetic results -- pick another with '
                             '--frame-examples.'.format(e))
        exs.append(ex)
    print('Example cells: {}.'.format(', '.join(
        '{}:{}'.format(r['group'], r['cell_idx']) for r in exs)))

    # Fixed 8 x 7 in page with explicit margins -- saved without
    # bbox_inches='tight' so the output size stays exactly that.
    n_ex = len(exs)
    fig_h = 7.0
    fig = plt.figure(figsize=(8.0, fig_h), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, left=0.08, right=0.98,
                           top=1 - 0.35 / fig_h, bottom=0.42 / fig_h,
                           hspace=0.3, height_ratios=[1.6, 3.9])
    gs_ex = gridspec.GridSpecFromSubplotSpec(1, n_ex, subplot_spec=gs[0], wspace=0.15)
    for k, ex in enumerate(exs):
        _plot_frame_example(fig, gs_ex[k], ex, first=(k == 0))

    def _rh(tag, m, cap=None):
        d = _by_group(done, lambda r: r['frame_rhat'][tag][m])
        return {k: np.minimum(v, cap) for k, v in d.items()} if cap else d

    def _finish(ax, top_row):
        plt.setp(ax.get_xticklabels(), rotation=0, ha='center')
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()
        # One legend per column, above its top panel so it covers no points.
        if top_row:
            ax.legend(frameon=False, fontsize=5.5, handletextpad=0.2, handlelength=1.0,
                      columnspacing=1.0, ncol=3, loc='lower left',
                      bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)

    # Left column: per-frame R-hat. Right column: auto-stop vs longer chains.
    gs_s = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=gs[1], hspace=0.4, wspace=0.3)

    rh_series = [('ref., default starts', 'default', {}),
                 ('ref., all starts', 'all', {'filled': False}),
                 ('auto-stop runs', 'auto', {'marker': '^'})]
    panels = [('median', FRAME_MED_CAP, 'median per-frame $\\hat{R}$'),
              ('p95', FRAME_P95_CAP, '95th pct per-frame $\\hat{R}$'),
              ('frac_gt_105', None, 'frac. frames $\\hat{R}$ > 1.05')]
    for pi, (m, cap, ylabel) in enumerate(panels):
        ax = fig.add_subplot(gs_s[pi, 0])
        series = [(lab, _rh(tag, m, cap), st) for lab, tag, st in rh_series]
        _strip(ax, series, ylabel, hline=[RHAT_THR, 1.05] if cap else None)
        if cap:
            ax.set_ylim(0.99, cap + 0.02 * (cap - 1.0))
            ticks = np.linspace(1.0, cap, 5)
            ax.set_yticks(ticks)
            ax.set_yticklabels(['{:g}'.format(round(v, 3)) for v in ticks[:-1]]
                               + ['$\\geq${:g}'.format(cap)])
        else:
            ax.set_ylim(0, 1.03)
        _finish(ax, pi == 0)

    ag_series = [('auto vs extension', 'vs_ext', {}),
                 ('auto vs next window (MC floor)', 'vs_next', {'filled': False}),
                 ('auto vs pooled ref.', 'vs_ref_frame', {'marker': '^'})]
    panels = [('mae', 0.01, 'per-frame MAE'),
              ('max_abs', None, 'max per-frame |diff|'),
              ('spearman', 0.99, 'per-frame Spearman')]
    for pi, (m, hl, ylabel) in enumerate(panels):
        ax = fig.add_subplot(gs_s[pi, 1])
        series = [(lab, _by_group(done, lambda r, key=key: _auto_median(r, key, m)), st)
                  for lab, key, st in ag_series]
        _strip(ax, series, ylabel, hline=hl)
        if m == 'spearman':
            ax.set_ylim(top=1.005)
        else:
            ax.set_ylim(bottom=0)
        _finish(ax, pi == 0)

    for ext in ('png', 'svg'):
        out = os.path.join(data_dir, 'convergence_frames.{}'.format(ext))
        fig.savefig(out)
        print('Saved {}.'.format(out))
    plt.close(fig)


def _mm(v, fmt='.3f'):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 'n/a'
    med = np.median(v)
    return '{} +/- {}'.format(format(med, fmt), format(np.median(np.abs(v - med)), fmt))


def _print_frame_rhat(name, fr):

    print('    Per-frame R-hat, {:<15} median {}   95th pct {}   frac > {} {}   '
          'frac > 1.05 {}'.format(
              name, _mm([f['median'] for f in fr]), _mm([f['p95'] for f in fr]), RHAT_THR,
              _mm([f['frac_gt_101'] for f in fr]), _mm([f['frac_gt_105'] for f in fr])))
    print('      {:<30} {} active frames/cell, {} frames with R-hat inf over all cells'.format(
        '', _mm([f['n_frames'] for f in fr], '.0f'), sum(f['n_inf'] for f in fr)))


def print_stats(data_dir=_DEFAULT_DATA_DIR):
    results = _load_results(data_dir)
    if not results:
        raise FileNotFoundError('No results in {}. Run --mode test first.'.format(data_dir))
    old = [r for r in results if not r['skipped'] and r.get('version') != RESULT_VERSION]
    if old:
        raise RuntimeError('{} result files are from an older version -- rerun --mode test.'.format(
            len(old)))

    print('\n' + '=' * 78)
    print('CONVERGENCE BENCHMARK')
    print('=' * 78)
    r0 = next(r for r in results if not r['skipped'])
    print('{} reference chains x {} sweeps (first half warmup); {} auto-stop runs per cell.'.format(
        r0['n_chains'], r0['n_sweeps'], len(r0['auto'])))
    print('First {} auto-stop runs per cell re-run from same seed to {} sweeps (extended).'.format(
        r0['n_extend'], r0['extend_sweeps']))
    print('Per-frame metrics use frames where some chain/trace has spike prob >= {}.'.format(
        FRAME_P_MIN))
    print('Values are median +/- MAD across cells.')

    for g in GROUP_ORDER:
        rs = [r for r in results if r['group'] == g]
        if not rs:
            continue
        done = [r for r in rs if not r['skipped']]
        print('\n--- {} ({} cells, {} skipped by SNR gate, {} with fast-indicator init override) ---'.format(
            g, len(rs), len(rs) - len(done), sum(r.get('p_switched', False) for r in done)))
        if not done:
            continue

        rmax = np.array([r['rhat_max'] for r in done])
        rdef = np.array([r['rhat_default_max'] for r in done])
        n_def = len(done[0]['default_idx'])
        print('  Reference chains')
        print('    Max split R-hat, {} default starts {:>16}   {}/{} cells < {}  '
              '({} undefined: identical frozen chains)'.format(
                  n_def, _mm(rdef), int(np.sum(rdef < RHAT_THR)), len(done), RHAT_THR,
                  int(np.sum(np.isnan(rdef)))))
        print('    Default starts: bulk ESS ns {}   loglik {}   constant spike count {}'.format(
            _mm([r['ess_bulk_default']['ns'] for r in done], '.0f'),
            _mm([r['ess_bulk_default']['loglik'] for r in done], '.0f'),
            _mm([r['frozen_default'] for r in done], '.2f')))
        print('    Max split R-hat (scalars)     {:>20}   {}/{} cells < {}, {}/{} < 1.05'.format(
            _mm(rmax), int(np.sum(rmax < RHAT_THR)), len(done), RHAT_THR,
            int(np.sum(rmax < 1.05)), len(done)))
        for k in SCALAR_KEYS:
            print('    {:<10} R-hat {:>16}   bulk ESS {:>16}   tail ESS {:>16}   IAT {:>14}'.format(
                k, _mm([r['rhat'][k] for r in done]),
                _mm([r['ess_bulk'][k] for r in done], '.0f'),
                _mm([r['ess_tail'][k] for r in done], '.0f'),
                _mm([r['iat'][k] for r in done], '.1f')))
        ess_ns = np.array([r['ess_bulk']['ns'] for r in done])
        print('    Cells with bulk ESS(ns) >= {}  {}/{}'.format(
            ESS_THR, int(np.sum(ess_ns >= ESS_THR)), len(done)))
        print('    Active bins, R-hat < {}, counts     {:>20}   (< 1.05: {})'.format(
            RHAT_THR, _mm([r['bin_frac_101'] for r in done]),
            _mm([r['bin_frac_105'] for r in done])))
        print('    Active bins, R-hat < {}, occupancy  {:>20}   (< 1.05: {})'.format(
            RHAT_THR, _mm([r['occ_frac_101'] for r in done]),
            _mm([r['occ_frac_105'] for r in done])))
        print('    Bins where chain spike prob differs > 0.5   {}   (total over cells: {})'.format(
            _mm([r['bin_disagree'] for r in done], '.0f'),
            int(sum(r['bin_disagree'] for r in done))))
        _print_frame_rhat('default starts', [r['frame_rhat']['default'] for r in done])
        _print_frame_rhat('all starts', [r['frame_rhat']['all'] for r in done])
        nc = np.array([r['n_conv'] for r in done])
        print('    Sweeps to R-hat < {}          {:>20}   ({} never within {} sweeps)'.format(
            RHAT_THR, _mm(nc, '.0f'), int(np.sum(~np.isfinite(nc))), r0['n_sweeps']))
        print('    Event agreement (F1): default starts {}   all starts {}   auto-stop runs {}'.format(
            _mm([r['event_agree_default'] for r in done]),
            _mm([r['event_agree_all'] for r in done]),
            _mm([r['event_agree_auto'] for r in done])))

        grid = done[0]['sweep_grid']
        print('  Accuracy vs sweeps, default-start chains (column "start" = NNLS start)')
        print('    {:<14}'.format('') + ''.join(
            '{:>7}'.format('start' if n == 0 else n) for n in grid))
        for m, name in [('fbeta', 'F_beta window'), ('fbeta_strict', 'F_beta strict'),
                        ('cosmic', 'CosMIC')]:
            curves = np.stack([np.median(r['sweep_score'][m][r['default_idx']], axis=0)
                               for r in done])
            print('    {:<14}'.format(name) + ''.join(
                '{:>7.3f}'.format(v) for v in np.median(curves, axis=0)))

        with_auto = [r for r in done if r['auto']]
        if not with_auto:
            continue
        stops = np.array([np.median([a['stop_idx'] for a in r['auto']]) for r in with_auto])
        burns = np.array([np.median([a['B_final'] for a in r['auto']]) for r in with_auto])
        n_early = sum(1 for r in with_auto for a in r['auto']
                      if not np.isfinite(r['n_conv']) or a['stop_idx'] < r['n_conv'])
        n_runs = sum(len(r['auto']) for r in with_auto)
        n_max = sum(a['hit_max'] for r in with_auto for a in r['auto'])
        t_auto = [np.median([a['time'] for a in r['auto']]) for r in with_auto]
        t_ref = [r['ref_time'] for r in with_auto]
        print('  Auto-stop runs')
        print('    Time per run: auto-stop {} s vs {}-sweep chain {} s'.format(
            _mm(t_auto, '.2f'), r0['n_sweeps'], _mm(t_ref, '.2f')))
        print('    Burn-in end sweep             {:>20}'.format(_mm(burns, '.0f')))
        print('    Stop sweep                    {:>20}   ({}/{} runs hit max_sweeps)'.format(
            _mm(stops, '.0f'), n_max, n_runs))
        print('    Runs stopping before ref. R-hat < {}: {}/{}'.format(RHAT_THR, n_early, n_runs))
        ar = np.array([r['auto_rhat_max'] for r in with_auto])
        print('    Max split R-hat across auto runs {:>16}   {}/{} cells < {}  ({} undefined)'.format(
            _mm(ar), int(np.sum(ar < RHAT_THR)), len(with_auto), RHAT_THR,
            int(np.sum(np.isnan(ar)))))
        print('    Agreement, between auto runs vs with truth: events {} vs {}   '
              'prob trace corr {} vs {}'.format(
                  _mm([r['event_agree_auto'] for r in with_auto]),
                  _mm([np.nanmedian([a['event_vs_truth'] for a in r['auto']]) for r in with_auto]),
                  _mm([r['auto_auto_probcorr'] for r in with_auto]),
                  _mm([np.nanmedian([a['probcorr_vs_truth'] for a in r['auto']])
                       for r in with_auto])))
        print('    R-hat across auto runs (ns / Am / loglik)   {} / {} / {}'.format(
            *[_mm([r['auto_rhat'][k] for r in with_auto]) for k in ('ns', 'Am', 'loglik')]))
        print('    Mean spike count, auto vs best ref chain  {} vs {}'.format(
            _mm([np.mean([a['ns_mean'] for a in r['auto']]) for r in with_auto], '.1f'),
            _mm([r['ref_chain_ns'][r['ref_best']] for r in with_auto], '.1f')))
        d_lp = [np.mean([a['logpost_mean'] for a in r['auto']])
                - r['ref_chain_logpost'][r['ref_best']] for r in with_auto]
        print('    Log-posterior, auto minus best ref chain  {}'.format(_mm(d_lp, '.1f')))
        labs = [r['ref_best_label'] for r in with_auto]
        print('    Best ref chain start: {}'.format(
            ', '.join('{} {}'.format(l, labs.count(l)) for l in sorted(set(labs)))))

        print('  Accuracy vs ground truth, end of run (median over chains/runs per cell)')
        print('    {:<22} {:>18} {:>18} {:>18}'.format(
            '', 'F_beta window', 'F_beta strict', 'CosMIC'))
        rows = [
            ('default-start chains', lambda r, m: r['ref_default_score'][m]),
            ('best ref chain', lambda r, m: r['ref_best_score'][m]),
            ('mean over ref chains', lambda r, m: np.mean([s[m] for s in r['ref_chain_score']])),
            ('auto-stop', lambda r, m: np.median([a['score'][m] for a in r['auto']])),
        ]
        for name, fn in rows:
            print('    {:<22} {:>18} {:>18} {:>18}'.format(
                name, *[_mm([fn(r, m) for r in with_auto])
                        for m in ('fbeta', 'fbeta_strict', 'cosmic')]))
        d = [np.median([a['score']['fbeta'] for a in r['auto']]) - r['ref_default_score']['fbeta']
             for r in with_auto]
        print('    F_beta window, auto minus default-start chains  {}'.format(_mm(d)))

        print('  Output agreement (CosMIC between spike trains / prob trace corr)')
        print('    auto vs best ref     {:>18} / {:>18}'.format(
            _mm([np.nanmean([a['vs_best_cosmic'] for a in r['auto']]) for r in with_auto]),
            _mm([np.nanmean([a['vs_best_probcorr'] for a in r['auto']]) for r in with_auto])))
        print('    auto vs ref chains   {:>18} / {:>18}'.format(
            _mm([np.nanmean([a['vs_chains_cosmic'] for a in r['auto']]) for r in with_auto]),
            _mm([np.nanmean([a['vs_chains_probcorr'] for a in r['auto']]) for r in with_auto])))
        print('    ref vs ref chain     {:>18} / {:>18}'.format(
            _mm([r['ref_ref_cosmic'] for r in with_auto]),
            _mm([r['ref_ref_probcorr'] for r in with_auto])))
        print('    auto vs auto         {:>18} / {:>18}'.format(
            _mm([r['auto_auto_cosmic'] for r in with_auto]),
            _mm([r['auto_auto_probcorr'] for r in with_auto])))

        print('  Per-frame spike probability, auto-stop vs extended and reference chains')
        _print_frame_rhat('auto-stop runs', [r['frame_rhat']['auto'] for r in with_auto])
        _print_frame_rhat('extended runs', [r['frame_rhat']['ext'] for r in with_auto])
        ext_runs = [a for r in with_auto for a in r['auto'] if 'vs_ext' in a]
        print('    Extended runs: {}, {} whose first stop_idx sweeps differ from auto-stop run, '
              '{} with different burn-in end'.format(
                  len(ext_runs), sum(not a['ext_prefix_match'] for a in ext_runs),
                  sum(a['ext_B_final'] != a['B_final'] for a in ext_runs)))
        cols = [('mae', '.4f'), ('mae_all', '.4f'), ('max_abs', '.3f'),
                ('spearman', '.3f'), ('pearson', '.3f')]
        print('    {:<30}'.format('') + ''.join('{:>20}'.format(c) for c in
              ('MAE', 'MAE all frames', 'max |diff|', 'Spearman', 'Pearson')))
        rows = [
            ('auto vs own extension',     lambda r, m: _auto_median(r, 'vs_ext', m)),
            ('auto vs next window (MC)',  lambda r, m: _auto_median(r, 'vs_next', m)),
            ('auto vs pooled ref chains', lambda r, m: _auto_median(r, 'vs_ref_frame', m)),
            ('extension vs pooled ref',   lambda r, m: _auto_median(r, 'ext_vs_ref', m)),
            ('ref vs ref, default starts', lambda r, m: r['ref_ref_frame'][m]),
            ('extension vs extension',    lambda r, m: r['ext_ext_frame'][m]),
        ]
        for name, fn in rows:
            print('    {:<30}'.format(name) + ''.join(
                '{:>20}'.format(_mm([fn(r, m) for r in with_auto], f)) for m, f in cols))

    pert_path = os.path.join(data_dir, 'perturb.npz')
    if os.path.exists(pert_path):
        pert = np.load(pert_path)
        print('\n|Timing error| per cell from shifted starts (median over {} cells, ms):'.format(
            pert['omsi'].shape[1]))
        frame_ms = 1000.0 / float(pert['fs'][0])
        for m in ('omsi', 'caiman'):
            if m not in pert.files:
                continue
            print('  {}'.format(PERTURB_METHOD_NAMES[m]))
            for k, sh in enumerate(pert['shifts']):
                med = np.nanmedian(np.abs(pert[m][k]), axis=0)
                print('    start {:+5.0f} ms: at start {:+6.1f}, after 50 sweeps {:+6.1f}, '
                      'final {:+6.1f}  (IQR at final {:.1f} ms)'.format(
                          sh * frame_ms, med[0], med[min(len(med) - 1, np.searchsorted(
                              pert['sweep_idx'], 50) + 1)], med[-1],
                          np.subtract(*np.nanpercentile(np.abs(pert[m][k][:, -1]), [75, 25]))))


def main():
    parser = argparse.ArgumentParser(
        description='OMSI auto-stop rule vs conventional MCMC convergence diagnostics')
    parser.add_argument('--mode', required=True,
                        choices=['test', 'perturb', 'plot', 'plot-frames', 'print'])
    parser.add_argument('--data-dir', default=_DEFAULT_DATA_DIR,
                        help='Directory for reading/writing result files')
    parser.add_argument('--n-cells', type=int, default=16, help='Synthetic cells per condition')
    parser.add_argument('--duration', type=float, default=120., help='Synthetic duration (s)')
    parser.add_argument('--n-chains', type=int, default=10, help='Reference chains per cell')
    parser.add_argument('--n-sweeps', type=int, default=10000, help='Reference chain length')
    parser.add_argument('--n-auto', type=int, default=10, help='Auto-stop runs per cell')
    parser.add_argument('--n-extend', type=int, default=None,
                        help='Auto-stop runs re-run past their stop point (default: all)')
    parser.add_argument('--extend-sweeps', type=int, default=EXTEND_SWEEPS,
                        help='Total sweeps of each extended run')
    parser.add_argument('--warmup-frac', type=float, default=0.5,
                        help='Fraction of reference chain discarded as warmup')
    parser.add_argument('--n-allen', type=int, default=16,
                        help='Allen cells in total (split slow/fast); 0 to skip')
    parser.add_argument('--allen-h5', default=_DEFAULT_ALLEN_H5,
                        help='Aggregated Allen HDF5 file from allen_ground_truth.py')
    parser.add_argument('--workers', type=int, default=None, help='Worker processes')
    parser.add_argument('--seed', type=int, default=0, help='Base seed')
    parser.add_argument('--overwrite', action='store_true', help='Rerun cells with saved results')
    parser.add_argument('--pilot', action='store_true',
                        help='Small run into data-dir/pilot: 3 cells/condition, '
                             '1500 sweeps, 2 Allen cells')
    parser.add_argument('--perturb-cells', type=int, default=PERTURB_CELLS,
                        help='Non-bursty cells in the shifted-start test (perturb)')
    parser.add_argument('--perturb-sweeps', type=int, default=PERTURB_SWEEPS,
                        help='Sweeps per chain in the shifted-start test (perturb)')
    parser.add_argument('--no-matlab', action='store_true',
                        help='Skip CaImAn in the shifted-start test (perturb)')
    parser.add_argument('--examples', default=None,
                        help='Example cells, comma-separated group:idx')
    parser.add_argument('--frame-examples', default=FRAME_EXAMPLES,
                        help='Example cells for plot-frames, comma-separated group:idx; '
                             'idx "typical" picks cell nearest group median R-hat')
    args = parser.parse_args()

    data_dir = os.path.join(args.data_dir, 'pilot') if args.pilot else args.data_dir

    if args.mode == 'test':
        kw = dict(n_cells=args.n_cells, duration=args.duration, n_chains=args.n_chains,
                  n_sweeps=args.n_sweeps, n_auto=args.n_auto, n_allen=args.n_allen,
                  n_extend=args.n_extend, extend_sweeps=args.extend_sweeps)
        if args.pilot:
            kw.update(n_cells=3, n_sweeps=1500, n_auto=2, n_allen=2, extend_sweeps=3000)
        run_test(data_dir=data_dir, warmup_frac=args.warmup_frac,
                 allen_h5=args.allen_h5, workers=args.workers, seed=args.seed,
                 overwrite=args.overwrite, **kw)
    elif args.mode == 'perturb':
        run_perturb(data_dir=data_dir, n_cells=args.perturb_cells, duration=args.duration,
                    n_sweeps=args.perturb_sweeps, workers=args.workers, seed=args.seed,
                    run_matlab=not args.no_matlab)
    elif args.mode == 'print':
        print_stats(data_dir=data_dir)
    elif args.mode == 'plot-frames':
        plot_frame_figure(data_dir=data_dir, examples=args.frame_examples)
    else:
        plot_figure(data_dir=data_dir, examples=args.examples)


if __name__ == '__main__':
    with no_power_throttling(verbose=True):
        main()
