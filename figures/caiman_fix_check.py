# -*- coding: utf-8 -*-
"""
figures/caiman_fix_check.py

DMM, December 2026
"""

import argparse
import os
import time

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

import OMSI
from OMSI.helpers import compute_accuracy_window, compute_cosmic
import intro
from run_pnev_MCMC import run_matlab_pnevMCMC
from stats_helpers import (signed_rank, adjust, print_test_header, print_test_row,
                           print_test_footer)
from OMSI._win_perf import no_power_throttling

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_SOURCE   = os.path.join(_HERE, 'data', 'fig1', 'fixed_benchmark_MATLAB.npz')
_DEFAULT_DATA_DIR = os.path.join(_HERE, 'data', 'caiman_fix')

mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['font.size'] = 7

BETA      = 0.5
N_SWEEPS  = 500
N_WORKERS = 0
SEED_BASE = 1

ARMS = {
    'released': {},
    'fixed':    {'fix_rise_bug': True},
}
LABELS = {'released': 'CaImAn (released)', 'fixed': 'CaImAn (rise-time fix)'}
COLORS = {'released': '#DD8452', 'fixed': 'tab:grey'}


def _npz_path(data_dir, arm):
    return os.path.join(data_dir, 'caiman_{}.npz'.format(arm))


def _fbeta(precision, recall):
    p = np.asarray(precision, dtype=float)
    r = np.asarray(recall, dtype=float)
    b2 = BETA ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        f = (1 + b2) * p * r / (b2 * p + r)
    f[(p == 0) & (r == 0)] = 0.0
    return f


def run_test(source=_DEFAULT_SOURCE, data_dir=_DEFAULT_DATA_DIR, arms=('fixed',),
             n_workers=N_WORKERS):

    os.makedirs(data_dir, exist_ok=True)
    src = np.load(source, allow_pickle=True)
    noisy = np.asarray(src['noisy_traces'], dtype=np.float64)
    true_spikes = list(src['true_spikes'])
    fs, tau = float(src['f']), float(src['tau'])
    n_cells = noisy.shape[0]
    sim_snr = np.asarray(src['sim_snr'], dtype=float) if 'sim_snr' in src.files \
        else np.full(n_cells, np.nan)
    seeds = SEED_BASE + np.arange(n_cells)
    print('Loaded {} cells x {} frames at {:g} Hz from {}.'.format(
        n_cells, noisy.shape[1], fs, source))

    for arm in arms:
        print('\nRunning CaImAn, {} ({} sweeps, {} parfor workers, kwargs={})...'.format(
            arm, N_SWEEPS, n_workers, ARMS[arm]))
        t0 = time.time()
        spikes, _, _, _, timing = run_matlab_pnevMCMC(
            noisy, fs=fs, tau=tau, n_sweeps=N_SWEEPS, true_spikes=true_spikes,
            work_dir=os.path.join(data_dir, 'work_{}'.format(arm)),
            seeds=seeds, n_workers=n_workers, return_timing=True, **ARMS[arm])
        wall_time = time.time() - t0
        if all(len(s) == 0 for s in spikes):
            raise RuntimeError('CaImAn returned no spikes for any cell ({}); see the '
                               'MATLAB output above.'.format(arm))
        prec, rec, f1 = OMSI.compute_accuracy_strict(true_spikes, spikes)
        out = _npz_path(data_dir, arm)
        np.savez(out,
                 arm=arm, kwargs=repr(ARMS[arm]), source=source,
                 spikes=np.array(spikes, dtype=object),
                 true_spikes=np.array(true_spikes, dtype=object),
                 sim_snr=sim_snr, f=fs, tau=tau, n_sweeps=N_SWEEPS, seeds=seeds,
                 n_workers=timing['n_workers'], loop_time=timing['loop_time'],
                 wall_time=wall_time,
                 cell_times=timing['cell_times'],
                 precision=prec, recall=rec, F1=f1)
        print('  loop {:.1f}s, median F_beta {:.3f}. Saved {}.'.format(
            timing['loop_time'], np.nanmedian(_fbeta(prec, rec)), out))


def _load(data_dir):
    res = {}
    for arm in ARMS:
        path = _npz_path(data_dir, arm)
        if not os.path.exists(path):
            raise FileNotFoundError('{} not found -- run --mode test first.'.format(path))
        res[arm] = np.load(path, allow_pickle=True)
    a, b = res['released'], res['fixed']
    if not np.array_equal(a['seeds'], b['seeds']) or int(a['n_sweeps']) != int(b['n_sweeps']) \
            or str(a['source']) != str(b['source']):
        print('Warning: released and fixed runs used different seeds, sweeps or data.')
    return res


def _metrics(r):
    p = np.asarray(r['precision'], dtype=float)
    rc = np.asarray(r['recall'], dtype=float)
    return {'Precision': p, 'Recall': rc, r'$F_\beta$': _fbeta(p, rc)}


def _p_text(p):
    if not np.isfinite(p):
        return 'p = n/a'
    return 'p = {:.2g}'.format(p) if p >= 0.001 else 'p < 0.001'


def _tests(m_rel, m_fix, t_rel, t_fix):
    # Same family as print_stats, Holm-adjusted together, so the p-values on
    # the figure match the printed table.
    tests = {k: signed_rank(m_fix[k], m_rel[k]) for k in m_rel}
    tests['time'] = signed_rank(t_fix, t_rel)
    adjust(list(tests.values()))
    return tests


def _fig1_scores(fixed, fig1_dir):
    paths = {k: os.path.join(fig1_dir, intro._NPZ_NAMES[k])
             for k in ('OMSI', 'MATLAB', 'OASIS', 'CASCADE_GPU')}
    for name, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError('{} results not found at {} -- run intro.py --mode test '
                                    'first.'.format(name, path))
    loaded = {k: np.load(p, allow_pickle=True) for k, p in paths.items()}
    true_spikes = list(loaded['OMSI']['true_spikes'])
    fs = float(loaded['OMSI']['f'])
    if len(true_spikes) != len(fixed['true_spikes']) or float(fixed['f']) != fs:
        print('Warning: the fixed CaImAn run and the Fig 1 results are on different data.')

    strict = intro.USE_STRICT_ACCURACY
    rows = []
    for key, prefix, label, time_key in [('OMSI', 'optim', 'OMSI', 'optim_time'),
                                         ('MATLAB', 'tradmat', 'CaImAn', 'tradmat_time'),
                                         (None, None, 'CaImAn\n(rise-time fix)', None),
                                         ('OASIS', 'oasis', 'OASIS', 'oasis_time'),
                                         ('CASCADE_GPU', 'cascade', 'CASCADE', 'cascade_time')]:
        if key is None:
            spikes = list(fixed['spikes'])
            if strict:
                prec, rec = fixed['precision'], fixed['recall']
            else:
                prec, rec, _ = compute_accuracy_window(true_spikes, spikes)
            t = float(fixed['wall_time']) if 'wall_time' in fixed.files \
                else float(fixed['loop_time'])
            n_w = int(fixed['n_workers'])
            if n_w > 1:
                label += '\n({} workers)'.format(n_w)
            color = COLORS['fixed']
        else:
            res = loaded[key] if strict else intro._with_window_metrics(
                loaded[key], prefix, true_spikes)
            sfx = '' if strict else '_window'
            prec, rec = res['{}_precision{}'.format(prefix, sfx)], \
                res['{}_recall{}'.format(prefix, sfx)]
            spikes = list(res['{}_spikes'.format(prefix)])
            t = float(res[time_key])
            color = intro.COLORS[key]
        rows.append({'label': label, 'color': color,
                     'fbeta': intro._fbeta(np.asarray(prec, float), np.asarray(rec, float)),
                     'cosmic': np.asarray(compute_cosmic(true_spikes, spikes, fs), float),
                     'time': t})
    return rows


def _violin(ax, arrays, colors):
    arrays = [a[np.isfinite(a)] for a in arrays]
    parts = ax.violinplot(arrays, positions=range(len(arrays)), showmedians=True, widths=0.65)
    for body, c in zip(parts['bodies'], colors):
        body.set_facecolor(c)
        body.set_alpha(0.75)
    for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
        parts[partname].set_color('k')
        parts[partname].set_linewidth(0.8)


def plot_figure(data_dir=_DEFAULT_DATA_DIR, fig1_dir=os.path.dirname(_DEFAULT_SOURCE)):
    res = _load(data_dir)
    m_rel, m_fix = _metrics(res['released']), _metrics(res['fixed'])
    snr = np.asarray(res['released']['sim_snr'], dtype=float)
    t_rel = np.asarray(res['released']['cell_times'], dtype=float)
    t_fix = np.asarray(res['fixed']['cell_times'], dtype=float)
    fb = r'$F_\beta$'
    tests = _tests(m_rel, m_fix, t_rel, t_fix)

    fig, axs2 = plt.subplots(2, 3, figsize=(7.0, 5.2),
                             gridspec_kw={'wspace': 0.55, 'hspace': 0.55})
    axs = axs2[0]

    ax = axs[0]
    finite = np.isfinite(snr) & (snr > 0)
    sc = ax.scatter(m_rel[fb], m_fix[fb], s=4, lw=0, alpha=0.7,
                    c=np.log10(snr) if finite.all() else 'k', cmap='viridis')
    ax.plot([0, 1], [0, 1], color='0.5', lw=0.6, ls='--', zorder=0)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect('equal')
    ax.set_xlabel(r'{} (released)'.format(fb))
    ax.set_ylabel(r'{} (rise-time fix)'.format(fb))
    st = tests[fb]
    if finite.all():
        cax = ax.inset_axes([0.62, 0.08, 0.32, 0.04])
        cb = fig.colorbar(sc, cax=cax, orientation='horizontal')
        ticks = [t for t in (3, 30, 300) if snr.min() <= t <= snr.max()]
        cb.set_ticks(np.log10(ticks))
        cb.set_ticklabels([str(t) for t in ticks])
        cb.set_label('SNR', labelpad=1, fontsize=6)
        cb.ax.tick_params(labelsize=5, length=2, pad=1)

    ax = axs[1]
    names = list(m_rel)
    diffs = [m_fix[k] - m_rel[k] for k in names]
    diffs = [d[np.isfinite(d)] for d in diffs]
    parts = ax.violinplot(diffs, positions=range(len(names)), widths=0.8,
                          showextrema=False, showmedians=False)
    for body in parts['bodies']:
        body.set_facecolor(COLORS['fixed'])
        body.set_edgecolor('none')
        body.set_alpha(0.35)
    for i, d in enumerate(diffs):
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color='k', lw=1.5, solid_capstyle='butt')
        ax.plot(i, med, 'o', color='w', mec='k', ms=3, mew=0.6)
    ax.axhline(0, color='0.5', lw=0.6, ls='--', zorder=0)
    lim = max(0.05, np.nanpercentile(np.abs(np.concatenate(diffs)), 99) * 1.15)
    ax.set_ylim(-lim, lim)

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel('Fixed $-$ released (per cell)')

    ax = axs[2]
    ok = np.isfinite(t_rel) & np.isfinite(t_fix) & (t_rel > 0) & (t_fix > 0)
    ax.scatter(t_rel[ok], t_fix[ok], s=4, lw=0, alpha=0.6, color=COLORS['fixed'])
    lo = 0.8 * min(t_rel[ok].min(), t_fix[ok].min())
    hi = 1.25 * max(t_rel[ok].max(), t_fix[ok].max())
    ax.plot([lo, hi], [lo, hi], color='0.5', lw=0.6, ls='--', zorder=0)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
        axis.set_minor_formatter(mpl.ticker.FuncFormatter(
            lambda v, _: '{:g}'.format(v) if '{:g}'.format(v)[0] in '25' else ''))
    ax.tick_params(which='minor', labelsize=6)
    ax.set_xlabel('Time/cell, released (s)')
    ax.set_ylabel('Time/cell, rise-time fix (s)')
    ratio = np.median(t_fix[ok] / t_rel[ok])
    st_t = tests['time']

    rows = _fig1_scores(res['fixed'], fig1_dir)
    pos = np.arange(len(rows))
    labels = [r['label'] for r in rows]
    colors = [r['color'] for r in rows]
    for ax, key, ylabel in [(axs2[1, 0], 'fbeta', r'$F_\beta$ score'),
                            (axs2[1, 1], 'cosmic', 'CosMIC score')]:
        _violin(ax, [r[key] for r in rows], colors)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.1)
    ax = axs2[1, 2]
    ax.bar(pos, [r['time'] / 60.0 for r in rows], color=colors, width=0.65)
    ax.set_yscale('log')
    ax.set_ylabel('Total time (min)')
    for ax in axs2[1]:
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, fontsize=6, rotation=90)
        ax.set_xlim(-0.6, len(rows) - 0.4)

    print('\n{:<28} {:>10} {:>10} {:>12}'.format('Method (Fig 1 data)', 'F_beta', 'CosMIC',
                                                 'Total (min)'))
    for r in rows:
        print('{:<28} {:>10.3f} {:>10.3f} {:>12.2f}'.format(
            r['label'].replace('\n', ' '), np.nanmedian(r['fbeta']),
            np.nanmedian(r['cosmic']), r['time'] / 60.0))

    for ext in ('png', 'svg'):
        out = os.path.join(data_dir, 'caiman_fix_check.{}'.format(ext))
        fig.savefig(out, bbox_inches='tight', dpi=300)
        print('Saved to {}.'.format(out))
    plt.close(fig)


def print_stats(data_dir=_DEFAULT_DATA_DIR):
    res = _load(data_dir)
    m_rel, m_fix = _metrics(res['released']), _metrics(res['fixed'])

    print('\n' + '=' * 78)
    print('CAIMAN RISE-TIME FIX vs RELEASED')
    print('=' * 78)
    for arm in ARMS:
        r = res[arm]
        print('  {:<9} kwargs={}  sweeps={}  workers={}  loop={:.1f} min'.format(
            arm, str(r['kwargs']), int(r['n_sweeps']), int(r['n_workers']),
            float(r['loop_time']) / 60))

    print('\n{:<12}  {:>18}  {:>18}'.format('Metric', 'Released (med)', 'Fixed (med)'))
    print('-' * 52)
    for k in m_rel:
        print('{:<12}  {:>18.3f}  {:>18.3f}'.format(
            k.replace('$', '').replace('\\', ''), np.nanmedian(m_rel[k]), np.nanmedian(m_fix[k])))
    t_rel = np.asarray(res['released']['cell_times'], dtype=float)
    t_fix = np.asarray(res['fixed']['cell_times'], dtype=float)
    print('{:<12}  {:>18.2f}  {:>18.2f}'.format('Time/cell s', np.nanmedian(t_rel), np.nanmedian(t_fix)))

    print()
    print_test_header('Fixed vs released (paired cells)')
    for k in m_rel:
        print_test_row(k.replace('$', '').replace('\\', ''), 'fixed', 'released',
                       signed_rank(m_fix[k], m_rel[k]))
    print_test_row('Time/cell', 'fixed', 'released', signed_rank(t_fix, t_rel))
    print_test_footer()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Supplemental: CaImAn MCMC with the rise-time fix vs the released code')
    parser.add_argument('--mode', required=True, choices=['test', 'plot', 'print'])
    parser.add_argument('--data-dir', default=_DEFAULT_DATA_DIR)
    parser.add_argument('--source', default=_DEFAULT_SOURCE,
                        help='intro.py results file holding the simulated population')
    parser.add_argument('--fig1-dir', default=None,
                        help='Folder with intro.py\'s Fig 1 results (default: the folder '
                             'holding --source)')
    parser.add_argument('--workers', type=int, default=N_WORKERS)
    args = parser.parse_args()

    if args.mode == 'test':
        with no_power_throttling(verbose=True):
            run_test(source=args.source, data_dir=args.data_dir, arms=('fixed',),
                     n_workers=args.workers)
    elif args.mode == 'plot':
        plot_figure(data_dir=args.data_dir,
                    fig1_dir=args.fig1_dir or os.path.dirname(os.path.abspath(args.source)))
    else:
        print_stats(data_dir=args.data_dir)
