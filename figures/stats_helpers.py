# -*- coding: utf-8 -*-
"""
figures/stats_helpers.py

Significance tests shared by the figure scripts.

DMM, September 2026
"""

import warnings

import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu


def _stars(p):
    if not np.isfinite(p):
        return ''
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'n.s.'


def signed_rank(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(x) != len(y):
        raise ValueError('signed_rank needs paired samples of equal length '
                         '({} vs {}).'.format(len(x), len(y)))
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    out = {'test': 'signed-rank', 'n': int(len(x)), 'stat': np.nan, 'p': np.nan,
           'med_x': np.nan, 'med_y': np.nan, 'med_diff': np.nan}
    if len(x) == 0:
        return out
    out['med_x'], out['med_y'] = float(np.median(x)), float(np.median(y))
    out['med_diff'] = float(np.median(x - y))
    if len(x) < 2 or np.all(x == y):
        return out
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        res = wilcoxon(x, y, zero_method='wilcox', alternative='two-sided')
    out['stat'], out['p'] = float(res.statistic), float(res.pvalue)
    return out


def rank_sum(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    out = {'test': 'rank-sum', 'n': '{}/{}'.format(len(x), len(y)), 'stat': np.nan,
           'p': np.nan, 'med_x': np.nan, 'med_y': np.nan, 'med_diff': np.nan}
    if len(x) == 0 or len(y) == 0:
        return out
    out['med_x'], out['med_y'] = float(np.median(x)), float(np.median(y))
    out['med_diff'] = out['med_x'] - out['med_y']
    res = mannwhitneyu(x, y, alternative='two-sided')
    out['stat'], out['p'] = float(res.statistic), float(res.pvalue)
    return out


def holm(pvals):
    # Holm-Bonferroni step-down adjustment. Controls the family-wise error rate
    # under any dependence between tests. NaN p-values are skipped and do not
    # count toward the family size.
    p = np.asarray(pvals, dtype=float).ravel()
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind='stable')]
    out[order] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    return out


def adjust(results):
    # Sets 'p_adj' (Holm) on each result dict in place, treating the list as one family.
    for res, pa in zip(results, holm([r['p'] for r in results])):
        res['p_adj'] = float(pa)
    return results


def fmt_test(res):
    if not np.isfinite(res['p']):
        return 'p=n/a'
    if 'p_adj' not in res:
        raise KeyError('fmt_test needs a Holm-adjusted p; run adjust() on the family first.')
    return 'p_holm={:.2e} {}'.format(res['p_adj'], _stars(res['p_adj']))


_ROW_FMT = '  {:<34} {:<32} {:>7} {:>10} {:>10} {:>10} {:>11} {:>10} {:>20}'

# Rows of the table being printed, held until print_test_footer() so the
# Holm adjustment can see the whole family.
_pending = []


def print_test_header(label='Comparison'):
    if _pending:
        print_test_footer()
    header = _ROW_FMT.format(label, 'Pair', 'n', 'med A', 'med B',
                             'med A-B', 'stat', 'p raw', 'p Holm')
    print(header)
    print('  ' + '-' * (len(header) - 2))


def print_test_row(label, name_a, name_b, res):
    _pending.append((label, name_a, name_b, res))


def print_test_footer():
    # Prints the buffered rows with p-values Holm-adjusted across this table.
    def _f(v):
        return 'n/a' if not np.isfinite(v) else '{:.4g}'.format(v)
    rows = list(_pending)
    _pending.clear()
    adjust([r[3] for r in rows])
    for label, name_a, name_b, res in rows:
        raw = 'n/a' if not np.isfinite(res['p']) else '{:.2e}'.format(res['p'])
        print(_ROW_FMT.format(label, '{} vs {}'.format(name_a, name_b), str(res['n']),
                              _f(res['med_x']), _f(res['med_y']), _f(res['med_diff']),
                              _f(res['stat']), raw, fmt_test(res)))
    m = sum(np.isfinite(r[3]['p']) for r in rows)
    print('  Holm-Bonferroni correction across the {} test{} in this table; '
          'stars use the corrected p.'.format(m, '' if m == 1 else 's'))
