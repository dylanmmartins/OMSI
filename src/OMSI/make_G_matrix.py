# -*- coding: utf-8 -*-
"""
DMM, Feb 2026
"""

import numpy as np
import scipy.sparse as sps


def make_G_matrix(T, g, segment_lengths=None):
    """(T, T) csr. row t: c[t] - g1*c[t-1] - g2*c[t-2] = s[t].
    segment_lengths -> no AR coupling across segments
    """

    g = np.atleast_1d(g).flatten()

    if len(g) == 1 and g[0] < 0:
        g = np.array([0.0])

    p = len(g)

    offsets = np.arange(-p, 1)
    vals = np.append(-np.flip(g), 1.0)

    G = sps.diags(vals, offsets, shape=(T, T), format='lil')

    if segment_lengths is not None:
        # cut coupling across segment boundaries
        segment_lengths = np.atleast_1d(segment_lengths).flatten()
        sl = np.concatenate(([0], np.cumsum(segment_lengths)))

        for i in range(len(sl) - 1):

            row_idx = int(sl[i])
            col_idx = int(sl[i+1] - 1)

            if row_idx < T and col_idx < T:
                G[row_idx, col_idx] = 0.0

    return G.tocsr()
