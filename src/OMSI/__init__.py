# -*- coding: utf-8 -*-
"""
OMSI -- Optimized MCMC Spike Inference

Continuous-time MCMC for pulling spike times out of calcium dF/F traces.

From suite2p or CaImAn output:

    import OMSI
    results = OMSI.deconv_from_suite2p('/path/to/suite2p/output')
    results = OMSI.deconv_from_caiman('/path/to/caiman/results')

From numpy arrays, either raw F + neuropil or dF/F you already computed:

    results = OMSI.deconv_from_array(f=F, fneu=Fneu, hz=30.0, outdir='/path/to/save')
    results = OMSI.deconv_from_array(dff=dFF, hz=30.0)

From the command line:

    python -m OMSI.deconv --suite2p -dir /data/session -hz 30
    python -m OMSI.deconv --caiman  -dir /data/session -hz 30 --mat
    python -m OMSI.deconv --array   -dir /data/session -hz 30

    -dir DIR        data directory (required)
    -hz HZ          frame rate
    --outdir DIR    where to save (default: input dir)
    --mat           also save a .mat
    --f-corr 0.7    neuropil coefficient (suite2p only)
    --plane 0 1     which planes (suite2p only)
    --all-rois      include non-cell ROIs (suite2p only)

You get back a dict:

    Ca_trace    (n_cells, n_frames)  reconstructed calcium
    prob_trace  (n_cells, n_frames)  per-frame spike probability
    spikes      (n_cells,) object    spike times in seconds
    spike_train (n_cells, n_frames)  binary spike train

Pass `outdir` and it all gets saved to spike_inference.npz, plus n_spikes,
dFF, and hz. `save_mat=True` writes a .mat too.

DMM, Feb 2026
"""

__version__ = '1.1.0'

__all__ = [

    'deconv_from_suite2p',
    'deconv_from_caiman',
    'deconv_from_array',
    'deconv',

    'detect_spikes_from_probs',

    'spikes_to_calcium',
    'compute_accuracy_strict',
    'compute_cosmic',
    'compute_kurtosis',
]

from .deconv import (
    deconv_from_suite2p,
    deconv_from_caiman,
    deconv_from_array,
    deconv
)

from .helpers import (
    compute_accuracy_strict,
    compute_cosmic,
    compute_kurtosis,
    spikes_to_calcium,
    detect_spikes_from_probs,
)
