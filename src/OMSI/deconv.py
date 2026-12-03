# -*- coding: utf-8 -*-
"""
entry points + ray dispatch.

DMM, Feb 2026
"""


import argparse
import glob
import logging
import os
import sys
import textwrap
import h5py
import numpy as np
import ray
from tqdm import tqdm
from scipy.signal import find_peaks
import time
from scipy.ndimage import gaussian_filter1d
import numba

from . import helpers
from ._win_perf import no_power_throttling
from .sampler import cont_ca_sampler
from .make_mean_sample import make_mean_sample


@numba.jit(nopython=True, cache=True)
def _compute_otsu_threshold(data):
    """otsu threshold, noise vs spike peaks"""

    n_orig = len(data)
    sorted_data = np.zeros(n_orig + 1, dtype=data.dtype)
    sorted_data[:n_orig] = data

    sorted_data.sort()
    n = len(sorted_data)

    cum_sum = np.cumsum(sorted_data)
    total_sum = cum_sum[-1]

    max_var = -1.0
    best_idx = 0

    for i in range(n - 1):
        w0 = (i + 1) / n
        w1 = 1.0 - w0

        mu0 = cum_sum[i] / (i + 1)
        mu1 = (total_sum - cum_sum[i]) / (n - (i + 1))

        var_between = w0 * w1 * (mu0 - mu1)**2

        if var_between > max_var:
            max_var = var_between
            best_idx = i

    threshold = (sorted_data[best_idx] + sorted_data[best_idx+1]) / 2.0

    return threshold


def prob_from_samples(ss, n_frames):
    """P(spike in frame) from samples (1-based times). bursts count once, not E[count]"""

    # 1-based: t = 101.7 -> frame 100
    prob_trace = np.zeros(n_frames, dtype=np.float32)
    for sp_times in ss:
        if len(sp_times) > 0:
            idx = np.floor(np.asarray(sp_times, dtype=np.float64) - 1.0).astype(int)
            idx = np.unique(np.clip(idx, 0, n_frames - 1))
            prob_trace[idx] += 1
    prob_trace /= max(1, len(ss))
    return prob_trace


def spikes_from_samples(ss, n_frames, fs, lag_s=0.0, spike_method='map'):
    """-> (prob_trace, spike times in s).

    spike_method: 'map' (default), 'last', else otsu peaks.
    lag_s default 0, kernel already models rise
    """

    # matlab convention, 1-based -> shift to 0-based frame clock
    ss = [np.asarray(sp, dtype=np.float64) - 1.0 for sp in ss]

    # already 0-based, add 1 back for prob_from_samples
    prob_trace = prob_from_samples([sp + 1.0 for sp in ss], n_frames)

    lag_frames = lag_s * fs

    if spike_method == 'last' and len(ss) > 0:
        # last sample, like caiman samples{end}. avoids MAP double-penalizing density
        sp_best    = np.asarray(ss[-1], dtype=np.float64)
        spikes_sec = np.clip(sp_best - lag_frames, 0, n_frames - 1) / fs

    elif spike_method == 'map' and len(ss) > 0:
        # MAP: sample most in line w/ consensus. use mean count, prob_trace undercounts bursts
        expected_n  = float(np.mean([len(sp) for sp in ss]))
        best_i      = 0
        best_score  = -np.inf
        for i, sp_times in enumerate(ss):
            idxs  = (np.clip(np.floor(sp_times).astype(int), 0, n_frames - 1)
                     if len(sp_times) > 0 else np.array([], dtype=int))
            score = (float(np.sum(prob_trace[idxs]))
                     - 0.5 * max(0.0, len(sp_times) - expected_n))
            if score > best_score:
                best_score = score
                best_i     = i

        sp_best    = np.asarray(ss[best_i], dtype=np.float64)
        spikes_sec = np.clip(sp_best - lag_frames, 0, n_frames - 1) / fs

    else:
        # fallback: smoothed prob + otsu peaks
        prob_smooth = gaussian_filter1d(prob_trace, sigma=max(1.5, 0.020 * fs))

        peaks, properties = find_peaks(prob_smooth, height=0)
        peak_heights = (properties['peak_heights']
                        if 'peak_heights' in properties else np.array([]))

        MIN_THRESH = 0.001
        if len(peak_heights) >= 2 and peak_heights.max() > 1e-6:
            otsu_thresh = _compute_otsu_threshold(peak_heights)
            noise_peaks = peak_heights[peak_heights < otsu_thresh]
            if len(noise_peaks) >= 2:
                prob_thresh = noise_peaks.mean() - 5.0 * noise_peaks.std()
            else:
                prob_thresh = otsu_thresh
            prob_thresh = max(MIN_THRESH, prob_thresh)
        else:
            prob_thresh = MIN_THRESH

        min_dist_frames = max(1, int(0.1 * fs))
        spikes_frames, _ = find_peaks(
            prob_smooth, height=prob_thresh, distance=min_dist_frames
        )
        spikes_sec = np.clip(spikes_frames - lag_frames, 0, n_frames - 1) / fs

    return prob_trace, spikes_sec


# max_calls=1: fresh worker per cell, no memory buildup
@ray.remote(max_calls=1)
def _process_cell(Y_cell, cell_idx, params, true_spikes_cell, fs, n_frames, lag_s=0.0):
    """one cell: sample, mean calcium, call spikes, score if ground truth given"""

    t0 = time.time()
    SAMPLES = cont_ca_sampler(Y_cell, params)
    time_taken = time.time() - t0

    final_tau = SAMPLES['g'][-1]
    sn_mad    = SAMPLES.get('sn_mad', 0.0)
    final_sg  = float(np.mean(np.sqrt(SAMPLES['sn2']))) if 'sn2' in SAMPLES else 0.0

    calcium = make_mean_sample(SAMPLES, Y_cell)

    ss = SAMPLES['ss']
    spike_method = params.get('spike_method', 'map') if params else 'map'
    prob_trace, spikes_sec = spikes_from_samples(
        ss, n_frames, fs, lag_s=lag_s, spike_method=spike_method)

    prec = rec = f1 = 0.0
    if true_spikes_cell is not None:
        p_arr, r_arr, f_arr = helpers.compute_accuracy_strict(
            [true_spikes_cell], [spikes_sec]
        )
        prec, rec, f1 = float(p_arr[0]), float(r_arr[0]), float(f_arr[0])

    return {
        'cell_idx':  cell_idx,
        'calcium':   calcium,
        'prob':      prob_trace,
        'spikes':    spikes_sec,
        'precision': prec,
        'recall':    rec,
        'F1':        f1,
        'final_tau': final_tau,
        'sn_mad':    sn_mad,
        'final_sg':  final_sg,
        'n_samples': len(ss),
        'time':      time_taken,
    }

_ray_num_cpus = None

def _init_ray(num_cpus):
    from OMSI._config import get_path
    ray_dir = get_path(
        key='ray_dir',
        prompt='Select a directory for Ray temporary files.\n'
               'A fast local drive (i.e., SSD) is recommended.',
    )

    # runtime_env only reaches workers, not raylet etc -- set here too or it logs errors
    os.environ.setdefault('GLOG_minloglevel', '3')
    os.environ.setdefault('RAY_enable_metrics_collection', '0')
    # ray C++ logs go through spdlog, not glog -- this is what hides the metrics agent warning
    os.environ.setdefault('RAY_BACKEND_LOG_LEVEL', 'fatal')

    ray.init(
        num_cpus=num_cpus,
        object_store_memory=2 * 1024**3,
        _temp_dir=ray_dir,
        ignore_reinit_error=False,
        include_dashboard=False,
        log_to_driver=False,
        logging_level=logging.FATAL,
        runtime_env={
            "env_vars": {
                # 1 thread per worker, ray parallelizes by process
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0",
                "RAY_enable_metrics_collection": "0",
                "RAY_BACKEND_LOG_LEVEL": "fatal",
                # quiet C++ glog
                "GLOG_minloglevel": "3",
            }
        },
        _system_config={'enable_metrics_collection': False},
        _metrics_export_port=0,
    )


@no_power_throttling()
def deconv(Y, params=None, true_spikes=None, benchmark=False, lag_s=None, num_cpus=None):
    """Y (n_cells, n_frames), one ray task per cell. params needs 'f' (Hz).

    lag_s default 0. num_cpus default all.
    -> Ca_trace, prob_trace, spikes, spike_train
    benchmark -> optim_* dict w/ F1/prec/rec (needs true_spikes)
    """

    global _ray_num_cpus

    if ray.is_initialized() and _ray_num_cpus != num_cpus:
        ray.shutdown()
        time.sleep(2)  # let the old ray release ports + memory

    if not ray.is_initialized():
        _ray_num_cpus = num_cpus
        _init_ray(num_cpus)

    Y = np.atleast_2d(Y)
    n_cells, n_frames = Y.shape

    fs = params['f'] if params and 'f' in params else 1.0

    if lag_s is None:
        lag_s = 0.0

    futures = []
    for i in range(n_cells):
        p_copy   = params.copy() if params else {}

        if isinstance(p_copy.get('init'), list):
            p_copy['init'] = p_copy['init'][i]

        if 'auto_stop' not in p_copy:
            p_copy['auto_stop'] = True

        ts_cell  = true_spikes[i] if true_spikes is not None else None
        futures.append(
            _process_cell.remote(Y[i].copy(), i, p_copy, ts_cell, fs, n_frames, lag_s)
        )

    results_list = []
    pending = futures

    del futures

    with tqdm(total=len(pending), desc="Processing with OMSI") as pbar:
        while pending:
            ready, pending = ray.wait(pending, num_returns=1)
            results_list.append(ray.get(ready[0]))
            pbar.update(1)

    results_list.sort(key=lambda r: r['cell_idx'])

    tradpy_calcium    = np.zeros((n_cells, n_frames), dtype=np.float32)
    tradpy_prob       = np.zeros((n_cells, n_frames), dtype=np.float32)
    tradpy_spikes     = []
    tradpy_F1         = np.zeros(n_cells)
    tradpy_precision  = np.zeros(n_cells)
    tradpy_recall     = np.zeros(n_cells)
    tradpy_nsamples   = np.zeros(n_cells, dtype=int)
    tradpy_times_per_cell = np.zeros(n_cells)

    for res in results_list:
        i = res['cell_idx']
        tradpy_calcium[i]   = res['calcium']
        tradpy_prob[i]      = res['prob']
        tradpy_spikes.append(res['spikes'])
        tradpy_F1[i]        = res['F1']
        tradpy_precision[i] = res['precision']
        tradpy_recall[i]    = res['recall']
        tradpy_nsamples[i]  = res['n_samples']
        tradpy_times_per_cell[i] = res['time']

    spikes_obj = np.empty(len(tradpy_spikes), dtype=object)
    for _i, _sp in enumerate(tradpy_spikes):
        spikes_obj[_i] = np.asarray(_sp, dtype=float)

    if benchmark is False:
        return {
            'Ca_trace': tradpy_calcium,
            'prob_trace': tradpy_prob,
            'spikes': spikes_obj,
            'spike_train': _spikes_to_train(spikes_obj, n_frames, fs)
        }
    elif benchmark is True:
        return {
            'optim_F1':        tradpy_F1        if true_spikes is not None else None,
            'optim_precision': tradpy_precision  if true_spikes is not None else None,
            'optim_recall':    tradpy_recall     if true_spikes is not None else None,
            'optim_calcium':   tradpy_calcium,
            'optim_prob':      tradpy_prob,
            'optim_spikes':    spikes_obj,
            'optim_nsamples':  tradpy_nsamples,
            'optim_times_per_cell': tradpy_times_per_cell,
        }


def _compute_dff(f, fneu=None, f_corr=0.7, baseline_pct=8):
    """dF/F: f - f_corr*fneu, pct baseline, |baseline| in denom"""

    f_corr_traces = f - f_corr * fneu if fneu is not None else f.copy()
    baseline = np.percentile(f_corr_traces, baseline_pct, axis=1, keepdims=True)

    # near-zero baseline -> 1
    baseline = np.where(np.abs(baseline) < 1.0, 1.0, baseline)

    return (f_corr_traces - baseline) / np.abs(baseline)


def _spikes_to_train(spike_times_list, n_frames, hz):
    """spike times (s) -> (n_cells, n_frames) uint8 train"""

    n_cells = len(spike_times_list)
    train = np.zeros((n_cells, n_frames), dtype=np.uint8)

    for i, sp in enumerate(spike_times_list):
        sp = np.asarray(sp, dtype=float)
        sp = sp[np.isfinite(sp)]
        if len(sp) == 0:
            continue
        frames = np.clip(np.round(sp * hz).astype(int), 0, n_frames - 1)
        np.add.at(train[i], frames, 1)

    return train


def _spikes_to_padded(spike_times_list):
    """spike times -> NaN-padded (n_cells, max_spikes)"""

    n_cells = len(spike_times_list)
    lengths = [len(np.asarray(sp)) for sp in spike_times_list]
    max_n   = max(lengths) if lengths else 0
    out = np.full((n_cells, max(max_n, 1)), np.nan, dtype=np.float64)

    for i, sp in enumerate(spike_times_list):
        sp = np.asarray(sp, dtype=np.float64)
        out[i, :len(sp)] = sp

    return out


def _save_results(results, dFF, hz, outdir, tag='', save_mat=False):
    """write spike_inference{tag}.npz (+ .mat). -> npz path

    saves dFF, Ca_trace, prob_trace, spike_train, spike_times (NaN-padded), n_spikes, hz
    """

    os.makedirs(outdir, exist_ok=True)

    n_cells, n_frames = results['Ca_trace'].shape
    spike_times_list  = list(results['spikes'])

    spike_times  = _spikes_to_padded(spike_times_list)
    n_spikes     = np.array([len(np.asarray(sp)) for sp in spike_times_list],
                            dtype=np.int32)

    save_dict = dict(
        dFF         = dFF.astype(np.float32),
        Ca_trace    = results['Ca_trace'].astype(np.float32),
        prob_trace  = results['prob_trace'].astype(np.float32),
        spike_train = results['spike_train'].astype(np.uint8),
        spike_times = spike_times,
        n_spikes    = n_spikes,
        hz          = np.float64(hz),
    )

    npz_path = os.path.join(outdir, 'spike_inference{}.npz'.format(tag))
    np.savez_compressed(npz_path, **save_dict)
    print('Results saved to {}.'.format(npz_path))

    if save_mat:
        import scipy.io
        spike_cell = np.empty((n_cells, 1), dtype=object)
        for i, sp in enumerate(spike_times_list):
            spike_cell[i, 0] = np.asarray(sp, dtype=np.float64).reshape(1, -1)

        mat_dict = {k: v for k, v in save_dict.items()
                    if k != 'spike_times'}
        mat_dict['spike_times'] = spike_cell

        mat_path = os.path.join(outdir, 'spike_inference{}.mat'.format(tag))
        scipy.io.savemat(mat_path, mat_dict)
        print('Results saved to {}.'.format(mat_path))

    return npz_path


def deconv_from_array(dff=None, f=None, fneu=None, hz=0, f_corr=0.7,
                      outdir=None, tag='', save_mat=False, params=None):
    """numpy entry. dff (n_cells, n_frames), or f (+ fneu) to compute it. hz required.
    outdir=None -> don't save. -> deconv output
    """

    if hz <= 0:
        raise ValueError('hz must be a positive frame rate in Hz.')

    if dff is None:
        if f is None:
            raise ValueError('Provide either dFF or f (raw fluorescence).')
        dff = _compute_dff(f, fneu=fneu, f_corr=f_corr)

    dff = np.atleast_2d(dff).astype(np.float32)
    run_params = dict(params) if params else {}
    run_params['f'] = float(hz)

    print('Running deconvolution on {} cells x {} frames at {} Hz...'.format(
        dff.shape[0], dff.shape[1], hz))
    results = deconv(dff, params=run_params)

    if outdir is not None:
        _save_results(results, dff, hz, outdir, tag=tag, save_mat=save_mat)

    return results


def deconv_from_suite2p(datadir, hz=None, f_corr=0.7, planes=None,
                        cells_only=True, outdir=None, save_mat=False, params=None):
    """suite2p entry. looks in suite2p/plane*/, then plane*/, then datadir/F.npy.

    hz from ops.npy if omitted. outdir default = each plane dir.
    -> {plane_name: deconv output}
    """

    suite2p_root = os.path.join(datadir, 'suite2p')
    search_root = suite2p_root if os.path.isdir(suite2p_root) else datadir

    plane_dirs = sorted(glob.glob(os.path.join(search_root, 'plane*')))

    if not plane_dirs:
        if os.path.isfile(os.path.join(datadir, 'F.npy')):
            plane_dirs = [datadir]
        else:
            raise FileNotFoundError(
                '[OMSI] No suite2p plane directories found under {}.\n'.format(datadir) +
                'Expected: <datadir>/suite2p/plane*/ or <datadir>/plane*/ '
                'or F.npy directly in <datadir>.'
            )

    if planes is not None:
        plane_dirs = [p for p in plane_dirs
                      if any(os.path.basename(p) == 'plane{}'.format(i) for i in planes)]
        if not plane_dirs:
            raise FileNotFoundError(
                '[OMSI] No plane directories match --plane {} under {}.'.format(
                    planes, search_root)
            )

    all_results = {}

    for plane_dir in plane_dirs:
        plane_name = os.path.basename(plane_dir)
        print('\n{} ({})'.format(plane_name, plane_dir))

        f_path      = os.path.join(plane_dir, 'F.npy')
        fneu_path   = os.path.join(plane_dir, 'Fneu.npy')
        iscell_path = os.path.join(plane_dir, 'iscell.npy')
        ops_path    = os.path.join(plane_dir, 'ops.npy')

        for req in [f_path, fneu_path]:
            if not os.path.isfile(req):
                raise FileNotFoundError('[OMSI] Required file not found: {}'.format(req))

        F    = np.load(f_path,    allow_pickle=True).astype(np.float32)
        Fneu = np.load(fneu_path, allow_pickle=True).astype(np.float32)

        # iscell[:,0] = cell/not-cell (col 1 is prob, unused)
        if cells_only and os.path.isfile(iscell_path):
            iscell = np.load(iscell_path, allow_pickle=True)
            cell_mask = iscell[:, 0].astype(bool)
            F    = F[cell_mask]
            Fneu = Fneu[cell_mask]
            print('  Cells: {} / {} ROIs'.format(cell_mask.sum(), len(cell_mask)))
        else:
            if cells_only and not os.path.isfile(iscell_path):
                print('  iscell.npy not found -- using all {} ROIs'.format(F.shape[0]))
            else:
                print('  Using all {} ROIs (--all-rois)'.format(F.shape[0]))

        if hz and hz > 0:
            fs = float(hz)
        elif os.path.isfile(ops_path):
            ops = np.load(ops_path, allow_pickle=True).item()
            fs = float(ops.get('fs', ops.get('fs2', 0)))
            if fs <= 0:
                raise ValueError(
                    'Frame rate read from ops.npy is {}. '
                    'Pass --hz explicitly.'.format(fs)
                )
        else:
            raise ValueError(
                'ops.npy not found and --hz not provided. '
                'Cannot determine the frame rate.'
            )

        print('  Frame rate: {} Hz  |  shape: {}'.format(fs, F.shape))

        tag   = '_{}'.format(plane_name) if len(plane_dirs) > 1 else ''
        out_d = outdir if outdir else plane_dir

        results = deconv_from_array(
            f=F, fneu=Fneu, hz=fs, f_corr=f_corr,
            outdir=out_d, tag=tag, save_mat=save_mat, params=params,
        )
        all_results[plane_name] = results

    return all_results


def deconv_from_caiman(datadir, hz=None, outdir=None, save_mat=False, params=None):
    """caiman entry. first .hdf5/.h5 in datadir; F_dff if there, else dF/F from C.
    hz from file metadata if omitted. outdir default = datadir
    """

    candidates = (
        glob.glob(os.path.join(datadir, '*.hdf5')) +
        glob.glob(os.path.join(datadir, '*.h5'))
    )
    if not candidates:
        raise FileNotFoundError(
            '[OMSI] No .hdf5 or .h5 files found in {}. '.format(datadir) +
            'CaImAn saves results via cnmf.save("path.hdf5").'
        )
    if len(candidates) > 1:
        print('Multiple HDF5 files found -- using {}.'.format(
            os.path.basename(candidates[0])))
    caiman_file = candidates[0]
    print('Loading CaImAn file: {}...'.format(caiman_file))

    dFF = None
    fs  = float(hz) if (hz and hz > 0) else None

    with h5py.File(caiman_file, 'r') as hf:

        if fs is None:
            for key_path in ['params/data/fr', 'params/init/fr', 'params/motion/fr']:
                if key_path in hf:
                    try:
                        fs = float(np.squeeze(hf[key_path][()]))
                        break
                    except (TypeError, ValueError):
                        pass
            if fs is None or fs <= 0:
                raise ValueError(
                    'Could not read frame rate from CaImAn file. '
                    'Pass --hz explicitly.'
                )

        # prefer F_dff, else C
        if 'estimates/F_dff' in hf:
            raw = hf['estimates/F_dff'][()]
            if raw is not None and np.ndim(raw) == 2 and raw.shape[0] > 0:
                dFF = raw.astype(np.float32)
                print('  Source: estimates/F_dff  shape={}'.format(dFF.shape))

        if dFF is None:
            if 'estimates/C' not in hf:
                raise KeyError(
                    'Could not find estimates/F_dff or estimates/C in the '
                    'CaImAn file. Make sure you saved a completed CNMF object.'
                )
            C = hf['estimates/C'][()].astype(np.float32)
            # p8 baseline, like _compute_dff
            baseline = np.percentile(C, 8, axis=1, keepdims=True)
            baseline = np.where(np.abs(baseline) < 1e-6, 1e-6, baseline)
            dFF = (C - baseline) / np.abs(baseline)
            print('  Source: estimates/C, dF/F  shape={}'.format(dFF.shape))

    print('  Frame rate: {} Hz'.format(fs))
    out_d = outdir if outdir else datadir
    results = deconv_from_array(dff=dFF, hz=fs, outdir=out_d, save_mat=save_mat, params=params)
    return results


def _build_parser():

    parser = argparse.ArgumentParser(
        prog='OMSI',
        description=(
            'Optimized MCMC spike deconvolution.\n\n'
            'Pick an input type (--suite2p, --caiman, or --array) and point -dir at your data.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples
            --------
            # suite2p (frame rate comes from ops.npy)
            python -m OMSI.deconv --suite2p -dir /data/mouse1/suite2p

            # suite2p, two planes, save somewhere else
            python -m OMSI.deconv --suite2p -dir /data/mouse1 -hz 30 --plane 0 1 --outdir /results

            # CaImAn
            python -m OMSI.deconv --caiman -dir /data/mouse1 -hz 30

            # numpy arrays
            python -m OMSI.deconv --array -dir /data/mouse1 -hz 30
        """),
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        '--suite2p', action='store_true',
        help='suite2p output directory.',
    )
    src.add_argument(
        '--caiman', action='store_true',
        help='CaImAn HDF5 results.',
    )
    src.add_argument(
        '--array', action='store_true',
        help='.npy files in -dir: F.npy (plus Fneu.npy if you have it) or dFF.npy.',
    )

    parser.add_argument(
        '-dir', '--datadir', type=str, required=True,
        metavar='DIR',
        help='Data directory.',
    )
    parser.add_argument(
        '-hz', '--sample_rate', type=float, default=None,
        metavar='HZ',
        help='Frame rate in Hz. Optional for suite2p/CaImAn (read from metadata).',
    )
    parser.add_argument(
        '--outdir', type=str, default=None,
        metavar='DIR',
        help='Where to save results. Defaults to the input dir (or each plane dir for suite2p).',
    )
    parser.add_argument(
        '--mat', action='store_true', default=False,
        help='Save a .mat file alongside the .npz.',
    )

    s2p = parser.add_argument_group('suite2p options')
    s2p.add_argument(
        '--f-corr', type=float, default=0.7,
        metavar='COEFF',
        help='Neuropil coefficient, F - COEFF * Fneu (default: 0.7).',
    )
    s2p.add_argument(
        '--plane', type=int, nargs='+', default=None,
        metavar='N',
        help='Which planes to run (e.g. --plane 0 1). Defaults to all of them.',
    )
    s2p.add_argument(
        '--all-rois', action='store_true', default=False,
        help='Include ROIs suite2p didn\'t mark as cells.',
    )

    return parser


def main(argv=None):

    parser = _build_parser()
    args = parser.parse_args(argv)

    if not os.path.isdir(args.datadir):
        parser.error('[OMSI] Data directory not found: {}'.format(args.datadir))

    hz       = args.sample_rate
    save_mat = args.mat

    if args.suite2p:
        deconv_from_suite2p(
            datadir=args.datadir,
            hz=hz,
            f_corr=args.f_corr,
            planes=args.plane,
            cells_only=not args.all_rois,
            outdir=args.outdir,
            save_mat=save_mat,
        )

    elif args.caiman:
        deconv_from_caiman(
            datadir=args.datadir,
            hz=hz,
            outdir=args.outdir,
            save_mat=save_mat,
        )

    elif args.array:

        dff_path  = os.path.join(args.datadir, 'dFF.npy')
        f_path    = os.path.join(args.datadir, 'F.npy')
        fneu_path = os.path.join(args.datadir, 'Fneu.npy')

        if os.path.isfile(dff_path):
            dFF  = np.load(dff_path, allow_pickle=True).astype(np.float32)
            f    = None
            fneu = None
            print('Loaded dFF.npy: {}.'.format(dFF.shape))
        elif os.path.isfile(f_path):
            dFF  = None
            f    = np.load(f_path, allow_pickle=True).astype(np.float32)
            fneu = (np.load(fneu_path, allow_pickle=True).astype(np.float32)
                    if os.path.isfile(fneu_path) else None)
            print('Loaded F.npy: {}'.format(f.shape)
                  + (', Fneu.npy: {}.'.format(fneu.shape) if fneu is not None else '.'))
        else:
            parser.error(
                '[OMSI] --array requires F.npy or dFF.npy in {}.'.format(args.datadir)
            )

        if hz is None or hz <= 0:
            parser.error('--array requires --hz (frame rate in Hz).')

        deconv_from_array(
            dff=dFF, f=f, fneu=fneu,
            hz=hz,
            f_corr=args.f_corr,
            outdir=args.outdir if args.outdir else args.datadir,
            save_mat=save_mat,
        )


if __name__ == '__main__':

    main()
