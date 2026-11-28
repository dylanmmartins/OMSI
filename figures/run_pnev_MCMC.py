# -*- coding: utf-8 -*-
"""
figures/run_pnev_MCMC.py

Run MCMC spike inference following Pnevmatikakis et al. via MATLAB subprocess.

MATLAB location and toolbox paths are discovered at runtime rather than
hardcoded, so the same call works on Linux, macOS, and Windows across MATLAB
releases. Override any of it with the MATLAB_EXECUTABLE, CVX_HOME, and
CAIMAN_MATLAB_HOME environment variables.

DMM, March 2026
"""


import glob
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np
import scipy.io

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

_MATLAB_ENV = 'MATLAB_EXECUTABLE'
_CVX_ENV    = 'CVX_HOME'
_CAIMAN_ENV = 'CAIMAN_MATLAB_HOME'

_WRAPPER_TEMPLATE = """
try
    cd('__WORK_DIR__');
    addpath(genpath(pwd));

    % Toolbox roots resolved on the Python side; empty when not found.
    cvx_root = '__CVX_ROOT__';
    caiman_root = '__CAIMAN_ROOT__';

    if ~isempty(cvx_root) && exist(cvx_root, 'dir') == 7
        addpath(genpath(cvx_root));
    end
    if ~isempty(caiman_root) && exist(caiman_root, 'dir') == 7
        addpath(genpath(caiman_root));
    end

    % Optional patched copies of cont_ca_sampler (rise-time fix) and/or
    % get_initial_sample (init threshold). Added last so they are first on the
    % path; empty unless the caller asked for them.
    fix_root = '__FIX_ROOT__';
    if ~isempty(fix_root)
        addpath(fix_root);
        fprintf('Using patched CaImAn from: %s\\n', fix_root);
    end

    % Statistics Toolbox stand-ins, appended so a real installation wins.
    % Kept outside the genpath tree above so it cannot jump the queue.
    addpath('__SHIM_DIR__', '-end');
    shimmed = {};
    for k = {'range', 'prctile', 'gamrnd', 'normrnd'}
        w = which(k{1});
        if ~isempty(strfind(w, '__SHIM_DIR__'))
            shimmed{end+1} = k{1};
        end
    end
    if ~isempty(shimmed)
        fprintf('Statistics Toolbox not available for: %s -- using built-in stand-ins.\\n', ...
                strjoin(shimmed, ', '));
    end

    % cvx_setup is slow and only needed once per session, so run it only when
    % cvx is present but not yet initialized.
    if exist('cvx_setup', 'file') == 2 && isempty(which('cvx_begin'))
        try
            cvx_setup;
        catch setup_err
            fprintf('cvx_setup failed: %s\\n', setup_err.message);
        end
    end

    if isempty(which('cont_ca_sampler'))
        error('cont_ca_sampler not found on the MATLAB path. Set CAIMAN_MATLAB_HOME.');
    end

    load('__INPUT_MAT__');
    [n_cells, n_frames] = size(dff);

    params.Nsamples = n_sweeps;
    params.B = floor(n_sweeps / 2);
    if burn_in >= 0
        params.B = burn_in;
    end
    params.p = 2;
    params.f = fs;

    all_spikes = cell(n_cells, 1);
    all_ss = cell(n_cells, 1);
    all_g = cell(n_cells, 1);
    all_sn2 = cell(n_cells, 1);
    all_init = cell(n_cells, 1);
    all_probs = zeros(n_cells, n_frames);
    model_traces = zeros(n_cells, n_frames);
    cell_times = nan(n_cells, 1);
    all_chain = cell(n_cells, 1);

    % Optional inputs; absent from older input files.
    if ~exist('save_chain', 'var'), save_chain = false; end
    if ~exist('seeds', 'var'), seeds = []; end
    if ~exist('has_start', 'var'), has_start = false; end

    set(0, 'DefaultFigureVisible', 'off');

    % Parallel pool for parfor over cells. Started after every addpath above,
    % so workers get the same path (patched CaImAn first, shims last).
    n_workers = __N_WORKERS__;
    pool_time = 0;
    n_workers_used = 1;
    if n_workers > 1
        if ~license('test', 'Distrib_Computing_Toolbox')
            error('Parallel Computing Toolbox is not licensed; parfor would run serially.');
        end
        t_pool = tic;
        pool = gcp('nocreate');
        if ~isempty(pool) && pool.NumWorkers ~= n_workers
            delete(pool);
            pool = [];
        end
        if isempty(pool)
            pool = parpool('Processes', n_workers);
        end
        pool_time = toc(t_pool);
        n_workers_used = pool.NumWorkers;
        fprintf('Parallel pool: %d workers (%.1fs to start).\\n', n_workers_used, pool_time);
        % cont_ca_sampler initializes with CVX; fail here rather than cell by cell
        % if a worker cannot see it.
        worker_cvx = fetchOutputs(parfevalOnAll(pool, @() which('cvx_begin'), 1), ...
                                  'UniformOutput', false);
        if any(cellfun(@isempty, worker_cvx))
            error('cvx_begin not on the path of every worker.');
        end
    end

    fprintf('Running MCMC on %d cells...\\n', n_cells);
    t_loop = tic;

    __LOOP_HEAD__

        y = double(dff(i, :))';
        % Per-cell copy so parfor can treat it as a loop temporary.
        pc = params;

        try
            if has_inits
                pc.init = inits{i};
            elseif has_shifts
                % CaImAn's own start (the call cont_ca_sampler makes when no
                % init is given), with every spike moved by init_shifts(i) frames.
                p0 = pc;
                p0.c = []; p0.b = []; p0.c1 = []; p0.g = []; p0.sn = []; p0.sp = [];
                p0.bas_nonneg = 0;
                SAM = get_initial_sample(y, p0);
                SAM.spiketimes_ = min(max(SAM.spiketimes_ + init_shifts(i), 1e-3), n_frames);
                pc.init = SAM;
                all_init{i} = SAM.spiketimes_;
            elseif has_start
                % CaImAn's own start, with its spike train replaced where
                % start_mode(i) is 1. Hyperparameters stay CaImAn's.
                p0 = pc;
                p0.c = []; p0.b = []; p0.c1 = []; p0.g = []; p0.sn = []; p0.sp = [];
                p0.bas_nonneg = 0;
                SAM = get_initial_sample(y, p0);
                if start_mode(i) == 1
                    SAM.spiketimes_ = sort(start_spikes{i}(:));
                end
                pc.init = SAM;
                all_init{i} = SAM.spiketimes_;
            end
            if ~isempty(seeds) && isfinite(seeds(i))
                rng(seeds(i), 'twister');
            end
            t_cell = tic;
            res = cont_ca_sampler(y, pc);
            cell_times(i) = toc(t_cell);

            samples = res.ss;
            n_post = length(samples);

            prob_trace = zeros(1, n_frames);
            for s = 1:n_post
                st = samples{s};
                if ~isempty(st)
                    idx = round(st);
                    idx = idx(idx >= 1 & idx <= n_frames);
                    prob_trace(idx) = prob_trace(idx) + 1;
                end
            end
            all_probs(i, :) = prob_trace / max(1, n_post);

            if ~isempty(samples)
                all_spikes{i} = samples{end};
            end
            if save_samples
                all_ss{i} = samples;
                % Time constants [rise, decay] in frames, and noise variance when
                % the sampler draws it (absent when it is marginalized out).
                if isfield(res, 'g'), all_g{i} = res.g; end
                if isfield(res, 'sn2'), all_sn2{i} = res.sn2; end
            end
            if save_chain
                % Per kept sweep: [ns, Am, Cb, sn2, tau_rise, tau_decay, lambda, SSE].
                % SSE rebuilds each sample's calcium trace with make_mean_sample.
                % It averages over samples with mean(), which collapses a single
                % row, and reads a length-2 Cb as the marginalized sampler -- so
                % each sample goes in three times.
                nk = length(res.ns);
                ch = nan(nk, 8);
                ch(:, 1) = res.ns(:);
                ch(:, 2) = res.Am(:);
                if length(res.Cb) == nk, ch(:, 3) = res.Cb(:); end
                if isfield(res, 'sn2'), ch(:, 4) = res.sn2(:); end
                if isfield(res, 'g'), ch(:, 5:6) = res.g; end
                ch(:, 7) = res.ld(:);
                ok = ~isnan(y);
                one = res;
                for k = 1:nk
                    kk = [k k k];
                    one.ns = res.ns(kk); one.ss = res.ss(kk); one.Am = res.Am(kk);
                    if length(res.Cb) == nk
                        one.Cb = res.Cb(kk); one.Cin = res.Cin(kk, :);
                    end
                    if isfield(res, 'g'), one.g = res.g(kk, :); end
                    c = make_mean_sample(one, y);
                    ch(k, 8) = sum((y(ok) - c(ok)').^2);
                end
                all_chain{i} = ch;
            end

            temp_trace = make_mean_sample(res, y);
            model_traces(i, :) = temp_trace(:)';

        catch ME
            fprintf('Error on cell %d: %s\\n', i, ME.message);
        end
    end
    loop_time = toc(t_loop);
    if n_workers > 1
        delete(pool);
    end

    if save_samples
        save('__OUTPUT_MAT__', 'all_spikes', 'all_probs', 'model_traces', 'all_ss', 'all_init', ...
             'all_g', 'all_sn2', 'cell_times', 'pool_time', 'loop_time', 'n_workers_used');
    else
        save('__OUTPUT_MAT__', 'all_spikes', 'all_probs', 'model_traces', 'cell_times', ...
             'pool_time', 'loop_time', 'n_workers_used');
    end
    if save_chain
        save('__OUTPUT_MAT__', 'all_chain', 'all_init', 'cell_times', '-append');
    end
    save('__OUTPUT_MAT__', 'loop_time', 'cell_times', 'n_workers', '-append');
    exit(0);

catch ME
    fprintf('Global MATLAB Error: %s\\n', ME.message);
    exit(1);
end
"""


def _release_sort_key(path):
    match = re.search(r'R(\d{4})([ab])', path)
    if not match:
        return (0, '')
    return (int(match.group(1)), match.group(2))


def find_matlab(explicit=None):
    if explicit and os.path.exists(explicit):
        return explicit

    from_env = os.environ.get(_MATLAB_ENV, '').strip()
    if from_env and os.path.exists(from_env):
        return from_env

    on_path = shutil.which('matlab')
    if on_path:
        return on_path

    system = platform.system()
    if system == 'Windows':
        patterns = [
            r'C:\Program Files\MATLAB\R*\bin\matlab.exe',
            r'C:\Program Files (x86)\MATLAB\R*\bin\matlab.exe',
        ]
    elif system == 'Darwin':
        patterns = ['/Applications/MATLAB_R*.app/bin/matlab']
    else:
        patterns = [
            '/usr/local/MATLAB/R*/bin/matlab',
            '/opt/MATLAB/R*/bin/matlab',
            os.path.expanduser('~/MATLAB/R*/bin/matlab'),
        ]

    found = []
    for pattern in patterns:
        found.extend(glob.glob(pattern))

    if not found:
        return None

    found.sort(key=_release_sort_key, reverse=True)
    return found[0]


def _has_parallel_toolbox(exe):

    root = os.path.dirname(os.path.dirname(os.path.abspath(exe)))
    return os.path.isdir(os.path.join(root, 'toolbox', 'parallel'))


def find_matlab_with_pct(explicit=None):

    exe = find_matlab(explicit)
    if exe is None or explicit or _has_parallel_toolbox(exe):
        return exe
    candidates = glob.glob(r'C:\Program Files\MATLAB\R*\bin\matlab.exe') + \
                 glob.glob('/usr/local/MATLAB/R*/bin/matlab') + \
                 glob.glob('/Applications/MATLAB_R*.app/bin/matlab')
    candidates = sorted((c for c in candidates if _has_parallel_toolbox(c)),
                        key=_release_sort_key, reverse=True)
    if candidates:
        print('{} has no Parallel Computing Toolbox; using {} instead.'.format(exe, candidates[0]))
        return candidates[0]
    print('Warning: no MATLAB with the Parallel Computing Toolbox found; using {}.'.format(exe))
    return exe


def find_toolbox(env_var, folder_name, extra_candidates=()):
    from_env = os.environ.get(env_var, '').strip()
    if from_env and os.path.isdir(from_env):
        return os.path.abspath(from_env)

    home = os.path.expanduser('~')

    parents = [
        os.path.join(home, 'Documents', 'MATLAB'),
        os.path.join(home, 'Documents'),
        os.path.join(home, 'Documents', 'Github'),
        os.path.join(home, 'Documents', 'GitHub'),
        os.path.join(home, 'OneDrive', 'Documents'),
        os.path.join(home, 'OneDrive', 'Documents', 'MATLAB'),
        os.path.join(home, 'Desktop'),
        os.path.join(home, 'MATLAB'),
        os.path.join(home, 'Github'),
        os.path.join(home, 'GitHub'),
        home,
        os.path.dirname(_THIS_DIR),
        os.path.dirname(os.path.dirname(_THIS_DIR)),
        '/opt',
        '/usr/local',
    ]

    candidates = [os.path.join(p, folder_name) for p in parents]
    candidates += list(extra_candidates)

    for path in candidates:
        if os.path.isdir(path):
            return os.path.abspath(path)
    return ''


def _matlab_invocations(script_stem, exe=None):
    batch = ['-batch', script_stem]

    match = re.search(r'R(\d{4})([ab])', exe or '')
    if match and (int(match.group(1)), match.group(2)) >= (2019, 'a'):
        return [batch]

    legacy = ("try, {}; catch err, fprintf('%s\\n', err.message); "
              "exit(1); end, exit(0)".format(script_stem))

    if platform.system() == 'Windows':
        return [batch, ['-wait', '-nosplash', '-nodesktop', '-r', legacy]]
    return [batch, ['-nodisplay', '-nosplash', '-nodesktop', '-r', legacy]]


_SHIMS = {

    'range': """function r = range(x, dim)
%RANGE Sample range, max minus min. Stand-in for the Statistics Toolbox.
if nargin < 2
    if isvector(x)
        r = max(x(:)) - min(x(:));
        return;
    end
    dim = find(size(x) ~= 1, 1);
    if isempty(dim)
        dim = 1;
    end
end
r = max(x, [], dim) - min(x, [], dim);
end
""",

    'normrnd': """function r = normrnd(mu, sigma, varargin)
%NORMRND Normal random numbers. Stand-in for the Statistics Toolbox.
if isempty(varargin)
    sz = size(mu .* sigma);
elseif numel(varargin) == 1
    sz = varargin{1};
    if isscalar(sz)
        sz = [sz sz];
    end
else
    sz = cell2mat(varargin);
end
r = mu + sigma .* randn(sz);
end
""",

    'prctile': """function y = prctile(x, p, dim)
%PRCTILE Percentiles by linear interpolation on midpoint positions.
%   Stand-in for the Statistics Toolbox. NaNs are ignored, as there.
if nargin < 3
    if isvector(x)
        x = x(:);
    end
    dim = 1;
end
if dim ~= 1
    perm = 1:max(ndims(x), dim);
    perm([1 dim]) = perm([dim 1]);
    y = permute(prctile(permute(x, perm), p, 1), perm);
    return;
end

sz = size(x);
cols = reshape(x, sz(1), []);
p = p(:);
y = zeros(numel(p), size(cols, 2));

for k = 1:size(cols, 2)
    col = sort(cols(~isnan(cols(:, k)), k));
    n = numel(col);
    if n == 0
        y(:, k) = NaN;
    elseif n == 1
        y(:, k) = col;
    else
        q = 100 * ((1:n)' - 0.5) / n;
        y(:, k) = interp1(q, col, p, 'linear');
        y(p <= q(1), k) = col(1);
        y(p >= q(end), k) = col(end);
    end
end

y = reshape(y, [numel(p), sz(2:end)]);
if numel(p) == 1 && numel(sz) == 2 && sz(2) == 1
    y = y(1);
end
end
""",

    'gamrnd': """function r = gamrnd(a, b, varargin)
%GAMRND Gamma random numbers, shape a and scale b, by Marsaglia-Tsang.
%   Stand-in for the Statistics Toolbox. Draws differ from that version
%   for a given seed, so use it for timing, not for reproducing samples.
if isempty(varargin)
    sz = size(a .* b);
elseif numel(varargin) == 1
    sz = varargin{1};
    if isscalar(sz)
        sz = [sz sz];
    end
else
    sz = cell2mat(varargin);
end

a = a .* ones(sz);
b = b .* ones(sz);
r = zeros(sz);
for i = 1:numel(r)
    r(i) = local_gamma(a(i)) * b(i);
end
end

function g = local_gamma(a)
if a < 1
    g = local_gamma(1 + a) * rand() ^ (1 / a);
    return;
end
d = a - 1/3;
c = 1 / sqrt(9 * d);
while true
    x = randn();
    v = (1 + c * x) ^ 3;
    if v <= 0
        continue;
    end
    u = rand();
    if u < 1 - 0.0331 * x ^ 4
        g = d * v;
        return;
    end
    if log(u) < 0.5 * x ^ 2 + d * (1 - v + log(v))
        g = d * v;
        return;
    end
end
end
""",
}


def _write_shims(shim_dir):
    os.makedirs(shim_dir, exist_ok=True)
    for name, body in _SHIMS.items():
        path = os.path.join(shim_dir, name + '.m')
        with open(path, 'w') as fh:
            fh.write(body)
    return shim_dir


def _write_wrapper(path, work_dir, input_mat, output_mat, cvx_root, caiman_root,
                   shim_dir, fix_root='', n_workers=1):
    def _posix(p):
        return p.replace('\\', '/').replace("'", "''")

    code = _WRAPPER_TEMPLATE
    code = code.replace('__WORK_DIR__',    _posix(work_dir))
    code = code.replace('__INPUT_MAT__',   _posix(input_mat))
    code = code.replace('__OUTPUT_MAT__',  _posix(output_mat))
    code = code.replace('__CVX_ROOT__',    _posix(cvx_root))
    code = code.replace('__CAIMAN_ROOT__', _posix(caiman_root))
    code = code.replace('__SHIM_DIR__',    _posix(shim_dir))
    code = code.replace('__FIX_ROOT__',    _posix(fix_root))
    n_workers = max(1, int(n_workers or 1))
    code = code.replace('__N_WORKERS__',   str(n_workers))
    code = code.replace('__LOOP_HEAD__',
                        'parfor (i = 1:n_cells, n_workers)' if n_workers > 1
                        else 'for i = 1:n_cells')

    with open(path, 'w') as fh:
        fh.write(code)


_RISE_BUG_LINE = 'logC_ = -norm(E*(Y(:)-A_*Gs-b_-C_in*ge))^2;'
_RISE_FIX_LINE = 'logC_ = -norm(E*(Y(:)-A_*Gs_-b_-C_in*ge))^2;'


def _write_rise_fix(caiman_root, out_dir):
    hits = glob.glob(os.path.join(caiman_root, '**', 'cont_ca_sampler.m'), recursive=True)
    if len(hits) != 1:
        raise FileNotFoundError('Expected one cont_ca_sampler.m under {}, found {}.'.format(
            caiman_root, len(hits)))
    with open(hits[0]) as fh:
        code = fh.read()
    if code.count(_RISE_BUG_LINE) != 1:
        raise ValueError('Rise-time line not found exactly once in {} -- '
                         'CaImAn version differs, fix not applied.'.format(hits[0]))
    code = code.replace(_RISE_BUG_LINE, _RISE_FIX_LINE + '  % rise-time fix (fMCSI)')

    os.makedirs(out_dir, exist_ok=True)
    _write_if_changed(os.path.join(out_dir, 'cont_ca_sampler.m'), code)
    return out_dir


_INIT_THR_LINE = 's_in = sp>0.15*max(sp);'

def _write_init_thr(caiman_root, out_dir, thr):

    hits = glob.glob(os.path.join(caiman_root, '**', 'get_initial_sample.m'),
                     recursive=True)
    if len(hits) != 1:
        raise FileNotFoundError('Expected one get_initial_sample.m under {}, found {}.'.format(
            caiman_root, len(hits)))
    with open(hits[0]) as fh:
        code = fh.read()
    if code.count(_INIT_THR_LINE) != 1:
        raise ValueError('Init threshold line not found exactly once in {} -- '
                         'CaImAn version differs, threshold not applied.'.format(hits[0]))
    code = code.replace(_INIT_THR_LINE, 's_in = sp>{!r}*max(sp);  % init threshold '
                        '(fMCSI)'.format(float(thr)))

    os.makedirs(out_dir, exist_ok=True)
    _write_if_changed(os.path.join(out_dir, 'get_initial_sample.m'), code)
    return out_dir


def _write_if_changed(path, code):

    if os.path.exists(path):
        with open(path) as fh:
            if fh.read() == code:
                return
    tmp = '{}.{}.{}.tmp'.format(path, os.getpid(), threading.get_ident())
    with open(tmp, 'w') as fh:
        fh.write(code)
    os.replace(tmp, path)


def _init_cells(inits, n_cells):

    arr = np.empty((n_cells, 1), dtype=object)
    for i in range(n_cells):
        if inits is None:
            arr[i, 0] = np.zeros((0, 0))
            continue
        d = inits[i]
        arr[i, 0] = {k: (np.asarray(d[k], dtype=np.float64).reshape(-1, 1)
                         if k in ('spiketimes_', 'g') else float(d[k]))
                     for k in ('lam_', 'spiketimes_', 'A_', 'b_', 'C_in', 'sg', 'g')}
    return arr


def _start_cells(start_spikes, n_cells):
    arr = np.empty((n_cells, 1), dtype=object)
    for i in range(n_cells):
        s = None if start_spikes is None else start_spikes[i]
        arr[i, 0] = (np.zeros((0, 1)) if s is None or len(s) == 0
                     else np.asarray(s, dtype=np.float64).reshape(-1, 1))
    return arr


def _read_chains(res, n_cells):
    out = []
    times = np.asarray(res.get('cell_times', np.full(n_cells, np.nan)), dtype=float).ravel()
    for i in range(n_cells):
        ch = res['all_chain'][i][0]
        if ch.size == 0:
            out.append(None)
            continue
        ch = np.asarray(ch, dtype=np.float64)
        out.append({
            'ns': ch[:, 0], 'Am': ch[:, 1], 'Cb': ch[:, 2], 'sn2': ch[:, 3],
            'tau': ch[:, 4:6], 'lam': ch[:, 6], 'sse': ch[:, 7],
            'time': float(times[i]),
            'init': np.asarray(res['all_init'][i][0], dtype=np.float64).ravel(),
        })
    return out


def run_matlab_pnevMCMC(dff, fs=30.0, tau=0.5, n_sweeps=1000, true_spikes=None,
                        sparsity_scale=0.001, work_dir=None, matlab_exe=None,
                        verbose=True, return_samples=False, inits=None, burn_in=None,
                        init_shifts=None, fix_rise_bug=False, init_thr=None,
                        return_params=False, seeds=None, start_spikes=None,
                        return_chain=False, n_workers=1, return_timing=False,
                        return_cell_times=False):
    # n_workers > 1 runs cells in a MATLAB parfor pool of that many workers
    # (needs the Parallel Computing Toolbox); 0 or 1 keeps the serial for-loop.

    if return_timing and (return_samples or return_chain):
        raise ValueError('return_timing only works with the default return.')

    if dff.ndim == 1:
        dff = dff[np.newaxis, :]
    n_cells, n_frames = dff.shape

    n_sweeps_val = 500 if n_sweeps == 'auto' else int(n_sweeps)

    work_dir = os.path.abspath(work_dir or _THIS_DIR)
    os.makedirs(work_dir, exist_ok=True)

    input_mat  = os.path.join(work_dir, 'mcmc_input.mat')
    output_mat = os.path.join(work_dir, 'mcmc_output.mat')
    script_stem = 'run_pnev_wrapper'
    wrapper_script = os.path.join(work_dir, script_stem + '.m')

    def _empty():
        if return_chain:
            return [None] * n_cells
        out = ([np.array([]) for _ in range(n_cells)],
               np.zeros_like(dff), np.zeros_like(dff), np.zeros(n_cells))
        if not return_samples:
            return out + (np.full(n_cells, np.nan),) if return_cell_times else out
        out = out + ([[] for _ in range(n_cells)],)
        if init_shifts is not None and inits is None:
            out = out + ([np.array([]) for _ in range(n_cells)],)
        if return_params:
            out = out + ([{} for _ in range(n_cells)],)
        return out

    exe = find_matlab_with_pct(matlab_exe) if n_workers > 1 else find_matlab(matlab_exe)
    if exe is None:
        print('MATLAB not found. Put it on PATH or set {}.'.format(_MATLAB_ENV))
        return _empty()

    cvx_root = find_toolbox(_CVX_ENV, 'cvx')
    caiman_root = find_toolbox(_CAIMAN_ENV, 'CaImAn-MATLAB',
                               extra_candidates=[
                                   os.path.join(os.path.expanduser('~'),
                                                'Documents', 'Github',
                                                'spike-inference', 'matlab'),
                               ])

    if verbose:
        print('MATLAB executable: {}'.format(exe))
        print('  cvx: {}'.format(cvx_root or 'not found'))
        print('  CaImAn-MATLAB: {}'.format(caiman_root or 'not found -- '
                                           'set {}'.format(_CAIMAN_ENV)))

    scipy.io.savemat(input_mat, {
        'dff': dff.astype(np.float64),
        'fs': float(fs),
        'tau': float(tau),
        'n_sweeps': n_sweeps_val,
        'sparsity_scale': float(sparsity_scale),
        'save_samples': bool(return_samples),
        'burn_in': -1 if burn_in is None else int(burn_in),
        'has_inits': inits is not None,
        'has_shifts': init_shifts is not None and inits is None,
        'init_shifts': np.zeros(n_cells) if init_shifts is None
                       else np.asarray(init_shifts, dtype=np.float64).ravel(),
        'inits': _init_cells(inits, n_cells),
        'save_chain': bool(return_chain),
        'seeds': np.full(n_cells, np.nan) if seeds is None
                 else np.asarray(seeds, dtype=np.float64).ravel(),
        'has_start': start_spikes is not None and inits is None and init_shifts is None,
        'start_mode': np.zeros(n_cells) if start_spikes is None
                      else np.array([0.0 if s is None else 1.0 for s in start_spikes]),
        'start_spikes': _start_cells(start_spikes, n_cells),
    })

    shim_dir = _write_shims(os.path.join(tempfile.gettempdir(),
                                         'omsi_matlab_shims'))

    fix_root = ''
    if fix_rise_bug or init_thr is not None:
        if not caiman_root:
            print('CaImAn-MATLAB not found -- cannot apply the CaImAn patches.')
            return _empty()
        name = 'omsi_caiman_rise_fix' if fix_rise_bug else 'omsi_caiman_patch'
        if init_thr is not None:
            name += '_thr{:g}'.format(float(init_thr))
        fix_root = os.path.join(tempfile.gettempdir(), name)
        if fix_rise_bug:
            _write_rise_fix(caiman_root, fix_root)
        if init_thr is not None:
            _write_init_thr(caiman_root, fix_root, init_thr)

    _write_wrapper(wrapper_script, work_dir, input_mat, output_mat,
                   cvx_root, caiman_root, shim_dir, fix_root, n_workers)

    if os.path.exists(output_mat):
        os.remove(output_mat)

    if verbose:
        print('Calling MATLAB subprocess (sweeps={}, {})...'.format(
            n_sweeps_val, 'parfor, {} workers'.format(n_workers) if n_workers > 1 else 'serial'))
    t0 = time.time()

    ran = False
    forms = _matlab_invocations(script_stem, exe)
    for i, args in enumerate(forms):
        last = (i == len(forms) - 1)
        try:
            subprocess.run([exe] + args, cwd=work_dir, check=True)
            ran = True
            break
        except subprocess.CalledProcessError as exc:
            if last:
                print('MATLAB exited with status {}. The error it printed above '
                      'is the real cause.'.format(exc.returncode))
            elif verbose:
                print('MATLAB call {} failed (exit {}) -- trying next form...'.format(
                    args[0], exc.returncode))
        except OSError as exc:
            print('Could not launch MATLAB: {}'.format(exc))
            return _empty()

    if not ran:
        print('MATLAB execution failed. Check that cont_ca_sampler is on the '
              'MATLAB path, or set {}.'.format(_CAIMAN_ENV))
        return _empty()

    if verbose:
        print('MATLAB finished in {:.2f}s.'.format(time.time() - t0))

    if not os.path.exists(output_mat):
        print('Error: output MAT file not found at {}.'.format(output_mat))
        return _empty()

    res = scipy.io.loadmat(output_mat)
    if verbose and n_workers > 1 and 'loop_time' in res:
        print('  parfor: {} workers, pool start-up {:.1f}s, loop {:.1f}s'.format(
            int(np.ravel(res['n_workers_used'])[0]), float(np.ravel(res['pool_time'])[0]),
            float(np.ravel(res['loop_time'])[0])))
    if return_chain:
        return _read_chains(res, n_cells)

    all_spikes_raw = res['all_spikes']
    all_probs = res['all_probs']
    model_traces = res['model_traces']

    final_spikes = []
    for i in range(n_cells):

        spks = all_spikes_raw[i][0]
        if spks.size > 0:

            times = np.clip(spks.flatten() - 1.0, 0.0, None) / fs
            final_spikes.append(times)
        else:
            final_spikes.append(np.array([]))

    sweeps_per_cell = np.full(n_cells, n_sweeps_val, dtype=np.int32)

    if return_timing:
        timing = {
            'loop_time': float(np.ravel(res['loop_time'])[0]) if 'loop_time' in res else np.nan,
            'cell_times': (np.asarray(res['cell_times'], dtype=float).ravel()
                           if 'cell_times' in res else np.full(n_cells, np.nan)),
            'n_workers': max(1, int(n_workers or 1)),
        }
        return final_spikes, model_traces, all_probs, sweeps_per_cell, timing

    if not return_samples:
        if return_cell_times:
            cell_times = (np.asarray(res['cell_times'], dtype=float).ravel()
                          if 'cell_times' in res else np.full(n_cells, np.nan))
            return final_spikes, model_traces, all_probs, sweeps_per_cell, cell_times
        return final_spikes, model_traces, all_probs, sweeps_per_cell

    samples = []
    for i in range(n_cells):
        cell_ss = np.atleast_1d(res['all_ss'][i][0]).ravel() \
            if 'all_ss' in res and res['all_ss'][i][0].size > 0 else []
        samples.append([np.asarray(st, dtype=np.float64).ravel() - 1.0
                        for st in cell_ss])
    if return_params:
        params_out = []
        for i in range(n_cells):
            cp = {}
            for key, name in (('all_g', 'g'), ('all_sn2', 'sn2')):
                if key in res and res[key][i][0].size > 0:
                    cp[name] = np.asarray(res[key][i][0], dtype=np.float64)
            params_out.append(cp)
        if init_shifts is None or inits is not None:
            return final_spikes, model_traces, all_probs, sweeps_per_cell, samples, params_out
        init_spikes = [np.asarray(res['all_init'][i][0], dtype=np.float64).ravel() - 1.0
                       for i in range(n_cells)]
        return (final_spikes, model_traces, all_probs, sweeps_per_cell, samples, init_spikes,
                params_out)

    if init_shifts is None or inits is not None:
        return final_spikes, model_traces, all_probs, sweeps_per_cell, samples

    init_spikes = [np.asarray(res['all_init'][i][0], dtype=np.float64).ravel() - 1.0
                   for i in range(n_cells)]
    return final_spikes, model_traces, all_probs, sweeps_per_cell, samples, init_spikes
