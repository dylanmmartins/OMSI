
try
    cd('C:/Users/dmartins/Documents/GitHub/OMSI/figures');
    addpath(genpath(pwd));

    cvx_root = 'C:/Users/dmartins/Desktop/cvx';
    caiman_root = 'C:/Users/dmartins/Documents/Github/CaImAn-MATLAB';

    if ~isempty(cvx_root) && exist(cvx_root, 'dir') == 7
        addpath(genpath(cvx_root));
    end
    if ~isempty(caiman_root) && exist(caiman_root, 'dir') == 7
        addpath(genpath(caiman_root));
    end

    fix_root = '';
    if ~isempty(fix_root)
        addpath(fix_root);
        fprintf('Using patched CaImAn from: %s\n', fix_root);
    end

    addpath('C:/Users/dmartins/AppData/Local/Temp/omsi_matlab_shims', '-end');
    shimmed = {};
    for k = {'range', 'prctile', 'gamrnd', 'normrnd'}
        w = which(k{1});
        if ~isempty(strfind(w, 'C:/Users/dmartins/AppData/Local/Temp/omsi_matlab_shims'))
            shimmed{end+1} = k{1};
        end
    end
    if ~isempty(shimmed)
        fprintf('Statistics Toolbox not available for: %s -- using built-in stand-ins.\n', ...
                strjoin(shimmed, ', '));
    end

    if exist('cvx_setup', 'file') == 2 && isempty(which('cvx_begin'))
        try
            cvx_setup;
        catch setup_err
            fprintf('cvx_setup failed: %s\n', setup_err.message);
        end
    end

    if isempty(which('cont_ca_sampler'))
        error('cont_ca_sampler not found on the MATLAB path. Set CAIMAN_MATLAB_HOME.');
    end

    load('C:/Users/dmartins/Documents/GitHub/OMSI/figures/mcmc_input.mat');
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

    if ~exist('save_chain', 'var'), save_chain = false; end
    if ~exist('seeds', 'var'), seeds = []; end
    if ~exist('has_start', 'var'), has_start = false; end

    set(0, 'DefaultFigureVisible', 'off');

    n_workers = 1;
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
        fprintf('Parallel pool: %d workers (%.1fs to start).\n', n_workers_used, pool_time);
        % cont_ca_sampler initializes with CVX; fail here rather than cell by cell
        % if a worker cannot see it.
        worker_cvx = fetchOutputs(parfevalOnAll(pool, @() which('cvx_begin'), 1), ...
                                  'UniformOutput', false);
        if any(cellfun(@isempty, worker_cvx))
            error('cvx_begin not on the path of every worker.');
        end
    end

    fprintf('Running MCMC on %d cells...\n', n_cells);
    t_loop = tic;

    for i = 1:n_cells

        y = double(dff(i, :))';
        % Per-cell copy so parfor can treat it as a loop temporary.
        pc = params;

        try
            if has_inits
                pc.init = inits{i};
            elseif has_shifts
                p0 = pc;
                p0.c = []; p0.b = []; p0.c1 = []; p0.g = []; p0.sn = []; p0.sp = [];
                p0.bas_nonneg = 0;
                SAM = get_initial_sample(y, p0);
                SAM.spiketimes_ = min(max(SAM.spiketimes_ + init_shifts(i), 1e-3), n_frames);
                pc.init = SAM;
                all_init{i} = SAM.spiketimes_;
            elseif has_start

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
            fprintf('Error on cell %d: %s\n', i, ME.message);
        end
    end
    loop_time = toc(t_loop);
    if n_workers > 1
        delete(pool);
    end

    if save_samples
        save('C:/Users/dmartins/Documents/GitHub/OMSI/figures/mcmc_output.mat', 'all_spikes', 'all_probs', 'model_traces', 'all_ss', 'all_init', ...
             'all_g', 'all_sn2', 'cell_times', 'pool_time', 'loop_time', 'n_workers_used');
    else
        save('C:/Users/dmartins/Documents/GitHub/OMSI/figures/mcmc_output.mat', 'all_spikes', 'all_probs', 'model_traces', 'cell_times', ...
             'pool_time', 'loop_time', 'n_workers_used');
    end
    if save_chain
        save('C:/Users/dmartins/Documents/GitHub/OMSI/figures/mcmc_output.mat', 'all_chain', 'all_init', 'cell_times', '-append');
    end
    save('C:/Users/dmartins/Documents/GitHub/OMSI/figures/mcmc_output.mat', 'loop_time', 'cell_times', 'n_workers', '-append');
    exit(0);

catch ME
    fprintf('Global MATLAB Error: %s\n', ME.message);
    exit(1);
end
