function paths = setup_paths()
%SETUP_PATHS Add repository source/experiment/figure/test folders to MATLAB path.
%   paths = setup_paths() configures the MATLAB search path and returns a
%   struct of canonical directory paths inside rmde-matrix-series.

repo_root = fileparts(mfilename('fullpath'));

path_dirs = {
    fullfile(repo_root, 'src', 'dense')
    fullfile(repo_root, 'src', 'lowrank')
    fullfile(repo_root, 'experiments', 'dense')
    fullfile(repo_root, 'experiments', 'lowrank')
    fullfile(repo_root, 'experiments', 'bounds')
    fullfile(repo_root, 'figures')
    fullfile(repo_root, 'tests')
};

for k = 1:numel(path_dirs)
    addpath(path_dirs{k});
end

paths = struct( ...
    'root', repo_root, ...
    'src_dense', fullfile(repo_root, 'src', 'dense'), ...
    'src_lowrank', fullfile(repo_root, 'src', 'lowrank'), ...
    'data_matrices', fullfile(repo_root, 'data', 'matrices'), ...
    'results_dense', fullfile(repo_root, 'results', 'dense'), ...
    'results_lowrank', fullfile(repo_root, 'results', 'lowrank'), ...
    'results_bounds', fullfile(repo_root, 'results', 'bounds'), ...
    'results_figures', fullfile(repo_root, 'results', 'figures'));

out_dirs = {
    paths.results_dense
    paths.results_lowrank
    paths.results_bounds
    paths.results_figures
};

for k = 1:numel(out_dirs)
    if ~isfolder(out_dirs{k})
        mkdir(out_dirs{k});
    end
end
end
