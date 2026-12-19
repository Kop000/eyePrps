function run_spm_second_level_conjunction(secondLevelRoot, taskName, runIndices, modulationName, pUnc, contrastNumber, direction, minRuns)
% run_spm_second_level_conjunction
% Create a conservative conjunction map across run-wise second-level SPM t-maps.
%
% This implementation uses a minimum-statistic style summary on thresholded
% run-wise group maps:
%   1. Load each run's spmT map and degrees of freedom from its SPM.mat
%   2. Apply the same uncorrected voxelwise threshold to every run
%   3. Keep voxels significant in at least minRuns runs
%   4. Save:
%      - conjunction_count_map.nii : number of runs surviving per voxel
%      - conjunction_mask.nii      : binary mask of voxels surviving in >= minRuns runs
%      - conjunction_min_tmap.nii  : voxelwise minimum t across surviving runs
%      - conjunction_summary.csv   : per-run input summary
%
% Typical usage after run-wise second-level analyses:
%   run_spm_second_level_conjunction('REPLACE_ME_DATA_ROOT/fmri/glm_results_spm6_dwell/L2', ...
%       'read', 1:5, 'modulation', 0.001, 1, 'positive', 5);

if nargin < 1 || isempty(secondLevelRoot)
    error('secondLevelRoot is required');
end
if nargin < 2 || isempty(taskName)
    taskName = 'read';
end
if nargin < 3 || isempty(runIndices)
    runIndices = 1:5;
end
if nargin < 4 || isempty(modulationName)
    modulationName = 'modulation';
end
if nargin < 5 || isempty(pUnc)
    pUnc = 0.001;
end
if nargin < 6 || isempty(contrastNumber)
    contrastNumber = 1;
end
if nargin < 7 || isempty(direction)
    direction = 'positive';
end
if nargin < 8 || isempty(minRuns)
    minRuns = numel(runIndices);
end

if minRuns < 1 || minRuns > numel(runIndices)
    error('minRuns must be between 1 and the number of runs');
end

run_dirs = cell(numel(runIndices), 1);
spm_mat_paths = cell(numel(runIndices), 1);
spmT_paths = cell(numel(runIndices), 1);
df_values = nan(numel(runIndices), 1);
t_thresholds = nan(numel(runIndices), 1);
included = false(numel(runIndices), 1);
modulationLabel = get_modulation_label(modulationName);

p_token = format_p_token(pUnc);
conj_dir = fullfile(secondLevelRoot, sprintf('%s_%s_conjunction_%s_%s_min%d', ...
    taskName, modulationName, lower(direction), p_token, minRuns));
if ~exist(conj_dir, 'dir')
    mkdir(conj_dir);
end
write_modulation_metadata(conj_dir, modulationName);

for runPos = 1:numel(runIndices)
    runIdx = runIndices(runPos);
    run_dirs{runPos} = fullfile(secondLevelRoot, sprintf('%s_%s_run%02d_onesample', taskName, modulationName, runIdx));
    spm_mat_paths{runPos} = fullfile(run_dirs{runPos}, 'SPM.mat');
    spmT_paths{runPos} = fullfile(run_dirs{runPos}, sprintf('spmT_%04d.nii', contrastNumber));

    if ~exist(spm_mat_paths{runPos}, 'file')
        warning('Missing second-level SPM.mat for run %d: %s', runIdx, spm_mat_paths{runPos});
        continue;
    end
    if ~exist(spmT_paths{runPos}, 'file')
        warning('Missing second-level spmT map for run %d: %s', runIdx, spmT_paths{runPos});
        continue;
    end

    spm_load = load(spm_mat_paths{runPos}, 'SPM');
    df_values(runPos) = spm_load.SPM.xX.erdf;
    if strcmpi(direction, 'positive')
        t_thresholds(runPos) = spm_invTcdf(1 - pUnc, df_values(runPos));
    elseif strcmpi(direction, 'negative')
        t_thresholds(runPos) = spm_invTcdf(pUnc, df_values(runPos));
    else
        error('direction must be ''positive'' or ''negative''');
    end
    included(runPos) = true;
end

if sum(included) < minRuns
    error('Only %d runs have valid second-level maps, but minRuns=%d', sum(included), minRuns);
end

V = spm_vol(char(spmT_paths(included)));
Y = spm_read_vols(V);

count_map = zeros(size(Y, 1), size(Y, 2), size(Y, 3));
if strcmpi(direction, 'positive')
    min_t_map = inf(size(count_map));
else
    min_t_map = -inf(size(count_map));
end

included_run_positions = find(included);
for idx = 1:numel(included_run_positions)
    runPos = included_run_positions(idx);
    current_t = Y(:, :, :, idx);
    current_thr = t_thresholds(runPos);

    if strcmpi(direction, 'positive')
        sig_mask = current_t > current_thr;
        count_map(sig_mask) = count_map(sig_mask) + 1;
        min_t_map(sig_mask) = min(min_t_map(sig_mask), current_t(sig_mask));
    else
        sig_mask = current_t < current_thr;
        count_map(sig_mask) = count_map(sig_mask) + 1;
        min_t_map(sig_mask) = max(min_t_map(sig_mask), current_t(sig_mask));
    end
end

conj_mask = count_map >= minRuns;

if strcmpi(direction, 'positive')
    min_t_map(~isfinite(min_t_map)) = 0;
else
    min_t_map(~isfinite(min_t_map)) = 0;
end
min_t_map(~conj_mask) = 0;

count_V = V(1);
count_V.fname = fullfile(conj_dir, 'conjunction_count_map.nii');
spm_write_vol(count_V, count_map);

mask_V = V(1);
mask_V.fname = fullfile(conj_dir, 'conjunction_mask.nii');
spm_write_vol(mask_V, double(conj_mask));

minT_V = V(1);
minT_V.fname = fullfile(conj_dir, 'conjunction_min_tmap.nii');
spm_write_vol(minT_V, min_t_map);

summary_table = table(runIndices(:), run_dirs, spm_mat_paths, spmT_paths, df_values, t_thresholds, included, ...
    'VariableNames', {'run_index', 'run_dir', 'spm_mat_path', 'spmT_path', 'df', 't_threshold', 'included'});
writetable(summary_table, fullfile(conj_dir, 'conjunction_summary.csv'));

meta_path = fullfile(conj_dir, 'conjunction_metadata.txt');
fid = fopen(meta_path, 'w');
fprintf(fid, 'taskName=%s\n', taskName);
fprintf(fid, 'modulationName=%s\n', modulationName);
fprintf(fid, 'modulationLabel=%s\n', modulationLabel);
fprintf(fid, 'MODULATION_LABEL_MAP=%s\n', getenv('MODULATION_LABEL_MAP'));
fprintf(fid, 'direction=%s\n', direction);
fprintf(fid, 'contrastNumber=%d\n', contrastNumber);
fprintf(fid, 'pUnc=%g\n', pUnc);
fprintf(fid, 'pToken=%s\n', p_token);
fprintf(fid, 'minRuns=%d\n', minRuns);
fprintf(fid, 'inputRuns=%s\n', mat2str(runIndices));
fprintf(fid, 'includedRuns=%s\n', mat2str(runIndices(included)));
fclose(fid);

fprintf('Conjunction written to: %s\n', conj_dir);
fprintf('Voxels surviving in >= %d runs: %d\n', minRuns, nnz(conj_mask));
end

function token = format_p_token(pUnc)
token = sprintf('p%s', strrep(num2str(pUnc, '%.6g'), '.', 'p'));
end
