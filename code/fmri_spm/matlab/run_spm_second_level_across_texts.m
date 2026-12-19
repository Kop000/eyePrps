function run_spm_second_level_across_texts(firstLevelRoot, outputRoot, taskName, runIndices, modulationName, spmPath)
% run_spm_second_level_across_texts
% Build a cross-text second-level analysis in SPM by averaging run-specific
% modulation contrasts within each subject, then running a one-sample t-test.
%
% Usage:
%   run_spm_second_level_across_texts('REPLACE_ME_DATA_ROOT/fmri/glm_results_spm6_dwell/GLM', ...
%       'REPLACE_ME_DATA_ROOT/fmri/glm_results_spm6_dwell/L2', 'read', 1:5, 'modulation');

if nargin < 1 || isempty(firstLevelRoot)
    error('firstLevelRoot is required');
end
if nargin < 2 || isempty(outputRoot)
    outputRoot = fullfile(fileparts(firstLevelRoot), 'L2');
end
if nargin < 3 || isempty(taskName)
    taskName = 'read';
end
if nargin < 4 || isempty(runIndices)
    runIndices = 1:5;
end
if nargin < 5 || isempty(modulationName)
    modulationName = 'modulation';
end
if nargin < 6 || isempty(spmPath)
    spmPath = getenv('SPM_PATH');
end

if isempty(spmPath)
    warning('SPM_PATH is empty; assuming SPM is already on the MATLAB path');
elseif exist(spmPath, 'dir')
    addpath(spmPath);
end

spm('Defaults', 'fMRI');
spm_get_defaults('cmdline', true);
spm_jobman('initcfg');

summary = collect_spm_modulation_contrasts(firstLevelRoot, taskName, runIndices, modulationName);
modulationLabel = get_modulation_label(modulationName);
complete_mask = summary.complete_subject_mask;
subject_ids = summary.subject_ids(complete_mask);
contrast_paths = summary.contrast_paths(complete_mask, :);

if numel(subject_ids) < 2
    error('Need at least 2 subjects with complete run coverage for cross-text analysis');
end

analysis_dir = fullfile(outputRoot, sprintf('%s_%s_across_texts_mean', taskName, modulationName));
mean_img_dir = fullfile(analysis_dir, 'subject_mean_images');
if ~exist(mean_img_dir, 'dir')
    mkdir(mean_img_dir);
end

mean_scans = cell(numel(subject_ids), 1);
run_var_names = arrayfun(@(r) sprintf('run_%02d_path', r), runIndices, 'UniformOutput', false);
manifest_table = table(subject_ids, cell(numel(subject_ids), 1), 'VariableNames', {'subject_id', 'mean_con_path'});
for runPos = 1:numel(runIndices)
    manifest_table.(run_var_names{runPos}) = contrast_paths(:, runPos);
end

for subjIdx = 1:numel(subject_ids)
    subj_id = subject_ids{subjIdx};
    subj_paths = contrast_paths(subjIdx, :);
    mean_out = fullfile(mean_img_dir, sprintf('%s_%s_mean_runs.nii', subj_id, modulationName));

    validate_spm_image_geometry(subj_paths, ...
        repmat({subj_id}, numel(subj_paths), 1), ...
        fullfile(mean_img_dir, sprintf('%s_run_geometry.csv', subj_id)));
    mean_image_from_paths(subj_paths, mean_out);
    mean_scans{subjIdx} = mean_out;

    manifest_table.mean_con_path{subjIdx} = mean_out;
end

if ~exist(analysis_dir, 'dir')
    mkdir(analysis_dir);
end
clear_spm_second_level_dir(analysis_dir);
write_modulation_metadata(analysis_dir, modulationName);
validate_spm_image_geometry(mean_scans, subject_ids, ...
    fullfile(analysis_dir, 'image_geometry.csv'));
writetable(manifest_table, fullfile(analysis_dir, 'included_subjects_complete_runs.csv'));
writetable(summary.debug_table, fullfile(analysis_dir, 'contrast_debug_all_subjects.csv'));

matlabbatch = {};
matlabbatch{1}.spm.stats.factorial_design.dir = {analysis_dir};
matlabbatch{1}.spm.stats.factorial_design.des.t1.scans = mean_scans;
matlabbatch{1}.spm.stats.factorial_design.cov = struct('c', {}, 'cname', {}, 'iCFI', {}, 'iCC', {});
matlabbatch{1}.spm.stats.factorial_design.multi_cov = struct('files', {}, 'iCFI', {}, 'iCC', {});
matlabbatch{1}.spm.stats.factorial_design.masking.tm.tm_none = 1;
matlabbatch{1}.spm.stats.factorial_design.masking.im = 1;
matlabbatch{1}.spm.stats.factorial_design.masking.em = {''};
matlabbatch{1}.spm.stats.factorial_design.globalc.g_omit = 1;
matlabbatch{1}.spm.stats.factorial_design.globalm.gmsca.gmsca_no = 1;
matlabbatch{1}.spm.stats.factorial_design.globalm.glonorm = 1;

matlabbatch{2}.spm.stats.fmri_est.spmmat = {fullfile(analysis_dir, 'SPM.mat')};
matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

matlabbatch{3}.spm.stats.con.spmmat = {fullfile(analysis_dir, 'SPM.mat')};
matlabbatch{3}.spm.stats.con.delete = 1;
matlabbatch{3}.spm.stats.con.consess{1}.tcon.name = sprintf('%s (%s) mean across texts positive', modulationName, modulationLabel);
matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = 1;
matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
matlabbatch{3}.spm.stats.con.consess{2}.tcon.name = sprintf('%s (%s) mean across texts negative', modulationName, modulationLabel);
matlabbatch{3}.spm.stats.con.consess{2}.tcon.weights = -1;
matlabbatch{3}.spm.stats.con.consess{2}.tcon.sessrep = 'none';

fprintf('Running cross-text second-level analysis with %d complete subjects\n', numel(mean_scans));
run_spm_second_level_batch(matlabbatch, analysis_dir);
fprintf('Finished cross-text second-level analysis: %s\n', analysis_dir);
close all force;
end

function mean_image_from_paths(image_paths, out_path)
if isempty(image_paths)
    error('image_paths is empty');
end

V = spm_vol(char(image_paths));
Y = spm_read_vols(V);

sum_img = zeros(size(Y, 1), size(Y, 2), size(Y, 3));
count_img = zeros(size(Y, 1), size(Y, 2), size(Y, 3));

for idx = 1:size(Y, 4)
    current_img = Y(:, :, :, idx);
    valid_mask = ~isnan(current_img);
    sum_img(valid_mask) = sum_img(valid_mask) + current_img(valid_mask);
    count_img(valid_mask) = count_img(valid_mask) + 1;
end

mean_img = zeros(size(sum_img));
nonzero_mask = count_img > 0;
mean_img(nonzero_mask) = sum_img(nonzero_mask) ./ count_img(nonzero_mask);
mean_img(~nonzero_mask) = 0;

Vout = V(1);
Vout.fname = out_path;
spm_write_vol(Vout, mean_img);
end

function clear_spm_second_level_dir(target_dir)
patterns = {'SPM.mat', 'beta_*.nii', 'con_*.nii', 'ess_*.nii', 'mask.nii', ...
    'ResMS.nii', 'RPV.nii', 'spmT_*.nii', 'spmF_*.nii', 'resels*', 'ResI_*.nii'};

for idx = 1:numel(patterns)
    matches = dir(fullfile(target_dir, patterns{idx}));
    for matchIdx = 1:numel(matches)
        match_path = fullfile(matches(matchIdx).folder, matches(matchIdx).name);
        if ~matches(matchIdx).isdir
            delete(match_path);
        end
    end
end
end
