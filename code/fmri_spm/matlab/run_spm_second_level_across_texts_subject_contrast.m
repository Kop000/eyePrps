function run_spm_second_level_across_texts_subject_contrast(firstLevelRoot, outputRoot, taskName, runIndices, modulationName, spmPath)
% run_spm_second_level_across_texts_subject_contrast
% Build a cross-text second-level analysis by creating one within-subject
% first-level contrast that equally weights the run-wise modulation
% regressors, then running a one-sample t-test across subjects.
%
% This keeps the summary-statistic analysis inside the subject-level SPM
% model rather than averaging existing contrast images on disk.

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

spm_mat_files = dir(fullfile(firstLevelRoot, 'sub-*', taskName, 'SPM.mat'));
if isempty(spm_mat_files)
    error('No SPM.mat files found under %s', firstLevelRoot);
end
modulationLabel = get_modulation_label(modulationName);

analysis_dir = fullfile(outputRoot, sprintf('%s_%s_across_texts_subject_contrast', taskName, modulationName));
if ~exist(analysis_dir, 'dir')
    mkdir(analysis_dir);
end
clear_spm_second_level_dir(analysis_dir);
write_modulation_metadata(analysis_dir, modulationName);

subject_ids = {};
con_paths = {};
manifest_rows = {};
contrast_name = sprintf('%s (%s) mean across texts within subject', modulationName, modulationLabel);

for subjIdx = 1:numel(spm_mat_files)
    spm_mat_path = fullfile(spm_mat_files(subjIdx).folder, spm_mat_files(subjIdx).name);
    subject_dir = fileparts(spm_mat_files(subjIdx).folder);
    [~, subject_id] = fileparts(subject_dir);

    spm_load = load(spm_mat_path, 'SPM');
    if ~isfield(spm_load, 'SPM') || ~isfield(spm_load.SPM, 'xX') || ~isfield(spm_load.SPM.xX, 'name')
        warning('Skipping %s: missing design names', spm_mat_path);
        continue;
    end

    [weights, matched_regressors, matched_runs] = build_within_subject_weights(spm_load.SPM.xX.name, runIndices, modulationName);
    has_all_runs = numel(matched_runs) == numel(runIndices);
    if ~has_all_runs
        warning('Skipping %s: matched runs %s for %s', subject_id, mat2str(matched_runs), modulationName);
        manifest_rows(end + 1, :) = {subject_id, spm_mat_path, '', false, strjoin(matched_regressors, ' | '), mat2str(matched_runs)}; %#ok<AGROW>
        continue;
    end

    con_path = ensure_subject_contrast(spm_mat_path, contrast_name, weights);
    subject_ids{end + 1, 1} = subject_id; %#ok<AGROW>
    con_paths{end + 1, 1} = con_path; %#ok<AGROW>
    manifest_rows(end + 1, :) = {subject_id, spm_mat_path, con_path, true, strjoin(matched_regressors, ' | '), mat2str(matched_runs)}; %#ok<AGROW>
end

if numel(con_paths) < 2
    error('Need at least 2 subjects with complete run coverage for subject-level across-text contrast analysis');
end

manifest_table = cell2table(manifest_rows, 'VariableNames', ...
    {'subject_id', 'spm_mat_path', 'con_path', 'has_all_runs', 'matched_regressors', 'matched_runs'});
writetable(manifest_table, fullfile(analysis_dir, 'included_subjects_subject_contrast.csv'));
validate_spm_image_geometry(con_paths, subject_ids, ...
    fullfile(analysis_dir, 'image_geometry.csv'));

matlabbatch = {};
matlabbatch{1}.spm.stats.factorial_design.dir = {analysis_dir};
matlabbatch{1}.spm.stats.factorial_design.des.t1.scans = con_paths;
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
matlabbatch{3}.spm.stats.con.consess{1}.tcon.name = sprintf('%s (%s) across texts positive', modulationName, modulationLabel);
matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = 1;
matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
matlabbatch{3}.spm.stats.con.consess{2}.tcon.name = sprintf('%s (%s) across texts negative', modulationName, modulationLabel);
matlabbatch{3}.spm.stats.con.consess{2}.tcon.weights = -1;
matlabbatch{3}.spm.stats.con.consess{2}.tcon.sessrep = 'none';

fprintf('Running subject-level across-text second-level analysis with %d complete subjects\n', numel(con_paths));
run_spm_second_level_batch(matlabbatch, analysis_dir);
fprintf('Finished subject-level across-text second-level analysis: %s\n', analysis_dir);
close all force;
end

function [weights, matched_regressors, matched_runs] = build_within_subject_weights(regressorNames, runIndices, modulationName)
if ~iscell(regressorNames)
    regressorNames = cellstr(regressorNames);
end

weights = zeros(1, numel(regressorNames));
matched_regressors = {};
matched_runs = [];
pattern = [regexptranslate('escape', lower(modulationName)), '(?!\d)'];

for runPos = 1:numel(runIndices)
    runIdx = runIndices(runPos);
    run_tag = sprintf('Sn(%d)', runIdx);
    matched_idx = [];
    for regIdx = 1:numel(regressorNames)
        reg_name = char(regressorNames{regIdx});
        if contains(reg_name, run_tag) && ~isempty(regexp(lower(reg_name), pattern, 'once'))
            matched_idx(end + 1) = regIdx; %#ok<AGROW>
        end
    end

    if isempty(matched_idx)
        continue;
    end
    if numel(matched_idx) > 1
        warning('Multiple modulation regressors found for run %d (%s); taking first match', runIdx, modulationName);
    end

    selected_idx = matched_idx(1);
    weights(selected_idx) = 1;
    matched_regressors{end + 1, 1} = char(regressorNames{selected_idx}); %#ok<AGROW>
    matched_runs(end + 1, 1) = runIdx; %#ok<AGROW>
end

if any(weights)
    weights = weights ./ sum(weights);
end
end

function con_path = ensure_subject_contrast(spmMatPath, contrastName, weights)
spm_load = load(spmMatPath, 'SPM');
if isfield(spm_load.SPM, 'xCon') && ~isempty(spm_load.SPM.xCon)
    existing_names = arrayfun(@(x) char(x.name), spm_load.SPM.xCon, 'UniformOutput', false);
    matched = find(strcmp(existing_names, contrastName), 1, 'first');
    if ~isempty(matched)
        con_path = resolve_contrast_path(fileparts(spmMatPath), spm_load.SPM.xCon(matched).Vcon.fname);
        if exist(con_path, 'file')
            return;
        end
    end
end

contrast_batch = {};
contrast_batch{1}.spm.stats.con.spmmat = {spmMatPath};
contrast_batch{1}.spm.stats.con.delete = 0;
contrast_batch{1}.spm.stats.con.consess{1}.tcon.name = contrastName;
contrast_batch{1}.spm.stats.con.consess{1}.tcon.weights = weights;
contrast_batch{1}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
spm_jobman('run', contrast_batch);

spm_load = load(spmMatPath, 'SPM');
existing_names = arrayfun(@(x) char(x.name), spm_load.SPM.xCon, 'UniformOutput', false);
matched = find(strcmp(existing_names, contrastName), 1, 'first');
if isempty(matched)
    error('Failed to create or recover contrast %s in %s', contrastName, spmMatPath);
end
con_path = resolve_contrast_path(fileparts(spmMatPath), spm_load.SPM.xCon(matched).Vcon.fname);
if ~exist(con_path, 'file')
    error('Contrast image missing after creation: %s', con_path);
end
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

function contrast_path = resolve_contrast_path(spm_folder, fname)
fname = char(fname);
if startsWith(fname, filesep) || ~isempty(regexp(fname, '^[A-Za-z]:[\\/]', 'once'))
    contrast_path = fname;
else
    contrast_path = fullfile(spm_folder, fname);
end
end
