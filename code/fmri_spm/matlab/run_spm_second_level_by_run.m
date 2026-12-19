function run_spm_second_level_by_run(firstLevelRoot, outputRoot, taskName, runIndices, modulationName, spmPath)
% run_spm_second_level_by_run
% Build one-sample t-tests in SPM for each run-specific modulation contrast.
%
% Usage:
%   run_spm_second_level_by_run('REPLACE_ME_DATA_ROOT/fmri/glm_results_spm6_dwell/GLM', ...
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

manifest_dir = fullfile(outputRoot, sprintf('%s_%s_by_run_manifest', taskName, modulationName));
if ~exist(manifest_dir, 'dir')
    mkdir(manifest_dir);
end
write_modulation_metadata(manifest_dir, modulationName);
writetable(summary.table, fullfile(manifest_dir, 'contrast_manifest.csv'));
writetable(summary.debug_table, fullfile(manifest_dir, 'contrast_debug.csv'));

if ~any(~cellfun(@isempty, summary.contrast_paths(:)))
    error('No valid %s contrast images found. Check %s and verify MODULATION_NAME matches first-level contrast names.', ...
        modulationName, fullfile(manifest_dir, 'contrast_debug.csv'));
end

for runPos = 1:numel(runIndices)
    runIdx = runIndices(runPos);
    valid_mask = ~cellfun(@isempty, summary.contrast_paths(:, runPos));
    scans = summary.contrast_paths(valid_mask, runPos);
    subject_ids = summary.subject_ids(valid_mask);

    if numel(scans) < 2
        warning('Skipping run %d: only %d subject(s) with valid contrasts', runIdx, numel(scans));
        continue;
    end

    out_dir = fullfile(outputRoot, sprintf('%s_%s_run%02d_onesample', taskName, modulationName, runIdx));
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end
    clear_spm_second_level_dir(out_dir);
    write_modulation_metadata(out_dir, modulationName);
    validate_spm_image_geometry(scans, subject_ids, ...
        fullfile(out_dir, 'image_geometry.csv'));

    matlabbatch = {};
    matlabbatch{1}.spm.stats.factorial_design.dir = {out_dir};
    matlabbatch{1}.spm.stats.factorial_design.des.t1.scans = scans;
    matlabbatch{1}.spm.stats.factorial_design.cov = struct('c', {}, 'cname', {}, 'iCFI', {}, 'iCC', {});
    matlabbatch{1}.spm.stats.factorial_design.multi_cov = struct('files', {}, 'iCFI', {}, 'iCC', {});
    matlabbatch{1}.spm.stats.factorial_design.masking.tm.tm_none = 1;
    matlabbatch{1}.spm.stats.factorial_design.masking.im = 1;
    matlabbatch{1}.spm.stats.factorial_design.masking.em = {''};
    matlabbatch{1}.spm.stats.factorial_design.globalc.g_omit = 1;
    matlabbatch{1}.spm.stats.factorial_design.globalm.gmsca.gmsca_no = 1;
    matlabbatch{1}.spm.stats.factorial_design.globalm.glonorm = 1;

    matlabbatch{2}.spm.stats.fmri_est.spmmat = {fullfile(out_dir, 'SPM.mat')};
    matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

    matlabbatch{3}.spm.stats.con.spmmat = {fullfile(out_dir, 'SPM.mat')};
    matlabbatch{3}.spm.stats.con.delete = 1;
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.name = sprintf('%s (%s) run %02d positive', modulationName, modulationLabel, runIdx);
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = 1;
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.name = sprintf('%s (%s) run %02d negative', modulationName, modulationLabel, runIdx);
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.weights = -1;
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.sessrep = 'none';

    fprintf('Running second-level one-sample t-test for run %02d with %d subjects\n', runIdx, numel(scans));
    run_spm_second_level_batch(matlabbatch, out_dir);
    fprintf('Finished second-level one-sample t-test for run %02d: %s\n', runIdx, out_dir);
    close all force;

    run_table = table(subject_ids, scans, 'VariableNames', {'subject_id', 'con_path'});
    writetable(run_table, fullfile(out_dir, 'included_subjects.csv'));
end
fprintf('Finished all run-wise second-level analyses\n');
close all force;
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
