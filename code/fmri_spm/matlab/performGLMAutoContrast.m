% GLM Analysis Script for fMRI Data using SPM
%
% This script performs a General Linear Model (GLM) analysis on fMRI data that has been preprocessed using fMRIprep and
% is organized in BIDS format. It is designed to run in MATLAB using SPM, specifically for researchers who may be
% unfamiliar with SPM scripting but have fMRI data analysis needs. The script follows standard steps for GLM setup,
% specification, estimation, and contrast definition, which are essential in understanding task-related brain activity.
%
% Overview of What This Script Does:
% - Sets up paths and parameters.
% - Loads event and confound data for each run and prepares it for GLM analysis.
% - Specifies the GLM parameters, including timing, high-pass filter, and basis function.
% - Runs model specification and estimation to fit the GLM to the fMRI data.
% - Defines contrasts to test specific hypotheses.
% - Saves the final model and a copy of this script for future reference.
%
% Steps in this Script:
% 1. **Set Parameters**: Define paths to data, fMRI timing parameters, selected tasks, contrasts, and subjects.
% 2. **Load Events and Confounds**: Each run`s event (trial timing) and confound (noise regressors) data are loaded
%    from BIDS-compliant TSV and JSON files produced by fMRIprep. This prepares each run for GLM analysis.
% 3. **SPM Model Specification**: Sets up a structure (called`matlabbatch`) that stores all necessary parameters
%    for defining the GLM model. Each parameter here mirrors options in the SPM GUI.
% 4. **Run Model Specification and Estimation**: Once all parameters are set in`matlabbatch`, we run batches 1
%    and 2. Batch 1 specifies the model, and batch 2 estimates the model using the data and settings we've defined.
% 5. **Check SPM.mat File**: Verifies the existence of the SPM.mat file after running the model, confirming the
%    model specification and estimation steps were successful.
% 6. **Define and Run Contrasts**: Sets up contrasts based on hypotheses about brain activity, applies them, and
%    stores results. This is done in batch 3.
% 7. **Save Script**: Saves a copy of this script in the output folder for reproducibility and future reference.

% Working with matlabbatch and SPM Batches:
% - `matlabbatch` is a structure used by SPM to store each step of an analysis, organized as separate fields for 
%   each processing stage (e.g., model specification, model estimation, contrast definition). Each entry in 
%   `matlabbatch` corresponds to a batch operation you could run manually in the SPM GUI. SPM's batch system is 
%   powerful because it allows us to set parameters programmatically in a way that is identical to the GUI.
% - **Setting Parameters**: Each field in `matlabbatch` represents a setting or action, matching options in the 
%   SPM GUI. For example, in this script, `matlabbatch{1}.spm.stats.fmri_spec.timing.RT` corresponds to setting 
%   the Repetition Time (RT) in the SPM GUI.
% - **Retrieving GUI Code**: To see the code for any parameter set in the SPM GUI, configure the GUI settings and 
%   then select **File > Save Batch and Script**. SPM will generate MATLAB code that mirrors the GUI settings, 
%   which you can use to understand how `matlabbatch` fields align with GUI options.
%
% Understanding SPM Batches and Sessions:
% - In SPM, **sessions** represent individual runs in a study. Each run (session) is specified separately within 
%   `matlabbatch`, which enables you to specify different conditions or timing settings per run if necessary.
% - We use indexing within `matlabbatch` to indicate which session or contrast we're defining. For instance, 
%   `matlabbatch{1}.spm.stats.fmri_spec.sess(runIdx).scans` refers to the scans (images) in session `runIdx`.
%
% How SPM Executes Batches:
% - SPM uses a deferred execution approach: parameters are specified first by configuring `matlabbatch`, and 
%   then `spm_jobman('run', matlabbatch)` initiates all specified processing steps in sequence, similar to 
%   clicking "Run" in the GUI. In this script, we define `matlabbatch` elements in sequence (batches 1 to 3) 
%   and run them together in one command to automate the workflow.
%
% Assumptions about Input Data:
% - Data must be preprocessed using fMRIprep and follow the BIDS format.
% - Event files (in TSV format) must adhere to BIDS specifications.
% - Confound files (in JSON and TSV formats) must adhere to fMRIprep output standards.
%
% Requirements:
% - SPM12 (or a compatible version) must be installed and added to the MATLAB path.
%
% This script automates the process typically done in the SPM GUI.

% Parameters:
% - selectedSubjectsList: List of subject IDs to include in the analysis. Can be a list of integers or '*' to include all subjects.
% - selectedRuns: List of run numbers to include in the analysis. Can be a list of integers or '*' to include all runs.
% - selectedTasks: Structure array with information about the task(s) to analyze.
%     Each task must have the following fields:
%     - name: String. The name of the task.
%     - contrasts: Cell array of strings. The name(s) of the contrast(s).
%     - weights: Cell array of structs. The weights for the contrast(s).
%     - smoothBool: Boolean. Whether to smooth the data before the GLM.
%
% Example of defining tasks, weights, and contrasts:
% selectedTasks(1).name = 'loc';
% selectedTasks(1).contrasts = {'Faces > Objects', 'Objects > Scrambled', 'Scenes > Objects'};
% selectedTasks(1).weights(1) = struct('Faces', 1, 'Objects', -1, 'Scrambled', 0, 'Scenes', 0);
% selectedTasks(1).weights(2) = struct('Faces', 0, 'Objects', 1, 'Scrambled', -1, 'Scenes', 0);
% selectedTasks(1).weights(3) = struct('Faces', 0, 'Objects', -1, 'Scrambled', 0, 'Scenes', 1);
% selectedTasks(1).smoothBool = false;
%
% Paths:
% - fmriprepRoot: Path to the root folder of the fMRIprep output.
% - BIDSRoot: Path to the root folder of the BIDS dataset.
% - outRoot: Path to the output root folder for the analysis results.
%
% Preprocessing Options (uses fMRIprep confounds table):
% - pipeline: Denoising pipeline strategy for SPM confound regression.
%     It should be a cell array of strings specifying the strategies to use.
%     Possible strategies:
%         HMP - Head motion parameters (6,12,24)
%         GS - Brain mask global signal (1,2,4)
%         CSF_WM - CSF and WM masks global signal (2,4,8)
%         aCompCor - aCompCor (10,50)
%         MotionOutlier - motion outliers FD > 0.5, DVARS > 1.5, non-steady volumes
%         Cosine - Discrete cosine-basis regressors (low frequencies) -> HPF
%         FD - Raw framewise displacement
%         Null - Returns a blank data frame
%
% Example:
% pipeline = {'HMP-6','FD'};
% This selects the 6 head motion parameters, the global signal, and the raw Framewise Displacement value.
%
% Author: Andrea Ivan Costantino
% Date: 5 July 2023

% This section of the script defines parameters and settings necessary for a GLM analysis in SPM, using fMRI data
% preprocessed with fMRIPrep. We first set up the required paths, select specific subjects, tasks, and contrasts, 
% and define analysis parameters like repetition time and timing information. The final block iterates through 
% subjects and tasks, setting up each run of the GLM and checking for the existence of the required data before
% beginning the analysis. This setup ensures a consistent pipeline for different subjects and tasks.

function performGLMAutoContrast(subject_id)
try
    spm('CmdLine', 1);  % 强制 SPM 使用命令行而非 GUI
    fprintf('Spm 设置为命令行模式\n');
catch
    warning('无法设置 SPM 命令行模式');
end

function tf = hasModulationsField(events_struct)
    if istable(events_struct)
        tf = ismember('modulations', events_struct.Properties.VariableNames);
    else
        tf = isfield(events_struct, 'modulations');
    end
end

function scans = harmonizeScanOrientations(scans)
    % SPM requires every scan in a multi-session model to have the same
    % dimensions and affine matrix. fMRIPrep outputs can occasionally differ
    % by tiny floating-point header values even when they share one space.
    if isempty(scans)
        return;
    end

    reference = spm_vol(scans{1});
    reference_dim = reference.dim;
    reference_mat = reference.mat;
    orientation_tolerance = 1e-3;

    for scanIdx = 2:numel(scans)
        current = spm_vol(scans{scanIdx});
        if ~isequal(current.dim, reference_dim)
            error(['NIfTI dimensions differ across GLM scans.\nReference: %s dim=%s\n' ...
                'Current: %s dim=%s'], scans{1}, mat2str(reference_dim), ...
                scans{scanIdx}, mat2str(current.dim));
        end

        mat_difference = max(abs(current.mat(:) - reference_mat(:)));
        if mat_difference > orientation_tolerance
            error(['NIfTI orientations genuinely differ across GLM scans ' ...
                '(max affine difference %.6g).\nReference: %s\nCurrent: %s\n' ...
                'Check that every run uses the same fMRIPrep space and resolution.'], ...
                mat_difference, scans{1}, scans{scanIdx});
        end
    end
end

% Initialize parameters based on input arguments

%% PARAMETERS

% Define the space of the images ('T1w' or 'MNI'); in this case, we use MNI space at 2mm resolution.
niftiSpace = 'MNI152NLin2009cAsym_res-2';

% Define the root directory for the BIDS dataset (where the data is stored).
BIDSRoot = 'REPLACE_ME_PROJECT_ROOT/fmri/l2_scores_final_main_prp_probability/'; %your events files path

% Define paths relative to the BIDS root:
fmriprepRoot = 'REPLACE_ME_PROJECT_ROOT/fmri/preprocessed/'; % Path to fMRIprep output data.
outRoot = 'REPLACE_ME_DATA_ROOT/fmri/glm_prp_probability_final_main/'; % Directory for storing analysis results.
tempDir = 'REPLACE_ME_DATA_ROOT/fmri/temp/'; % Temporary storage for intermediate files.

envBIDSRoot = getenv('SPM_BIDS_ROOT');
if ~isempty(envBIDSRoot)
    BIDSRoot = envBIDSRoot;
end
envOutRoot = getenv('SPM_OUT_ROOT');
if ~isempty(envOutRoot)
    outRoot = envOutRoot;
end
smoothFwhmText = getenv('SPM_SMOOTH_FWHM');
if isempty(smoothFwhmText)
    smoothFwhm = 4;
else
    smoothFwhm = str2double(smoothFwhmText);
end
if ~isfinite(smoothFwhm) || smoothFwhm <= 0
    error('SPM_SMOOTH_FWHM must be a positive number, got: %s', smoothFwhmText);
end
smoothCacheTag = sprintf('fwhm%gmm', smoothFwhm);
fprintf('BIDS root: %s\n', BIDSRoot);
fprintf('GLM output root: %s\n', outRoot);

% Define fMRI timing parameters.
RT = 0.4;           % Repetition time (TR) in seconds, the time between consecutive volume acquisitions.
fmri_t = 30;      % Microtime resolution (number of slices).
fmri_t0 = fmri_t / 2;     % Microtime onset (reference slice for alignment).

% Define the subjects and runs to include in the analysis.
% Use the passed subject_id parameter
selectedSubjectsList = subject_id; % [1,2].
selectedRuns = '*'; % Runs to include, with '*' indicating all available runs.

% Define tasks for GLM analysis.
% Each task contains fields: name, contrasts, weights, and smoothBool.
% Reading Task: Single task with 5 runs
selectedTasks(1).name = 'read'; % Name of task as used in BIDS for reading task.
% We ll detect conditions automatically from events files
selectedTasks(1).contrasts = []; % Contrasts will be determined by detected conditions
selectedTasks(1).weights = []; % Weights will be determined by detected conditions
selectedTasks(1).smoothBool = true; % Apply smoothing before GLM for this task.

% Note: This will run GLM on your 5 reading runs and detect any activation patterns

% Specify confound regressors to include in the GLM.
pipeline = {'HMP-6','FD'}; % Use head motion parameters, global signal, and framewise displacement.
% Find folders for each subject based on the selected subjects list.
sub_paths = findSubjectsFolders(fmriprepRoot, selectedSubjectsList);

%% RUN THE GLM FOR EACH SUBJECT AND TASK

% Loop through each subject in the list.
for sub_path_idx = 1:length(sub_paths)

    % Loop through each defined task for analysis.
    for selected_task_idx = 1:length(selectedTasks)

        %% SUBJECT AND TASK INFO

        % Get the current task details (name, contrasts, smoothing preference).
        selectedTask = selectedTasks(selected_task_idx).name; % Task name.
        contrasts = selectedTasks(selected_task_idx).contrasts; % Task contrasts.
        smoothBool = selectedTasks(selected_task_idx).smoothBool; % Boolean: smooth images before GLM?

        % Extract the subject ID from the folder name (formatted as 'sub-01').
        subPath = sub_paths(sub_path_idx);
        subName = subPath.name; % e.g., 'sub-01'
        sub_id = strsplit(subName,'-'); % Splits 'sub-01' into {'sub', '01'}
        selectedSub = str2double(sub_id{2}); % Extracts and converts the subject ID to a number.

        % Define the output path for storing GLM results for this subject and task.
        outPath = fullfile(outRoot, 'GLM', subName, selectedTask);

        % Define paths to the functional data for this subject.
        funcPathSub = fullfile(fmriprepRoot, subName, 'func'); % Functional data path.
        bidsPathSub = fullfile(BIDSRoot, subName, 'func'); % BIDS formatted path.

        % Check if the specified task exists in the subject's data.
        files = dir(funcPathSub); % List files in the functional data directory.
        fileNames = {files.name}; % Extract file names.
        containsTask = any(contains(fileNames, ['task-', selectedTask])); % Check for the task in file names.

        % If the task is missing for this subject, skip to the next iteration.
        if ~containsTask
            warning(['Task ', selectedTask, ' not found for ' subName ' in ' funcPathSub '. Skipping...']);
            continue;
        end

        % Print a status update showing the subject and task being processed.
        fprintf('############################### \n# STEP: running %s - %s #\n############################### \n', subName, selectedTask);

        % This first section finds and loads the event and confound files for each run, based on selections specified earlier. 
        % We retrieve and organize the event data (which includes onset times and durations) and confound data 
        % (like motion parameters or physiological noise) for each run of a task. These inputs are essential for setting up the 
        % GLM model, as they provide information needed for modeling the BOLD signal in relation to task events and controlling 
        % for noise.

        %% FIND AND LOAD EVENTS AND CONFOUNDS FROM FMRIPREP FOLDER

        % Retrieve event and confound files for selected runs.
        if ismember('*', selectedRuns)
            % If '*' is specified, include all available runs for this subject and task.
            eventsTsvFiles = dir(fullfile(bidsPathSub, strcat(subName, '_task-', selectedTask, '_run-*_events.tsv')));
            json_confounds_files = dir(fullfile(funcPathSub, strcat(subName, '_task-', selectedTask, '_run-*_desc-confounds_timeseries.json')));
            tsv_confounds_files = dir(fullfile(funcPathSub, strcat(subName, '_task-', selectedTask, '_run-*_desc-confounds_timeseries.tsv')));
        else
            % Include only the specific runs listed in `selectedRuns`.
            eventsTsvFiles = arrayfun(@(x) dir(fullfile(bidsPathSub, strcat(subName, '_task-', selectedTask, '_run-', sprintf('%01d', x), '_events.tsv'))), selectedRuns, 'UniformOutput', true);
            json_confounds_files = arrayfun(@(x) dir(fullfile(funcPathSub, strcat(subName, '_task-', selectedTask, '_run-', sprintf('%01d', x), '_events.json'))), selectedRuns, 'UniformOutput', true);
            tsv_confounds_files = arrayfun(@(x) dir(fullfile(funcPathSub, strcat(subName, '_task-', selectedTask, '_run-', sprintf('%01d', x), '_events.tsv'))), selectedRuns, 'UniformOutput', true);
        end

        % Sort the retrieved files alphabetically by name for consistent ordering.
        eventsTsvFiles = table2struct(sortrows(struct2table(eventsTsvFiles), 'name'));
        json_confounds_files = table2struct(sortrows(struct2table(json_confounds_files), 'name'));
        tsv_confounds_files = table2struct(sortrows(struct2table(tsv_confounds_files), 'name'));

        % Allow partial missing runs: warn here and decide per-run whether to skip.
        if ~(numel(eventsTsvFiles) == numel(json_confounds_files) && numel(json_confounds_files) == numel(tsv_confounds_files))
            warning('Mismatch in number of TSV events (%d), TSV confounds (%d), and JSON confounds (%d) files in %s. Missing-file runs will be skipped.', ...
                numel(eventsTsvFiles), numel(tsv_confounds_files), numel(json_confounds_files), funcPathSub);
        end

        % ========== 逐 Run 处理：每个 run 独立建立模型、运行、清理 ==========
        clearvars matlabbatch
        if ~exist(outPath, 'dir')
            [mkdirOK, mkdirMessage] = mkdir(outPath);
            if ~mkdirOK
                error('Could not create GLM output directory %s: %s', outPath, mkdirMessage);
            end
        end
        writeTestPath = fullfile(outPath, sprintf('.write_test_%d', feature('getpid')));
        writeTestFID = fopen(writeTestPath, 'w');
        if writeTestFID == -1
            error('GLM output directory is not writable: %s', outPath);
        end
        fclose(writeTestFID);
        delete(writeTestPath);
        fprintf('Verified writable GLM output directory: %s\n', outPath);

        spmMatPath = fullfile(outPath, 'SPM.mat');
        if exist(spmMatPath, 'file')
            fprintf('SPM.mat file already exists, skipping task: %s\n', spmMatPath);
            continue;
        end

        matlabbatch{1}.spm.stats.fmri_spec.dir = cellstr(outPath); % Directory where SPM output will be saved.
        matlabbatch{1}.spm.stats.fmri_spec.timing.units = 'secs'; % Units for event timing (set to seconds).
        matlabbatch{1}.spm.stats.fmri_spec.timing.RT = RT; % Repetition time (TR) defines time between successive scans.
        matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t = fmri_t; % Microtime resolution - number of time bins within one TR.
        matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t0 = fmri_t0; % Microtime onset (reference slice for alignment).
        matlabbatch{1}.spm.stats.fmri_spec.fact = struct('name', {}, 'levels', {}); % No factorial design applied here.
        matlabbatch{1}.spm.stats.fmri_spec.bases.hrf.derivs = [0 0]; % Canonical HRF without derivatives (time/dispersion).
        matlabbatch{1}.spm.stats.fmri_spec.volt = 1; % Volterra interactions disabled (linear model).
        matlabbatch{1}.spm.stats.fmri_spec.global = 'None'; % No global normalization applied.
        matlabbatch{1}.spm.stats.fmri_spec.mthresh = 0.8; % Masking threshold excludes voxels below 80% of mean signal.
        matlabbatch{1}.spm.stats.fmri_spec.mask = {''}; % No explicit mask specified.
        matlabbatch{1}.spm.stats.fmri_spec.cvi = 'AR(1)'; % AR(1) autocorrelation correction for temporal dependencies.

        matlabbatch{2}.spm.stats.fmri_est.spmmat(1) = cfg_dep('fMRI model specification: SPM.mat File', ...
            substruct('.','val', '{}',{1}, '.','val', '{}',{1}, '.','val', '{}',{1}), substruct('.','spmmat'));
        matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0; % Do not save residuals.
        matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1; % Use classical estimation method (ReML).

        sessionIdx = 0;
        sessionData = struct('scans', {}, 'hpf', {}, 'events_struct', {}, 'confounds_array', {});
        for runIdx = 1:numel(eventsTsvFiles)
            % Load event information into a structure compatible with SPM.
            events_struct = eventsBIDS2SPM(fullfile(eventsTsvFiles(runIdx).folder, eventsTsvFiles(runIdx).name));
            selectedRun = findRunSubstring(eventsTsvFiles(runIdx).name);
            fprintf('=== DEBUG events_struct ===\n');
            fprintf('Fields: %s\n', strjoin(fieldnames(events_struct), ', '));
            fprintf('Conditions: %d\n', length(events_struct.names));

            for cond_id = 1:length(events_struct.names)
                fprintf('\nCondition %d: %s\n', cond_id, events_struct.names{cond_id});
                onset_count = length(events_struct.onsets{cond_id});
                fprintf('  onset count: %d\n', onset_count);
                fprintf('  duration count: %d\n', length(events_struct.durations{cond_id}));
                mod_preview = events_struct.modulations{cond_id};
                if isempty(mod_preview)
                    fprintf('  modulation count: 0\n');
                else
                    fprintf('  modulation count: %d x %d\n', size(mod_preview, 1), size(mod_preview, 2));
                    mod_counts = sum(~isnan(mod_preview), 1);
                    if any(mod_counts ~= onset_count)
                        error('modulation count mismatch (%s, onsets=%d)', ...
                            mat2str(mod_counts), onset_count);
                    else
                        fprintf('  modulation counts OK (%s)\n', mat2str(mod_counts));
                    end
                end
            end
            fprintf('=== END DEBUG ===\n\n');
            fprintf('## STEP: TASK %s - %s\n', selectedTask, selectedRun)

            fprintf('Checking Events for NaN...\n');
            eventsHasNaN = false;
            for cond_id = 1:length(events_struct.names)
                cond_name = events_struct.names{cond_id};
                onset = events_struct.onsets{cond_id};
                duration = events_struct.durations{cond_id};

                if any(isnan(onset))
                    eventsHasNaN = true;
                    nan_count = sum(isnan(onset));
                    valid_indices = ~isnan(onset);
                    if all(isnan(onset))
                        fprintf('  %s: onset all NaN, dropping condition\n', cond_name);
                        events_struct.names(cond_id) = [];
                        events_struct.onsets(cond_id) = [];
                        events_struct.durations(cond_id) = [];
                        if hasModulationsField(events_struct) && ~isempty(events_struct.modulations) && cond_id <= length(events_struct.modulations)
                            events_struct.modulations(cond_id) = [];
                        end
                        cond_id = cond_id - 1;
                        continue;
                    else
                        events_struct.onsets{cond_id} = onset(valid_indices);
                        events_struct.durations{cond_id} = duration(valid_indices);
                        mod_temp = events_struct.modulations{cond_id};
                        if ~isempty(mod_temp)
                            events_struct.modulations{cond_id} = mod_temp(valid_indices, :);
                        else
                            events_struct.modulations{cond_id} = mod_temp;
                        end
                        fprintf('  %s: removed %d onset NaN rows\n', cond_name, nan_count);
                    end
                end

                duration = events_struct.durations{cond_id};
                if any(isnan(duration))
                    eventsHasNaN = true;
                    nan_count = sum(isnan(duration));
                    valid_indices = ~isnan(duration);
                    if all(isnan(duration))
                        fprintf('  %s: duration all NaN, dropping condition\n', cond_name);
                        events_struct.names(cond_id) = [];
                        events_struct.onsets{cond_id} = [];
                        events_struct.durations(cond_id) = [];
                        if hasModulationsField(events_struct)
                            events_struct.modulations(cond_id) = [];
                        end
                        cond_id = cond_id - 1;
                        continue;
                    else
                        onset = events_struct.onsets{cond_id};
                        events_struct.onsets{cond_id} = onset(valid_indices);
                        events_struct.durations{cond_id} = duration(valid_indices);
                        mod_temp = events_struct.modulations{cond_id};
                        if ~isempty(mod_temp)
                            events_struct.modulations{cond_id} = mod_temp(valid_indices, :);
                        else
                            events_struct.modulations{cond_id} = mod_temp;
                        end
                        fprintf('  %s: removed %d duration NaN rows\n', cond_name, nan_count);
                    end
                end

                if hasModulationsField(events_struct) && cond_id <= length(events_struct.modulations)
                    modulation = events_struct.modulations{cond_id};
                    if ~isempty(modulation) && any(isnan(modulation(:)))
                        eventsHasNaN = true;
                        nan_rows = any(isnan(modulation), 2);
                        nan_count = sum(nan_rows);
                        valid_indices = ~nan_rows;
                        if all(nan_rows)
                            fprintf('  %s: modulation all NaN, dropping condition\n', cond_name);
                            events_struct.names(cond_id) = [];
                            events_struct.onsets{cond_id} = [];
                            events_struct.durations{cond_id} = [];
                            events_struct.modulations{cond_id} = [];
                            cond_id = cond_id - 1;
                            continue;
                        else
                            events_struct.modulations{cond_id} = modulation(valid_indices, :);
                            events_struct.onsets{cond_id} = events_struct.onsets{cond_id}(valid_indices);
                            events_struct.durations{cond_id} = events_struct.durations{cond_id}(valid_indices);
                            fprintf('  %s: removed %d modulation NaN rows\n', cond_name, nan_count);
                        end
                    end
                end
            end
            if ~eventsHasNaN
                fprintf('  Events data have no NaN\n');
            end
            fprintf('\n');

            jsonRows = filterRowsBySubstring(json_confounds_files, selectedRun);
            confoundsRows = filterRowsBySubstring(tsv_confounds_files, selectedRun);
            fprintf('DEBUG: Looking for run: %s\n', selectedRun);
            fprintf('DEBUG: Found %d JSON rows, %d confounds rows\n', length(jsonRows), length(confoundsRows));

            if isempty(jsonRows)
                warning('No JSON file found for run %s (%s). Skipping this run.', selectedRun, subName);
                continue;
            elseif length(jsonRows) > 1
                error('More than one JSON file found for run %s. Found: %d files', selectedRun, length(jsonRows));
            else
                jsonRow = jsonRows{1, :};
            end

            if isempty(confoundsRows)
                warning('No TSV confounds file found for run %s (%s). Skipping this run.', selectedRun, subName);
                continue;
            elseif length(confoundsRows) > 1
                error('More than one TSV confounds file found for run %s. Found: %d files', selectedRun, length(confoundsRows));
            else
                confoundsRow = confoundsRows{1, :};
            end

            jsonFilePath = fullfile(jsonRow.folder, jsonRow.name);
            tsvFilePath = fullfile(confoundsRow.folder, confoundsRow.name);
            confounds_array = fMRIprepConfounds2SPM(jsonFilePath, tsvFilePath, pipeline);

            filePattern = strcat(subName, '_task-', selectedTask, '_', selectedRun, '_space-', niftiSpace, '_desc-preproc_bold');
            niiFileStruct = dir(fullfile(fmriprepRoot, subName, 'func', strcat(filePattern, '.nii')));
            if size(niiFileStruct, 1) > 1
                error('Multiple NIFTI files found for %s.', selectedRun)
            elseif isempty(niiFileStruct)
                niiGzFilePattern = fullfile(funcPathSub, strcat(filePattern, '.nii.gz'));
                niiGzFileStruct = dir(niiGzFilePattern);
                if isempty(niiGzFileStruct)
                    warning('No NIFTI file found for run %s. SKIPPING!', selectedRun)
                    continue
                elseif size(niiGzFileStruct, 1) > 1
                    error('Multiple NIFTI.GZ files found for this run.')
                else
                    niiGzFileString = fullfile(niiGzFileStruct.folder, niiGzFileStruct.name);
                    gunzippedNii = gunzipNiftiFile(niiGzFileString, fullfile(tempDir, 'gunzipped', subName));
                    niiFileStruct = dir(gunzippedNii{1});
                end
            end

            niiFileString = fullfile(niiFileStruct.folder, niiFileStruct.name);
            if smoothBool
                niiFileString = smoothNiftiFile(niiFileString, ...
                    fullfile(tempDir, 'smoothed', smoothCacheTag, subName), smoothFwhm);
            else
                fprintf('SMOOTH: smoothBool set to false for this task. Skipping...\n')
            end

            V = spm_vol(niiFileString);
            num_scans = length(V);
            scans = cell(num_scans, 1);
            for i = 1:num_scans
                scans{i} = sprintf('%s,%d', niiFileString, i);
            end

            num_confounds = height(confounds_array);
            fprintf('  scans=%d, confounds rows=%d\n', num_scans, num_confounds);
            if num_scans ~= num_confounds
                warning('scans (%d) and confounds rows (%d) do not match', num_scans, num_confounds);
                min_len = min(num_scans, num_confounds);
                scans = scans(1:min_len);
                confounds_array = confounds_array(1:min_len, :);
                fprintf('  Truncated scans and confounds to %d time points\n', min_len);
            end

            sessionIdx = sessionIdx + 1;
            sessionData(sessionIdx).scans = scans;
            sessionData(sessionIdx).hpf = 128;
            sessionData(sessionIdx).events_struct = events_struct;
            sessionData(sessionIdx).confounds_array = confounds_array;

            clearvars V scans confounds_array events_struct
            drawnow
            fprintf('Run %d added to batch\n', runIdx);
            fprintf('Run %d memory cleaned\n', runIdx);
        end

        if sessionIdx == 0
            warning('No valid runs found for %s - %s. Skipping batch submission.', subName, selectedTask);
            continue;
        end

        allScans = vertcat(sessionData.scans);
        fprintf('Checking orientation consistency across %d scans...\n', numel(allScans));
        allScans = harmonizeScanOrientations(allScans);
        scanOffset = 0;
        for sessIdx = 1:sessionIdx
            sessionScanCount = numel(sessionData(sessIdx).scans);
            sessionData(sessIdx).scans = allScans(scanOffset + (1:sessionScanCount));
            scanOffset = scanOffset + sessionScanCount;
        end
        fprintf('Scan orientations are consistent.\n');

        for sessIdx = 1:sessionIdx
            matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).scans = sessionData(sessIdx).scans;
            matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).multi = {''};
            matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).multi_reg = {''};
            matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).hpf = sessionData(sessIdx).hpf;
            matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).regress = struct('name', {}, 'val', {});

            for cond_id = 1:length(sessionData(sessIdx).events_struct.names)
                matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).cond(cond_id).name = sessionData(sessIdx).events_struct.names{cond_id};
                matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).cond(cond_id).onset = sessionData(sessIdx).events_struct.onsets{cond_id};
                matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).cond(cond_id).duration = sessionData(sessIdx).events_struct.durations{cond_id};
                matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).cond(cond_id).tmod = 0;
                matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).cond(cond_id).orth = 0;

                has_modulation = false;
                if hasModulationsField(sessionData(sessIdx).events_struct) && ~isempty(sessionData(sessIdx).events_struct.modulations) && cond_id <= length(sessionData(sessIdx).events_struct.modulations)
                    mod_data = sessionData(sessIdx).events_struct.modulations{cond_id};
                    if iscell(mod_data)
                        mod_data = cellfun(@str2double, mod_data);
                    end
                    if isstring(mod_data)
                        mod_data = double(mod_data);
                    end
                    mod_data = double(mod_data);
                    if ~isempty(mod_data) && size(mod_data, 1) == numel(sessionData(sessIdx).events_struct.onsets{cond_id}) && any(~isnan(mod_data(:)))
                        has_modulation = true;
                        for mod_col = 1:size(mod_data, 2)
                            if mod_col == 1
                                mod_name = 'modulation';
                            else
                                mod_name = sprintf('modulation%d', mod_col);
                            end
                            matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).cond(cond_id).pmod(mod_col).name = mod_name;
                            matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).cond(cond_id).pmod(mod_col).param = mod_data(:, mod_col);
                            matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).cond(cond_id).pmod(mod_col).poly = 1;
                        end
                    end
                end

                if ~has_modulation
                    matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).cond(cond_id).pmod = struct('name', {}, 'param', {}, 'poly', {});
                end
            end

            for reg_id = 1:size(sessionData(sessIdx).confounds_array, 2)
                matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).regress(reg_id).name = sessionData(sessIdx).confounds_array.Properties.VariableNames{reg_id};
                matlabbatch{1}.spm.stats.fmri_spec.sess(sessIdx).regress(reg_id).val = sessionData(sessIdx).confounds_array{:, reg_id};
            end
        end

        if ~exist(outPath, 'dir')
            [mkdirOK, mkdirMessage] = mkdir(outPath);
            if ~mkdirOK
                error('GLM output directory disappeared and could not be recreated: %s (%s)', ...
                    outPath, mkdirMessage);
            end
        end
        matlabbatch{1}.spm.stats.fmri_spec.dir = {outPath};
        fprintf('SPM will save the model in: %s\n', outPath);

        spm('defaults','fmri'); % Load SPM defaults for fMRI.
        spm_jobman('initcfg');  % Initialize the SPM job configuration.
        spm('CmdLine', 1);
        spm_jobman('run', matlabbatch(1:2));
        fprintf('GLM: %d runs submitted together and DONE!\n', sessionIdx)

        if ~exist(spmMatPath, 'file')
            warning('SPM.mat file not found in %s after batch run.', outPath);
            continue;
        end
        fprintf('SPM.mat created successfully: %s\n\n', spmMatPath);

        SPM_load = load(spmMatPath, 'SPM');
        raw_regressor_names = SPM_load.SPM.xX.name;
        if ~iscell(raw_regressor_names)
            raw_regressor_names = {raw_regressor_names};
        end
        regressor_names = cell(size(raw_regressor_names));
        for rn_idx = 1:numel(raw_regressor_names)
            rn = raw_regressor_names{rn_idx};
            while iscell(rn) && numel(rn) == 1
                rn = rn{1};
            end
            if isstring(rn)
                rn = char(rn);
            elseif isnumeric(rn)
                rn = num2str(rn);
            elseif ~ischar(rn)
                rn = char(string(rn));
            end
            regressor_names{rn_idx} = rn;
        end

        mod_idx = contains(regressor_names, 'modulation');
        if ~any(mod_idx)
            fprintf('WARNING: No modulation regressors detected in design matrix.\\n');
            fprintf('First regressors: %s\\n', strjoin(regressor_names(1:min(5, numel(regressor_names))), ', '));
        else
            fprintf('Detected modulation regressors: %s\\n', strjoin(regressor_names(mod_idx), ', '));
        end
        if any(mod_idx)
            clearvars contrast_batch
            contrast_batch{1}.spm.stats.con.spmmat = {spmMatPath};
            contrast_batch{1}.spm.stats.con.delete = 0;

            mod_reg_indices = find(mod_idx);
            for c_idx = 1:numel(mod_reg_indices)
                reg_idx = mod_reg_indices(c_idx);
                weights = zeros(1, numel(regressor_names));
                weights(reg_idx) = 1;
                reg_name = regressor_names{reg_idx};
                contrast_batch{1}.spm.stats.con.consess{c_idx}.tcon.name = sprintf('%s > baseline', reg_name);
                contrast_batch{1}.spm.stats.con.consess{c_idx}.tcon.weights = weights;
                contrast_batch{1}.spm.stats.con.consess{c_idx}.tcon.sessrep = 'none';
            end

            try
                spm_jobman('run', contrast_batch);
                fprintf('Contrasts created for %d modulation regressors\n', numel(mod_reg_indices));
            catch ME_con
                warning('Contrast creation failed but model estimation is complete: %s', ME_con.message);
            end
        end

        clearvars matlabbatch
        drawnow

        %% SAVE SCRIPT

        % Save a copy of this script in the output directory for documentation and replicability.
        FileNameAndLocation = [mfilename('fullpath')]; % Get full path to this script.
        script_outdir = fullfile(outPath,'spmGLMautoContrast.m'); % Set destination path for script copy.
        currentfile = strcat(FileNameAndLocation, '.m'); % Get filename with extension.
        copyfile(currentfile, script_outdir); % Copy script to output directory.
        
    end
end

fprintf('====================================\n');
fprintf('✅ 所有被试 GLM 分析完成！\n');
fprintf('====================================\n');

end
