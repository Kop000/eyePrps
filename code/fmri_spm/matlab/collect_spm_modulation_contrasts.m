function summary = collect_spm_modulation_contrasts(firstLevelRoot, taskName, runIndices, modulationName)
% collect_spm_modulation_contrasts
% Collect first-level SPM modulation contrasts by run for second-level use.
%
% Usage:
%   summary = collect_spm_modulation_contrasts(firstLevelRoot, 'read', 1:5, 'modulation');
%
% Expected first-level layout:
%   <firstLevelRoot>/sub-XX/<taskName>/SPM.mat
%
% Output fields:
%   summary.subject_ids
%   summary.run_indices
%   summary.modulation_name
%   summary.contrast_names
%   summary.contrast_paths
%   summary.complete_subject_mask
%   summary.table

if nargin < 1 || isempty(firstLevelRoot)
    error('firstLevelRoot is required');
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

spm_mat_files = dir(fullfile(firstLevelRoot, 'sub-*', taskName, 'SPM.mat'));
if isempty(spm_mat_files)
    error('No SPM.mat files found under %s', firstLevelRoot);
end

subject_ids = cell(numel(spm_mat_files), 1);
contrast_paths = cell(numel(spm_mat_files), numel(runIndices));
contrast_names = cell(numel(spm_mat_files), numel(runIndices));
debug_candidate_names = cell(numel(spm_mat_files), 1);
load_errors = cell(numel(spm_mat_files), 1);
load_errors(:) = {''};

for subjIdx = 1:numel(spm_mat_files)
    spm_mat_path = fullfile(spm_mat_files(subjIdx).folder, spm_mat_files(subjIdx).name);
    subject_dir = fileparts(spm_mat_files(subjIdx).folder);
    [~, subject_id] = fileparts(subject_dir);
    subject_ids{subjIdx} = subject_id;

    [spm_load, load_error] = load_spm_with_retry(spm_mat_path);
    if ~isempty(load_error)
        load_errors{subjIdx} = load_error;
        warning('Skipping unreadable first-level model %s: %s', spm_mat_path, load_error);
        continue;
    end
    if ~isfield(spm_load, 'SPM') || ~isfield(spm_load.SPM, 'xCon')
        warning('Missing xCon in %s', spm_mat_path);
        load_errors{subjIdx} = 'Missing SPM.xCon';
        continue;
    end

    xCon = spm_load.SPM.xCon;
    if isempty(xCon)
        warning('No contrasts found in %s', spm_mat_path);
        continue;
    end

    xcon_names = cell(numel(xCon), 1);
    for conIdx = 1:numel(xCon)
        xcon_names{conIdx} = char(xCon(conIdx).name);
    end
    debug_candidate_names{subjIdx} = xcon_names;

    for runPos = 1:numel(runIndices)
        runIdx = runIndices(runPos);
        run_tag = sprintf('Sn(%d)', runIdx);

        matched_indices = find_modulation_contrast_matches(xcon_names, run_tag, modulationName, true);
        if isempty(matched_indices)
            % Fallback: some SPM contrast names may omit the exact "> baseline"
            % text or format the regressor name slightly differently.
            matched_indices = find_modulation_contrast_matches(xcon_names, run_tag, modulationName, false);
        end

        if isempty(matched_indices)
            continue;
        end
        if numel(matched_indices) > 1
            matched_names = xcon_names(matched_indices);
            warning('Multiple matches for %s run %d in %s; taking first match: %s; all matches: %s', ...
                modulationName, runIdx, spm_mat_path, matched_names{1}, strjoin(matched_names, ' | '));
        end

        conIdx = matched_indices(1);
        contrast_names{subjIdx, runPos} = xcon_names{conIdx};

        if isfield(xCon(conIdx), 'Vcon') && isfield(xCon(conIdx).Vcon, 'fname') && ~isempty(xCon(conIdx).Vcon.fname)
            candidate_path = resolve_contrast_path(spm_mat_files(subjIdx).folder, xCon(conIdx).Vcon.fname);
            if exist(candidate_path, 'file')
                contrast_paths{subjIdx, runPos} = candidate_path;
            else
                warning('Contrast image missing: %s', candidate_path);
                contrast_paths{subjIdx, runPos} = '';
            end
        else
            contrast_paths{subjIdx, runPos} = '';
        end
    end
end

complete_subject_mask = all(~cellfun(@isempty, contrast_paths), 2);

summary = struct();
summary.subject_ids = subject_ids;
summary.run_indices = runIndices(:)';
summary.modulation_name = modulationName;
summary.contrast_names = contrast_names;
summary.contrast_paths = contrast_paths;
summary.complete_subject_mask = complete_subject_mask;
summary.debug_candidate_names = debug_candidate_names;

var_names = [{'subject_id'}, arrayfun(@(r) sprintf('run_%02d_name', r), runIndices, 'UniformOutput', false), ...
    arrayfun(@(r) sprintf('run_%02d_path', r), runIndices, 'UniformOutput', false), {'has_all_runs'}];
table_cells = cell(numel(subject_ids), numel(var_names));
table_cells(:, 1) = subject_ids;
table_cells(:, 2:(1 + numel(runIndices))) = contrast_names;
table_cells(:, (2 + numel(runIndices)):(1 + 2 * numel(runIndices))) = contrast_paths;
table_cells(:, end) = num2cell(complete_subject_mask);
summary.table = cell2table(table_cells, 'VariableNames', var_names);

debug_rows = cell(numel(subject_ids), 7);
for subjIdx = 1:numel(subject_ids)
    spm_mat_path = fullfile(spm_mat_files(subjIdx).folder, spm_mat_files(subjIdx).name);
    candidate_names = debug_candidate_names{subjIdx};

    matched_count = sum(~cellfun(@isempty, contrast_names(subjIdx, :)));
    debug_rows{subjIdx, 1} = subject_ids{subjIdx};
    debug_rows{subjIdx, 2} = spm_mat_path;
    debug_rows{subjIdx, 3} = matched_count;
    debug_rows{subjIdx, 4} = complete_subject_mask(subjIdx);
    debug_rows{subjIdx, 7} = load_errors{subjIdx};
    if isempty(candidate_names)
        debug_rows{subjIdx, 5} = '';
        debug_rows{subjIdx, 6} = '';
    else
        preview_count = min(10, numel(candidate_names));
        debug_rows{subjIdx, 5} = strjoin(candidate_names(1:preview_count), ' | ');
        modulation_like = candidate_names(contains(lower(candidate_names), 'modulation'));
        modulation_preview_count = min(20, numel(modulation_like));
        if modulation_preview_count > 0
            debug_rows{subjIdx, 6} = strjoin(modulation_like(1:modulation_preview_count), ' | ');
        else
            debug_rows{subjIdx, 6} = '';
        end
    end
end

summary.debug_table = cell2table(debug_rows, ...
    'VariableNames', {'subject_id', 'spm_mat_path', 'matched_run_count', 'has_all_runs', ...
    'contrast_name_preview', 'modulation_contrast_preview', 'load_error'});
end

function [spm_load, load_error] = load_spm_with_retry(spm_mat_path)
spm_load = struct();
load_error = '';
max_attempts = 3;

for attempt = 1:max_attempts
    try
        if exist(spm_mat_path, 'file') ~= 2
            error('SPM.mat does not exist');
        end
        spm_load = load(spm_mat_path, 'SPM');
        if ~isfield(spm_load, 'SPM')
            error('File does not contain an SPM variable');
        end
        return;
    catch loadException
        load_error = loadException.message;
        if attempt < max_attempts
            fprintf('Retrying SPM.mat load (%d/%d): %s\n', ...
                attempt + 1, max_attempts, spm_mat_path);
            pause(2);
        end
    end
end
end

function matched_indices = find_modulation_contrast_matches(xcon_names, run_tag, modulationName, requireBaseline)
matched = false(numel(xcon_names), 1);
modulation_name = lower(char(modulationName));
if strcmp(modulation_name, 'modulation')
    modulation_core = 'modulations?';
else
    modulation_core = regexptranslate('escape', modulation_name);
end
modulation_pattern = [modulation_core, '($|[^a-z0-9_])'];

for conIdx = 1:numel(xcon_names)
    con_name = char(xcon_names{conIdx});
    con_name_lower = lower(con_name);
    has_run = contains(con_name, run_tag);
    has_modulation = ~isempty(regexp(con_name_lower, modulation_pattern, 'once'));
    has_baseline = contains(con_name_lower, '> baseline');
    matched(conIdx) = has_run && has_modulation && (~requireBaseline || has_baseline);
end

matched_indices = find(matched);
end

function contrast_path = resolve_contrast_path(spm_folder, fname)
fname = char(fname);
if is_absolute_path(fname)
    contrast_path = fname;
else
    contrast_path = fullfile(spm_folder, fname);
end
end

function tf = is_absolute_path(path_value)
tf = startsWith(path_value, filesep) || ...
    (~isempty(regexp(path_value, '^[A-Za-z]:[\\/]', 'once')));
end
