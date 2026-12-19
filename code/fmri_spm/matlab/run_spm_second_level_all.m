function run_spm_second_level_all(firstLevelRoot, outputRoot, taskName, runIndices, modulationName, spmPath)
% run_spm_second_level_all
% Convenience wrapper that runs:
%   1. run-specific group one-sample t-tests
%   2. cross-text group analysis using subject-wise mean contrasts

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
if nargin < 6
    spmPath = [];
end

run_spm_second_level_by_run(firstLevelRoot, outputRoot, taskName, runIndices, modulationName, spmPath);
run_spm_second_level_across_texts(firstLevelRoot, outputRoot, taskName, runIndices, modulationName, spmPath);
end
