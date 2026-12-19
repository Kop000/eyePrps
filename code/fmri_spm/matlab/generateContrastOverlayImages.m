function generateContrastOverlayImages(spmMatPath, outputPath, fmriprepRoot, subjectName, pipelineStr, thresholdValue, spmContrastIndex, crossCoords)
% GENERATECONTRASTOVERLAYIMAGES Generates and saves contrast overlay images for specified thresholds
%
% This function loads the SPM.mat file, sets up the xSPM structure for the specified contrast,
% and generates overlay images on the anatomical image. The overlay images are saved to the output directory.
%
% Inputs:
%   spmMatPath        - String, path to the SPM.mat file
%   outputPath        - String, output directory where images will be saved
%   fmriprepRoot      - String, root directory of fmriprep outputs
%   subjectName       - String, subject identifier (e.g., 'sub-01')
%   pipelineStr       - String, representation of the denoising pipeline
%   thresholdValue         - Numeric threshold to use for generating images
%   spmContrastIndex  - Integer, index of the contrast in SPM.xCon to use (default is 1)
%   crossCoords       - Vector [x, y, z], coordinates to set the crosshair (default is [40, -52, -18])
%
% Outputs:
%   None (overlay images are saved to the output directory)
%
% Usage:
%   generateContrastOverlayImages(spmMatPath, outputPath, fmriprepRoot, subjectName, pipelineStr, thresholds);
%
% Notes:
%   - The function assumes that SPM and SPM12 toolboxes are properly set up.
%   - The function handles any errors during the generation of xSPM and provides informative messages.
%
% Example:
%   generateContrastOverlayImages('/path/to/SPM.mat', '/output/dir', '/fmriprep/root', 'sub-01', 'GS-1_HMP-6', {0.001, 0.01}, 1, [40, -52, -18]);

if nargin < 8
    crossCoords = [40, -52, -18]; % Default crosshair coordinates
end
if nargin < 7
    spmContrastIndex = 1; % Default contrast index
end

% Load SPM.mat to access contrast data
fprintf('Loading SPM.mat from %s to process contrasts...\n', spmMatPath);
load(spmMatPath, 'SPM');

% Verify the contrast index is valid
if spmContrastIndex > numel(SPM.xCon)
    error('Invalid contrast index. Ensure the index is within the range of defined contrasts.');
end

% Get the contrast name from SPM.xCon
contrastNameSPM = SPM.xCon(spmContrastIndex).name;

% Iterate over thresholds to generate and save images
% Prepare xSPM structure for results
contrastName = sprintf('%s_%s_%g_%s', subjectName, pipelineStr, thresholdValue, contrastNameSPM);
xSPM = struct();
xSPM.swd = outputPath; % Directory where SPM.mat is saved
xSPM.title = contrastName;
xSPM.Ic = spmContrastIndex; % Contrast index
xSPM.Im = []; % Mask (empty means no mask)
xSPM.pm = []; % P-value masking
xSPM.Ex = []; % Mask exclusion
xSPM.u = thresholdValue; % Threshold (uncorrected p-value)
xSPM.k = 0; % Extent threshold (number of voxels)
xSPM.STAT = 'T'; % Use T-statistics
xSPM.thresDesc = 'none'; % No threshold description

% Generate results without GUI
[SPM, xSPM] = spm_getSPM(xSPM);

xSPM.thresDesc = 'none'; % No threshold description

% Display results
[hReg, xSPM] = spm_results_ui('setup', xSPM);

% Set crosshair coordinates
spm_results_ui('SetCoords', crossCoords);

% Overlay activations on anatomical image
sectionImgPath = fullfile(fmriprepRoot, subjectName, 'anat', [subjectName, '_space-MNI152NLin2009cAsym_res-2_desc-preproc_T1w.nii']);
if exist(sectionImgPath, 'file')
    fprintf('Overlaying activations for threshold %g...\n', thresholdValue);
    spm_sections(xSPM, hReg, sectionImgPath);

    % Save the overlay image
    overlayImgPath = fullfile(outputPath, sprintf('%s.png', contrastName));
    spm_figure('GetWin', 'Graphics');
    print('-dpng', overlayImgPath);
    fprintf('Overlay saved as %s\n', overlayImgPath);
else
    warning('Anatomical image not found at %s. Skipping overlay.', sectionImgPath);
end

% Close graphics window
spm_figure('Close', 'Graphics');
end