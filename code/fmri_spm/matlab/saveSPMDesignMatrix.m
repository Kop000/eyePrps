function saveSPMDesignMatrix(SPMstruct, outDir)
% saveSPMDesignMatrix Visualize and optionally save the design matrix from SPM.
%
% This function uses SPMs internal `spm_DesRep` function to display the design
% matrix and optionally saves the resulting figure as a PNG file.
%
% Usage:
%   saveSPMDesignMatrix(SPMstruct);
%   saveSPMDesignMatrix(SPMstruct, outDir);
%
% Inputs:
%   - SPMstruct: A struct loaded from an SPM.mat file containing experimental
%                design and statistical model parameters.
%   - outDir: (Optional) A string specifying the directory to save the figure.
%             If provided, the design matrix is saved as a PNG file in the specified
%             directory.
%
% Output:
%   - A figure is displayed showing the design matrix as produced by SPM.
%   - If `outDir` is provided, the design matrix is saved as a PNG file in the
%     specified directory.
%
% Example:
%   % Load the SPM.mat file
%   load('SPM.mat');
%
%   % Display the design matrix
%   saveSPMDesignMatrix(SPMstruct);
%
%   % Save the design matrix to a directory
%   saveSPMDesignMatrix(SPMstruct, 'output_directory/');
%
% Notes:
%   - Ensure that the SPM.mat file corresponds to your specific fMRI data analysis.
%   - This function depends on the SPM toolbox being properly set up and initialized.
%

SPM = SPMstruct.SPM;

% Check if the design matrix exists
if ~isfield(SPM, 'xX') || ~isfield(SPM.xX, 'X') || isempty(SPM.xX.X)
    error('The SPM structure does not contain a valid design matrix.');
end

% Use SPMs spm_DesRep function to display the design matrix
spm_DesRep('DesMtx', SPM.xX);

% Get the current figure handle (SPMs design matrix figure)
figHandle = gcf;

% Save the figure as a PNG if outDir is specified
if nargin > 1 && ~isempty(outDir)
    if ~isfolder(outDir)
        mkdir(outDir); % Create the directory if it doesnt exist
    end
    % Create a file name based on the current date and time
    timestamp = datestr(now, 'yyyy-mm-dd_HH-MM-SS');
    file_name = fullfile(outDir, ['SPMDesignMatrix_' timestamp '.png']);
    saveas(figHandle, file_name);
    fprintf('Design matrix saved to: %s\n', file_name);
end

% Close the figure after saving
close(figHandle);

end