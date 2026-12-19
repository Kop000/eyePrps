function weight_vector = generate_weight_vector_from_spm(contrastWeights, regressor_names)
% GENERATE_WEIGHT_VECTOR_FROM_SPM Generates a weight vector from the SPM design matrix.
%
% This function constructs a weight vector based on the design matrix in SPM
% and the user-specified contrast weights. Its equipped to handle wildcard matches
% in condition names for flexibility in defining contrasts.
%
% USAGE:
%   weight_vector = generate_weight_vector_from_spm(contrastWeights, regressor_names)
%
% INPUTS:
%   contrastWeights : struct
%       A struct specifying the weight of each condition in the contrast.
%       Fields of the struct are condition names and the associated values are the contrast weights.
%       Use '*WILDCARD*' in the condition name to denote a wildcard match.
%       Example:
%           contrastWeights = struct('Faces', 1, 'Objects_WILDCARD_', -1);
%
%   regressor_names : cell array of strings
%       Names of the regressors extracted from the SPM.mat structure.
%       Typically includes task conditions and confound regressors.
%       Example:
%           {'Sn(1) Faces*bf(1)', 'Sn(1) Objects*bf(1)', 'Sn(1) trans_x', ...}
%
% OUTPUTS:
%   weight_vector : numeric vector
%       A vector of weights for each regressor in the order they appear in the regressor_names.
%       Example:
%           [1, -1, 0, ...]
%
% Notes:
%   This function assumes that task-related regressors in the SPM design matrix end with "*bf(1)".
%   Confound regressors (e.g., motion parameters) do not have this suffix.

% Initialize a weight vector of zeros
weight_vector = zeros(1, length(regressor_names));

% Extract field names from the contrastWeights structure
fields = fieldnames(contrastWeights);

% Iterate over the field names to match with regressor names
for i = 1:length(fields)
    field = fields{i};

    % If the field contains a wildcard, handle it
    if contains(field, '_WILDCARD_')
        % Convert the wildcard pattern to a regular expression pattern
        pattern = ['Sn\(\d{1,2}\) ' strrep(field, '_WILDCARD_', '.*')];

        % Find indices of matching regressors using the regular expression pattern
        idx = find(~cellfun('isempty', regexp(regressor_names, pattern)));

        % Assign the weight from contrastWeights to the matching regressors
        weight_vector(idx) = contrastWeights.(field);
    else
        % No need to extract the condition name, just append *bf(1) to match the SPM regressor pattern
        pattern = ['Sn\(\d{1,2}\) ' field];

        idx = find(~cellfun('isempty', regexp(regressor_names, pattern)));

        % Assign the weight from contrastWeights to the regressor
        if ~isempty(idx)
            weight_vector(idx) = contrastWeights.(field);
        end
    end
end
end