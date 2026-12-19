function weight_vector = adjust_contrasts(spmMatPath, contrastWeights)
% ADJUST_CONTRASTS Adjust contrast weights according to the design matrix in SPM.
%
% DESCRIPTION:
% This function adjusts the specified contrast weights according to the design
% matrix in SPM, and provides a visual representation of the weights applied to
% the design matrix.
%
% INPUTS:
% spmMatPath: String
%   - Path to the SPM.mat file.
%     Example: '/path/to/SPM.mat'
%
% contrastWeights: Struct
%   - Specifies the weight of each condition in the contrast.
%     For wildcard specification, use '*WILDCARD*'. E.g., 'condition_WILDCARD_': weight
%     Example: struct('condition1', 1, 'condition2_WILDCARD_', -1)
%
% OUTPUTS:
% weight_vector: Numeric Vector
%   - A vector of weights for each regressor.
%     Example: [0, 1, -1, 0, ...]
%
% The function also generates a visual representation of the design matrix with
% the specified contrast weights.

% Load the SPM.mat
load(spmMatPath);
% Extracting regressor names from the SPM structure
regressor_names = SPM.xX.name;

% Generate weight vector based on SPMs design matrix and specified weights for the single contrast
weight_vector = generate_weight_vector_from_spm(contrastWeights, regressor_names);

% % Plotting for visual verification
% figure;
% 
% % Display the design matrix
% imagesc(SPM.xX.X);  % Display the design matrix
% colormap('gray');   % Set base colormap to gray for design matrix
% hold on;
% 
% % Create a color overlay based on the weights
% for i = 1:length(weight_vector)
%     x = [i-0.5, i+0.5, i+0.5, i-0.5];
%     y = [0.5, 0.5, length(SPM.xX.X) + 0.5, length(SPM.xX.X) + 0.5];
%     if weight_vector(i) > 0
%         % Green for positive weights
%         color = [0, weight_vector(i), 0];  % Green intensity based on weight value
%         patch(x, y, color, 'EdgeColor', 'none', 'FaceAlpha', 0.3);  % Reduced transparency
%     elseif weight_vector(i) < 0
%         % Red for negative weights
%         color = [abs(weight_vector(i)), 0, 0];  % Red intensity based on absolute weight value
%         patch(x, y, color, 'EdgeColor', 'none', 'FaceAlpha', 0.3);  % Reduced transparency
%     end
% end
% 
% % Annotate with regressor names
% xticks(1:length(regressor_names));
% xticklabels('');  % Initially empty, to be replaced by colored text objects
% xtickangle(45);  % Angle the text so it doesnt overlap
% set(gca, 'TickLabelInterpreter', 'none');  % Ensure special characters in regressor names display correctly
% 
% % Color code the regressor names using text objects
% for i = 1:length(regressor_names)
%     if weight_vector(i) > 0
%         textColor = [0, 0.6, 0];
%     elseif weight_vector(i) < 0
%         textColor = [0.6, 0, 0];
%     else
%         textColor = [0, 0, 0];
%     end
%     text(i, length(SPM.xX.X) + 5, regressor_names{i}, 'Color', textColor, 'Rotation', 45, 'Interpreter', 'none', 'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom');
% end
% 
% title('Design Matrix with Contrast Weights');
% xlabel('');
% ylabel('Scans');
% 
% % Add legends
% legend({'Positive Weights', 'Negative Weights'}, 'Location', 'northoutside');
% 
% % Optional: Add a dual color colorbar to represent positive and negative weight intensities
% colorbar('Ticks', [-1, 0, 1], 'TickLabels', {'-Max Weight', '0', '+Max Weight'}, 'Direction', 'reverse');
% 
% hold off;
end