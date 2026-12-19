function plotBoxcarAndHRFResponses(SPMstruct, outDir)
% plotBoxcarAndHRFResponses Visualize boxcar functions and convolved HRF responses per condition and session.
%
% This function generates a comprehensive visualization of the boxcar functions
% and their corresponding convolved hemodynamic response functions (HRFs) for
% each condition across all sessions, as defined in the SPM.mat structure.
%
% Usage:
%   plotBoxcarAndHRFResponses(SPM);
%   plotBoxcarAndHRFResponses(SPM, outDir);
%
% Inputs:
%   - SPM: A struct loaded from an SPM.mat file containing experimental design
%          and statistical model parameters.
%   - outDir: (Optional) A string specifying the directory to save the plot. If
%             provided, the plot is saved as a PNG file in the specified directory.
%
% Output:
%   - A figure is displayed with subplots representing each condition (row)
%     and session (column). Each subplot contains the boxcar function and the
%     convolved HRF for the corresponding condition and session.
%
% Example:
%   % Load the SPM.mat file
%   load('SPM.mat');
%
%   % Call the function to visualize
%   plotBoxcarAndHRFResponses(SPM);
%
%   % Save the plot to a directory
%   plotBoxcarAndHRFResponses(SPM, 'output_directory/');
%
% Notes:
%   - This function assumes that the SPM structure contains the following:
%     *SPM.Sess: Session-specific condition information.
%* SPM.xY.RT: Repetition time (TR) in seconds.
%     *SPM.nscan: Number of scans per session.
%* SPM.xX.X: Design matrix containing the convolved regressors.
%     * SPM.xX.name: Names of the columns in the design matrix.
%   - Ensure that the SPM.mat file corresponds to your specific fMRI data analysis.
%

% Get the number of sessions
SPM = SPMstruct.SPM;
num_sessions = length(SPM.Sess);

% Get the repetition time (TR)
TR = SPM.xY.RT;

% Get the number of scans per session
nscans = SPM.nscan;

% Calculate the cumulative number of scans to determine session boundaries
session_boundaries = [0 cumsum(nscans)];

% Determine the maximum number of conditions across all sessions
max_num_conditions = max(arrayfun(@(x) length(x.U), SPM.Sess));

% Create a new figure for plotting
figure;

% Adjust the figure size for better visibility
set(gcf, 'Position', [100, 100, 1400, 800]);

% Initialize subplot index
subplot_idx = 1;

% Define line styles and colors for boxcar and convolved HRF
boxcar_line_style = '-';
boxcar_line_color = [0, 0.4470, 0.7410]; % MATLAB default blue
boxcar_line_width = 1.5;

hrf_line_style = '-';
hrf_line_color = [0.8500, 0.3250, 0.0980]; % MATLAB default red
hrf_line_width = 1.5;

% Loop over each condition (regressor)
for cond_idx = 1:max_num_conditions
    % Loop over each session
    for sess_idx = 1:num_sessions
        % Create a subplot for the current condition and session
        subplot(max_num_conditions, num_sessions, subplot_idx);

        % Check if the current session has the current condition
        if length(SPM.Sess(sess_idx).U) >= cond_idx
            % Extract the condition structure
            U = SPM.Sess(sess_idx).U(cond_idx);

            % Get the condition name
            condition_name = U.name{1};

            % Get the onsets and durations of the events
            onsets = U.ons;
            durations = U.dur;

            % Get the number of scans (time points) in the current session
            num_scans = nscans(sess_idx);

            % Create the time vector for the current session
            time_vector = (0:num_scans - 1) * TR;

            % Initialize the boxcar function for the current session
            boxcar = zeros(1, num_scans);

            % Build the boxcar function based on onsets and durations
            for i = 1:length(onsets)
                onset_idx = floor(onsets(i) / TR) + 1;
                offset_idx = ceil((onsets(i) + durations(i)) / TR);
                onset_idx = max(onset_idx, 1);
                offset_idx = min(offset_idx, num_scans);
                boxcar(onset_idx:offset_idx) = 1;
            end

            % Find the rows corresponding to the current session in the design matrix
            session_row_start = session_boundaries(sess_idx) + 1;
            session_row_end = session_boundaries(sess_idx + 1);
            session_rows = session_row_start:session_row_end;

            % Find the columns in the design matrix corresponding to the current condition
            prefix = sprintf('Sn(%d) %s', sess_idx, condition_name);
            column_indices = find(strncmp(SPM.xX.name, prefix, length(prefix)));

            % Extract the convolved regressor(s) for the current condition and session
            convolved_regressor = sum(SPM.xX.X(session_rows, column_indices), 2);

            % Plot the boxcar function
            plot(time_vector, boxcar, 'LineStyle', boxcar_line_style, 'Color', boxcar_line_color, 'LineWidth', boxcar_line_width);
            hold on;

            % Plot the convolved HRF response
            plot(time_vector, convolved_regressor, 'LineStyle', hrf_line_style, 'Color', hrf_line_color, 'LineWidth', hrf_line_width);
            hold off;

            % Improve the appearance of the plot
            grid on;
            xlim([0, max(time_vector)]);
            ylim_min = min(min(boxcar), min(convolved_regressor)) - 0.1;
            ylim_max = max(max(boxcar), max(convolved_regressor)) + 0.1;
            ylim([ylim_min, ylim_max]);
            set(gca, 'FontSize', 8);

            % Add condition names as y-labels on the first column
            if sess_idx == 1
                ylabel(condition_name, 'FontSize', 10, 'Interpreter', 'none');
            else
                set(gca, 'YTick', []);
                set(gca, 'YTickLabel', []);
            end

            % Add x-labels on the bottom row
            if cond_idx == max_num_conditions
                xlabel('Time (s)', 'FontSize', 10);
            else
                set(gca, 'XTick', []);
                set(gca, 'XTickLabel', []);
            end

            % Add session titles on the first row
            if cond_idx == 1
                title(sprintf('Session %d', sess_idx), 'FontSize', 12);
            end
        else
            % If the condition is not present in the session
            axis off;
            text(0.5, 0.5, 'Not Present', 'HorizontalAlignment', 'center', 'FontSize', 12);

            % Add condition names as y-labels on the first column
            if sess_idx == 1
                ylabel(['Condition: ' num2str(cond_idx)], 'FontSize', 10, 'Interpreter', 'none');
            end

            % Add session titles on the first row
            if cond_idx == 1
                title(sprintf('Session %d', sess_idx), 'FontSize', 12);
            end
        end

        % Increment the subplot index
        subplot_idx = subplot_idx + 1;
    end
end

% Add an overall title for the figure
sgtitle('Boxcar and Convolved HRF Responses per Condition and Session', 'FontSize', 16);

% Save the plot as PNG if outDir is specified
if nargin > 1 && ~isempty(outDir)
    if ~isfolder(outDir)
        mkdir(outDir); % Create the directory if it doesnt exist
    end
    % Create a file name based on the current date and time
    timestamp = datestr(now, 'yyyy-mm-dd_HH-MM-SS');
    file_name = fullfile(outDir, ['BoxcarHRFResponses_' timestamp '.png']);
    saveas(gcf, file_name);
    fprintf('Figure saved to: %s\n', file_name);
end
close(gcf);

end