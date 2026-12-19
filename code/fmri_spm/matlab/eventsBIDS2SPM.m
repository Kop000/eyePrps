function new_df = eventsBIDS2SPM(tsv_file)
    % eventsBIDS2SPM - Convert BIDS event files to SPM format
    % This function reads a BIDS event file and converts it to the format required by SPM.
    % It extracts the unique trial types and their onsets and durations and stores them in a
    % Matlab structure.
    %
    % Author: Andrea Costantino
    % Date: 23/1/2023
    %
    % Usage:
    %   mat_dict = eventsBIDS2SPM(tsv_file, run_id)
    %
    % Inputs:
    %   tsv_file - string, path to the tsv file containing the events
    %
    % Outputs:
    %   mat_dict - struct, a Matlab structure containing the events in the format
    %              required by SPM. The structure contains three fields:
    %                - 'names': cell array of string, the names of the trial types
    %                - 'onsets': cell array of double, onset times of the trials
    %                - 'durations': cell array of double, duration of the trials
    %
    % This function reads a BIDS event file and converts it to the format required by SPM.
    % It extracts the unique trial types and their onsets and durations and stores them in a
    % Matlab structure

    % read the tsv file
    df = readtable(tsv_file, 'FileType', 'text');
    
    % 单位转换：毫秒→秒
    df.onset    = df.onset / 1000;
    df.duration = df.duration / 1000;
    
    % Ensure modulation columns are numeric if present.
    % Supported names: modulation, modulation2, modulation3, ...
    mod_cols = {};
    var_names = df.Properties.VariableNames;
    for col_idx = 1:numel(var_names)
        col_name = var_names{col_idx};
        if strcmp(col_name, 'modulation') || ~isempty(regexp(col_name, '^modulation\d+$', 'once'))
            mod_cols{end + 1} = col_name; %#ok<AGROW>
            if iscell(df.(col_name))
                df.(col_name) = str2double(df.(col_name));
            else
                df.(col_name) = double(df.(col_name));
            end
        end
    end

    % Select unique trial type name
    unique_names = unique(df.trial_type);
    
    % Make new table with modulations column
    new_df = table( ...
        'Size', [length(unique_names), 4], ...
        'VariableTypes', {'cell', 'cell', 'cell', 'cell'}, ...
        'VariableNames', {'names', 'onsets', 'durations', 'modulations'} ...
    );
    
    for k = 1:length(unique_names)
        filtered = df(strcmp(df.trial_type, unique_names{k}), :);
        new_df.names(k)       = unique(filtered.trial_type);
        new_df.onsets(k)      = {filtered.onset};
        new_df.durations(k)   = {filtered.duration};
        if isempty(mod_cols)
            new_df.modulations(k) = {[]};
        else
            mod_matrix = [];
            for col_idx = 1:length(mod_cols)
                col_name = mod_cols{col_idx};
                mod_matrix = [mod_matrix, filtered.(col_name)];
            end
            new_df.modulations(k) = {mod_matrix};
        end
    end
    
    new_df = sortrows(new_df, 'names');
end
