function filteredRows = filterRowsBySubstring(data, substring)
%FILTERROWSBYSUBSTRING Filters rows based on a substring in the first column
%   This function takes a cell array 'data' and a 'substring' as inputs,
%   and returns a new cell array 'filteredRows' containing only the rows
%   from 'data' where the first column includes the specified 'substring'.

% Initialize an empty cell array to store the filtered rows
filteredRows = {};

% Iterate through each row in the data
for rowIndex = 1:size(data, 1)
    % Fetch the first column of the current row
    currentEntry = data(rowIndex).name;

    % Check if the first column contains the specified substring
    if contains(currentEntry, ['_' substring '_'])
        % If it does, add the current row to the filteredRows array
        filteredRows = [filteredRows; data(rowIndex, :)];
    end
end