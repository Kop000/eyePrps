function runSubstring = findRunSubstring(inputStr)
%FINDRUNSUBSTRING Extracts a 'run-xx' substring from a given string
%   This function takes an input string and searches for a substring that
%   matches the pattern 'run-xx', where 'xx' can be any one or two digit number.
%   If such a substring is found, it is returned; otherwise, an empty string
%   is returned.

% Regular expression to match 'run-' followed by one or two digits
pattern = 'run-\d{1,2}';

% Search for the pattern in the input string
matches = regexp(inputStr, pattern, 'match');

% Check if any match was found
if ~isempty(matches)
    % If a match was found, return the first match
    runSubstring = matches{1};
else
    % If no match was found, return an empty string
    runSubstring = '';
end
end