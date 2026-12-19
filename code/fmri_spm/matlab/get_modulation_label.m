function label = get_modulation_label(modulationName)
% get_modulation_label Return the human-readable variable label for a pmod.
% Mapping is read from MODULATION_LABEL_MAP, e.g.
%   modulation=l2score;modulation2=TRIAL_FIXATION_COUNT

label = char(modulationName);
labelMap = getenv('MODULATION_LABEL_MAP');
if isempty(labelMap)
    return;
end

pairs = strsplit(labelMap, {';', ','});
for idx = 1:numel(pairs)
    pair = strtrim(pairs{idx});
    if isempty(pair) || ~contains(pair, '=')
        continue;
    end
    parts = strsplit(pair, '=');
    key = strtrim(parts{1});
    value = strtrim(strjoin(parts(2:end), '='));
    if strcmpi(key, char(modulationName)) && ~isempty(value)
        label = value;
        return;
    end
end
end
