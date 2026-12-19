function write_modulation_metadata(outputDir, modulationName)
% write_modulation_metadata Save pmod technical name and variable label.

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

label = get_modulation_label(modulationName);
meta_path = fullfile(outputDir, 'modulation_metadata.txt');
fid = fopen(meta_path, 'w');
if fid < 0
    warning('Could not write modulation metadata: %s', meta_path);
    return;
end
fprintf(fid, 'modulationName=%s\n', modulationName);
fprintf(fid, 'modulationLabel=%s\n', label);
fprintf(fid, 'MODULATION_LABEL_MAP=%s\n', getenv('MODULATION_LABEL_MAP'));
fclose(fid);
end
