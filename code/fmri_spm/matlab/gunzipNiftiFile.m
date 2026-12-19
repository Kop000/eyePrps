function gunzippedNii = gunzipNiftiFile(niiGzFile, outPath)
    % gunzipNiftiFile - Decompress (gunzip) .nii.gz file and save it into a
    % './BIDS/derivatives/pre-SPM/gunzipped/sub-xx' folder in the derivatives directory of a BIDS dataset
    %
    % Author: Andrea Costantino
    % Date: 3/2/2023
    %
    % Usage:  
    %   outPath = gunzipNiftiFile(niiGzFile, outPath)
    %
    % Inputs:
    %    niiGzFile - String indicating the path to the input .nii file.
    %    outPath - String indicating the root output directory.
    %
    % Outputs:
    %    gunzippedNii - String indicating the new directory of the output file.
    %

    % Extract subject and task from nii file name
    [~, niiGzName, niiGzExt] = fileparts(niiGzFile); % isolate the name of the nii.gz file
    nameSplits = split(niiGzName, "_"); % split the nii file name into segments
    selectedSub = nameSplits{1}; % subject is the first segment

    % Infer the output path if not provided
    if nargin < 2
        % get the BIDS root folder path
        splitPath = strsplit(niiGzFile, '/'); % split the string into folders
        idx = find(contains(splitPath, 'BIDS')); % find the index of the split that includes 'BIDS'
        bidsPath = strjoin(splitPath(1:idx), '/'); % create the full folder path
        outPath = fullfile(bidsPath, 'derivatives', 'pre-SPM', 'gunzipped', selectedSub); % build the output path
    end

    % Check if the output folder already exists
    if exist(outPath, 'dir') == 7
        fprintf('GUNZIP: Output directory already exists: %s.\n', outPath);
    else
        mkdir(outPath); % create the output directory
        fprintf('GUNZIP: Created output directory: %s.\n', outPath);
    end

    newFilePath = fullfile(outPath, niiGzName);
    metadataPath = [newFilePath, '.cache_metadata.mat'];
    [cacheFolder, cacheName] = fileparts(newFilePath);
    orientationSidecar = fullfile(cacheFolder, [cacheName, '.mat']);
    sourceInfo = dir(niiGzFile);
    reuseExisting = false;

    % SPM may create a .mat sidecar containing per-volume orientation
    % overrides. It is not part of the fMRIPrep NIfTI and must not be reused.
    if exist(orientationSidecar, 'file') == 2
        fprintf('GUNZIP: Removing stale SPM orientation sidecar: %s\n', orientationSidecar);
        delete(orientationSidecar);
    end

    if exist(newFilePath, 'file') == 2 && exist(metadataPath, 'file') == 2
        try
            cached = load(metadataPath, 'cacheMetadata');
            cacheMetadata = cached.cacheMetadata;
            cachedVolumes = spm_vol(newFilePath);
            cachedDimensions = vertcat(cachedVolumes.dim);
            cachedAffines = cat(3, cachedVolumes.mat);
            lastVolume = cachedVolumes(end);
            spm_sample_vol(lastVolume, lastVolume.dim(1), lastVolume.dim(2), ...
                lastVolume.dim(3), 0);

            sourceUnchanged = cacheMetadata.sourceBytes == sourceInfo.bytes && ...
                cacheMetadata.sourceDatenum == sourceInfo.datenum;
            headersUnchanged = cacheMetadata.volumeCount == numel(cachedVolumes) && ...
                isequal(cacheMetadata.dimensions, cachedDimensions) && ...
                isequal(cacheMetadata.affines, cachedAffines);
            reuseExisting = sourceUnchanged && headersUnchanged;
        catch cacheError
            warning('GUNZIP: Could not validate cache %s: %s', newFilePath, cacheError.message);
            reuseExisting = false;
        end
    end

    if reuseExisting
        fprintf('GUNZIP: Validated and reusing cached NIfTI: %s\n', newFilePath);
        gunzippedNii = {newFilePath};
        return;
    end

    if exist(newFilePath, 'file') == 2
        fprintf('GUNZIP: Removing invalid cached NIfTI: %s\n', newFilePath);
        delete(newFilePath);
    end
    if exist(metadataPath, 'file') == 2
        delete(metadataPath);
    end

    fprintf('GUNZIP: decompressing file %s ...\n', [niiGzName, niiGzExt])
    gunzippedNii = gunzip(niiGzFile, outPath);
    if isempty(gunzippedNii) || exist(newFilePath, 'file') ~= 2
        error('GUNZIP: Failed to create expected NIfTI: %s', newFilePath);
    end
    fprintf('GUNZIP: Created fresh NIfTI: %s\n', newFilePath);

    freshVolumes = spm_vol(newFilePath);
    lastVolume = freshVolumes(end);
    try
        spm_sample_vol(lastVolume, lastVolume.dim(1), lastVolume.dim(2), ...
            lastVolume.dim(3), 0);
    catch readError
        delete(newFilePath);
        error('GUNZIP: Fresh NIfTI data are unreadable or truncated (%s): %s', ...
            newFilePath, readError.message);
    end

    cacheMetadata.sourceBytes = sourceInfo.bytes;
    cacheMetadata.sourceDatenum = sourceInfo.datenum;
    cacheMetadata.volumeCount = numel(freshVolumes);
    cacheMetadata.dimensions = vertcat(freshVolumes.dim);
    cacheMetadata.affines = cat(3, freshVolumes.mat);
    save(metadataPath, 'cacheMetadata');
    fprintf('GUNZIP: Saved cache metadata: %s\n', metadataPath);

    % Save a copy of this function in the output folder
    if exist(fullfile(outPath, 'gunzipNiftiFile.m'), 'file') ~= 2
        copyfile([mfilename('fullpath'), '.m'], fullfile(outPath, 'gunzipNiftiFile.m'));
    end
end
