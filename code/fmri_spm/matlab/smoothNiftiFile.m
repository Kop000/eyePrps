function newFilePath = smoothNiftiFile(niiFile, outPath, fwhm)
    % smoothNiftiFile - Smooth a .nii file and save it into a
    % './BIDS/derivatives/pre-SPM/smoothed/sub-xx' folder in the derivatives directory of a BIDS dataset
    %
    % Author: Andrea Costantino
    % Date: 3/2/2023
    %
    % Usage:  
    %   outRoot = smoothNiftiFile(niiFile, outPath)
    %
    % Inputs:
    %    niiFile - String indicating the path to the input .nii file.
    %    outRoot - String indicating the output directory.
    %    fwhm - Scalar or three-element smoothing kernel in millimetres.
    %
    % Outputs:
    %    newFilePath - String indicating the new directory of the output file.
    %

    if nargin < 3 || isempty(fwhm)
        fwhm = 4;
    end
    if isscalar(fwhm)
        fwhm = repmat(double(fwhm), 1, 3);
    else
        fwhm = double(fwhm(:)');
    end
    if numel(fwhm) ~= 3 || any(~isfinite(fwhm)) || any(fwhm <= 0)
        error('SMOOTH: fwhm must be a positive scalar or three-element vector.');
    end

    % Extract subject and task from nii file name
    [niiFolder, niiName, niiExt] = fileparts(niiFile); % isolate the name of the nii file
    subAndTask = split(niiName, "_"); % split the nii file name into segments
    selectedSub = subAndTask{1}; % subject is the first segment

    % Infer the output path if not provided
    if nargin < 2
        % get the BIDS root folder path
        splitPath = strsplit(niiFile, '/'); % split the string into folders
        idx = find(contains(splitPath, 'BIDS')); % find the index of the split that includes 'BIDS'
        bidsPath = strjoin(splitPath(1:idx), '/'); % create the full folder path
        outPath = fullfile(bidsPath, 'derivatives', 'pre-SPM', 'smoothed', selectedSub); % build the output path
    end

    % Check if the output folder already exists
    if exist(outPath, 'dir') == 7
        fprintf('SMOOTH: Output directory %s already exists.\n', outPath);
    else
        mkdir(outPath); % create the output directory
        fprintf('SMOOTH: Created output directory %s.\n', outPath);
    end

    % Check if the output file already exists
    smoothFileName = strcat('smooth_', [niiName, niiExt]);
    newFilePath = fullfile(outPath, strrep(smoothFileName, niiExt, ['_smooth', niiExt]));
    [~, outputName] = fileparts(newFilePath);
    outputOrientationSidecar = fullfile(outPath, [outputName, '.mat']);
    cacheMetadataFile = fullfile(outPath, [outputName, '.smoothmeta.mat']);
    generatedSmoothFile = fullfile(niiFolder, smoothFileName);
    [~, generatedName] = fileparts(generatedSmoothFile);
    generatedOrientationSidecar = fullfile(niiFolder, [generatedName, '.mat']);

    if exist(outputOrientationSidecar, 'file') == 2
        fprintf('SMOOTH: Removing stale SPM orientation sidecar: %s\n', outputOrientationSidecar);
        delete(outputOrientationSidecar);
    end
    if exist(generatedOrientationSidecar, 'file') == 2
        delete(generatedOrientationSidecar);
    end

    sourceInfo = dir(niiFile);
    reuseExisting = exist(newFilePath, 'file') == 2 && exist(cacheMetadataFile, 'file') == 2;
    if reuseExisting
        cacheMetadata = load(cacheMetadataFile);
        metadataMatches = isfield(cacheMetadata, 'smoothCache') && ...
            isequal(cacheMetadata.smoothCache.fwhm, fwhm) && ...
            strcmp(cacheMetadata.smoothCache.sourcePath, niiFile) && ...
            cacheMetadata.smoothCache.sourceBytes == sourceInfo.bytes && ...
            abs(cacheMetadata.smoothCache.sourceDatenum - sourceInfo.datenum) < 1e-9;
        sourceVolumes = spm_vol(niiFile);
        smoothVolumes = spm_vol(newFilePath);
        try
            lastSmoothVolume = smoothVolumes(end);
            spm_sample_vol(lastSmoothVolume, lastSmoothVolume.dim(1), ...
                lastSmoothVolume.dim(2), lastSmoothVolume.dim(3), 0);
            outputReadable = true;
        catch
            outputReadable = false;
        end
        sameVolumeCount = outputReadable && numel(sourceVolumes) == numel(smoothVolumes);
        sameDimensions = sameVolumeCount && all(arrayfun(@(idx) ...
            isequal(sourceVolumes(idx).dim, smoothVolumes(idx).dim), ...
            1:numel(sourceVolumes)));
        sameOrientation = sameVolumeCount && all(arrayfun(@(idx) ...
            max(abs(sourceVolumes(idx).mat(:) - smoothVolumes(idx).mat(:))) < 1e-6, ...
            1:numel(sourceVolumes)));

        if ~(metadataMatches && sameVolumeCount && sameDimensions && sameOrientation)
            warning('SMOOTH: Existing cache does not match its source/kernel and will be rebuilt: %s', newFilePath);
            delete(newFilePath);
            if exist(cacheMetadataFile, 'file') == 2
                delete(cacheMetadataFile);
            end
            reuseExisting = false;
        end
    elseif exist(newFilePath, 'file') == 2
        warning('SMOOTH: Existing cache has no kernel metadata and will be rebuilt: %s', newFilePath);
        delete(newFilePath);
    end

    if reuseExisting
        fprintf('SMOOTH: Reusing FWHM [%g %g %g] cache: %s\n', fwhm, newFilePath);
    else
        sourceVolumes = spm_vol(niiFile);
        lastSourceVolume = sourceVolumes(end);
        try
            spm_sample_vol(lastSourceVolume, lastSourceVolume.dim(1), ...
                lastSourceVolume.dim(2), lastSourceVolume.dim(3), 0);
        catch readError
            error('SMOOTH: Source NIfTI is unreadable or truncated (%s): %s', ...
                niiFile, readError.message);
        end

        % Setup and run SPM smoothing job
        matlabbatch{1}.spm.spatial.smooth.data = arrayfun(@(idx) ...
            sprintf('%s,%d', niiFile, idx), (1:numel(sourceVolumes))', ...
            'UniformOutput', false);
        matlabbatch{1}.spm.spatial.smooth.fwhm = fwhm;
        matlabbatch{1}.spm.spatial.smooth.dtype = 0;
        matlabbatch{1}.spm.spatial.smooth.im = 0;
        matlabbatch{1}.spm.spatial.smooth.prefix = 'smooth_';

        % Initialize SPM
        spm_jobman('initcfg');
        spm('defaults','fmri');

        % Run batch job and suppress the SPM output
        fprintf('SMOOTH: smoothing %d volumes from %s ...\n', ...
            numel(sourceVolumes), [niiName, niiExt])
        spm_jobman('run', matlabbatch);

        % Move file to correct folder
        if exist(generatedSmoothFile, 'file') ~= 2
            error('SMOOTH: SPM did not create the expected output: %s', generatedSmoothFile);
        end
        [moveOK, moveMessage] = movefile(generatedSmoothFile, newFilePath, 'f');
        if ~moveOK
            error('SMOOTH: Could not move output to %s: %s', newFilePath, moveMessage);
        end
        if exist(generatedOrientationSidecar, 'file') == 2
            delete(generatedOrientationSidecar);
        end
        fprintf('SMOOTH: Created smoothed file: %s\n', newFilePath);
        smoothCache = struct( ...
            'fwhm', fwhm, ...
            'sourcePath', niiFile, ...
            'sourceBytes', sourceInfo.bytes, ...
            'sourceDatenum', sourceInfo.datenum);
        save(cacheMetadataFile, 'smoothCache');

        % Save a copy of this function in the output folder
        if exist(fullfile(outPath, 'smoothNiftiFile.m'), 'file') ~= 2
            copyfile([mfilename('fullpath'), '.m'], fullfile(outPath, 'smoothNiftiFile.m'));
        end
    end
end
