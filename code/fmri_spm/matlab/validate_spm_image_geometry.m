function geometryTable = validate_spm_image_geometry(imagePaths, subjectIds, reportPath)
% Validate that statistical images share one voxel grid before SPM L2.

if nargin < 2 || isempty(subjectIds)
    subjectIds = arrayfun(@(idx) sprintf('image_%03d', idx), ...
        (1:numel(imagePaths))', 'UniformOutput', false);
end
if nargin < 3
    reportPath = '';
end

imagePaths = imagePaths(:);
subjectIds = subjectIds(:);
if numel(imagePaths) ~= numel(subjectIds)
    error('imagePaths and subjectIds must contain the same number of entries');
end
if isempty(imagePaths)
    error('No images supplied for geometry validation');
end

dimensions = cell(numel(imagePaths), 1);
voxelSizes = cell(numel(imagePaths), 1);
affineDifference = zeros(numel(imagePaths), 1);
orientationSidecarRemoved = false(numel(imagePaths), 1);
headers = cell(numel(imagePaths), 1);

for imageIdx = 1:numel(imagePaths)
    imagePath = regexprep(char(imagePaths{imageIdx}), ',\d+$', '');
    if exist(imagePath, 'file') ~= 2
        error('Second-level input image does not exist: %s', imagePath);
    end

    [imageFolder, imageName] = fileparts(imagePath);
    orientationSidecar = fullfile(imageFolder, [imageName, '.mat']);
    if exist(orientationSidecar, 'file') == 2
        delete(orientationSidecar);
        orientationSidecarRemoved(imageIdx) = true;
        fprintf('L2 GEOMETRY: Removed orientation sidecar: %s\n', orientationSidecar);
    end

    header = spm_vol(imagePath);
    header = header(1);
    headers{imageIdx} = header;
    dimensions{imageIdx} = mat2str(header.dim);
    voxelSizes{imageIdx} = mat2str(sqrt(sum(header.mat(1:3, 1:3).^2, 1)), 8);
end

compatibilityCounts = zeros(numel(imagePaths), 1);
for candidateIdx = 1:numel(imagePaths)
    candidateHeader = headers{candidateIdx};
    for imageIdx = 1:numel(imagePaths)
        currentHeader = headers{imageIdx};
        currentDifference = max(abs(currentHeader.mat(:) - candidateHeader.mat(:)));
        if isequal(currentHeader.dim, candidateHeader.dim) && currentDifference < 1e-4
            compatibilityCounts(candidateIdx) = compatibilityCounts(candidateIdx) + 1;
        end
    end
end
[~, referenceIdx] = max(compatibilityCounts);
referenceHeader = headers{referenceIdx};

isCompatible = true(numel(imagePaths), 1);
for imageIdx = 1:numel(imagePaths)
    currentHeader = headers{imageIdx};
    affineDifference(imageIdx) = max(abs(currentHeader.mat(:) - referenceHeader.mat(:)));
    isCompatible(imageIdx) = isequal(currentHeader.dim, referenceHeader.dim) && ...
        affineDifference(imageIdx) < 1e-4;
end

geometryTable = table(subjectIds, imagePaths, dimensions, voxelSizes, ...
    affineDifference, orientationSidecarRemoved, isCompatible, ...
    'VariableNames', {'subject_id', 'image_path', 'dimensions', 'voxel_sizes', ...
    'max_affine_difference', 'removed_orientation_sidecar', 'is_compatible'});

if ~isempty(reportPath)
    writetable(geometryTable, reportPath);
end

if any(~isCompatible)
    badSubjects = subjectIds(~isCompatible);
    badDifferences = affineDifference(~isCompatible);
    details = arrayfun(@(idx) sprintf('%s (difference %.6g)', ...
        badSubjects{idx}, badDifferences(idx)), (1:numel(badSubjects))', ...
        'UniformOutput', false);
    error(['Second-level images do not share one voxel grid. Re-run the ' ...
        'first-level GLM for: %s. Geometry report: %s'], ...
        strjoin(details, ', '), reportPath);
end
end
