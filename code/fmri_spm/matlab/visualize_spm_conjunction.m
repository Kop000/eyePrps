function visualize_spm_conjunction(conjunctionDir, sliceIndices)
% visualize_spm_conjunction
% Create clearer PNG visualizations for conjunction outputs.
%
% Inputs:
%   conjunctionDir : output directory from run_spm_second_level_conjunction
%   sliceIndices   : optional vector of z-slice indices in voxel space
%
% Outputs:
%   - conjunction_count_mip.png
%   - conjunction_mask_mip.png
%   - conjunction_min_tmap_mip.png
%   - conjunction_count_slices.png
%   - conjunction_mask_slices.png
%   - conjunction_min_tmap_slices.png
%   - conjunction_visualization_summary.txt

if nargin < 1 || isempty(conjunctionDir)
    error('conjunctionDir is required');
end
if nargin < 2
    sliceIndices = [];
end

count_path = fullfile(conjunctionDir, 'conjunction_count_map.nii');
mask_path = fullfile(conjunctionDir, 'conjunction_mask.nii');
min_t_path = fullfile(conjunctionDir, 'conjunction_min_tmap.nii');

if ~exist(count_path, 'file')
    error('Missing count map: %s', count_path);
end
if ~exist(mask_path, 'file')
    error('Missing mask map: %s', mask_path);
end
if ~exist(min_t_path, 'file')
    error('Missing min t-map: %s', min_t_path);
end

Vcount = spm_vol(count_path);
Ycount = double(spm_read_vols(Vcount));
Vmask = spm_vol(mask_path);
Ymask = double(spm_read_vols(Vmask));
VminT = spm_vol(min_t_path);
YminT = double(spm_read_vols(VminT));

roi_mask = Ycount > 0;
if ~any(roi_mask(:))
    warning('Conjunction count map contains no suprathreshold voxels');
    roi_mask = true(size(Ycount));
end

bbox = compute_bbox(roi_mask);
Ycount_crop = crop_volume(Ycount, bbox);
Ymask_crop = crop_volume(Ymask, bbox);
YminT_crop = crop_volume(YminT, bbox);

if isempty(sliceIndices)
    sliceIndices = select_slices_from_mask(crop_volume(roi_mask, bbox), 6);
else
    sliceIndices = min(max(sliceIndices, 1), size(Ycount_crop, 3));
    sliceIndices = unique(sliceIndices);
end

count_max = max(Ycount_crop(:));
min_t_vals = YminT_crop(YminT_crop ~= 0);
if isempty(min_t_vals)
    min_t_max = 1;
else
    min_t_max = max(abs(min_t_vals));
end

render_mip_from_volume(Ycount_crop, fullfile(conjunctionDir, 'conjunction_count_mip.png'), ...
    'Conjunction Count Map', 'turbo', [0, max(1, count_max)]);
render_mip_from_volume(Ymask_crop, fullfile(conjunctionDir, 'conjunction_mask_mip.png'), ...
    'Conjunction Mask', 'gray', [0, 1]);
render_mip_from_volume(YminT_crop, fullfile(conjunctionDir, 'conjunction_min_tmap_mip.png'), ...
    'Conjunction Minimum T Map', 'hot', [0, max(1, min_t_max)]);

render_slices(Ycount_crop, sliceIndices, fullfile(conjunctionDir, 'conjunction_count_slices.png'), ...
    sprintf('Conjunction Count Slices (%s)', format_slice_list(sliceIndices)), 'turbo', [0, max(1, count_max)]);
render_slices(Ymask_crop, sliceIndices, fullfile(conjunctionDir, 'conjunction_mask_slices.png'), ...
    sprintf('Conjunction Mask Slices (%s)', format_slice_list(sliceIndices)), 'gray', [0, 1]);
render_slices(YminT_crop, sliceIndices, fullfile(conjunctionDir, 'conjunction_min_tmap_slices.png'), ...
    sprintf('Conjunction Minimum T Slices (%s)', format_slice_list(sliceIndices)), 'hot', [0, max(1, min_t_max)]);

summary_path = fullfile(conjunctionDir, 'conjunction_visualization_summary.txt');
fid = fopen(summary_path, 'w');
metadata_path = fullfile(conjunctionDir, 'conjunction_metadata.txt');
if exist(metadata_path, 'file')
    metadata_text = fileread(metadata_path);
    fprintf(fid, '%s\n', strtrim(metadata_text));
end
fprintf(fid, 'bbox_x=[%d,%d]\n', bbox(1,1), bbox(1,2));
fprintf(fid, 'bbox_y=[%d,%d]\n', bbox(2,1), bbox(2,2));
fprintf(fid, 'bbox_z=[%d,%d]\n', bbox(3,1), bbox(3,2));
fprintf(fid, 'selected_slices=%s\n', mat2str(sliceIndices));
fprintf(fid, 'nonzero_count_voxels=%d\n', nnz(Ycount > 0));
fprintf(fid, 'mask_voxels=%d\n', nnz(Ymask > 0));
fprintf(fid, 'count_max=%g\n', count_max);
fprintf(fid, 'min_t_abs_max=%g\n', min_t_max);
fclose(fid);

fprintf('Conjunction visualizations saved in: %s\n', conjunctionDir);
end

function render_mip_from_volume(Y, outPng, figTitle, cmapName, clim)
mip_xy = squeeze(max(Y, [], 3));
mip_xz = squeeze(max(Y, [], 2));
mip_yz = squeeze(max(Y, [], 1));

h = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1400 420]);
subplot(1, 3, 1); imagesc(mip_xy'); axis image off; title('MIP XY'); caxis(clim); colorbar;
subplot(1, 3, 2); imagesc(mip_xz'); axis image off; title('MIP XZ'); caxis(clim); colorbar;
subplot(1, 3, 3); imagesc(mip_yz'); axis image off; title('MIP YZ'); caxis(clim); colorbar;
colormap(cmapName);
sgtitle(figTitle, 'Interpreter', 'none');
saveas(h, outPng);
close(h);
end

function render_slices(Y, sliceIndices, outPng, figTitle, cmapName, clim)
numSlices = numel(sliceIndices);
nCols = min(3, numSlices);
nRows = ceil(numSlices / nCols);

h = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1200 max(350, 340 * nRows)]);
for idx = 1:numSlices
    z = sliceIndices(idx);
    subplot(nRows, nCols, idx);
    imagesc(rot90(Y(:, :, z)));
    axis image off;
    caxis(clim);
    colorbar;
    title(sprintf('z = %d', z));
end
colormap(cmapName);
sgtitle(figTitle, 'Interpreter', 'none');
saveas(h, outPng);
close(h);
end

function bbox = compute_bbox(mask)
[x, y, z] = ind2sub(size(mask), find(mask));
if isempty(x)
    bbox = [1, size(mask, 1); 1, size(mask, 2); 1, size(mask, 3)];
    return;
end

pad = 3;
bbox = zeros(3, 2);
bbox(1, :) = [max(1, min(x) - pad), min(size(mask, 1), max(x) + pad)];
bbox(2, :) = [max(1, min(y) - pad), min(size(mask, 2), max(y) + pad)];
bbox(3, :) = [max(1, min(z) - pad), min(size(mask, 3), max(z) + pad)];
end

function Ycrop = crop_volume(Y, bbox)
Ycrop = Y(bbox(1,1):bbox(1,2), bbox(2,1):bbox(2,2), bbox(3,1):bbox(3,2));
end

function sliceIndices = select_slices_from_mask(mask, nSlices)
z_has_signal = squeeze(any(any(mask, 1), 2));
z_idx = find(z_has_signal);
if isempty(z_idx)
    zdim = size(mask, 3);
    sliceIndices = unique(round(linspace(1, zdim, nSlices)));
    return;
end
sliceIndices = unique(round(linspace(z_idx(1), z_idx(end), min(nSlices, numel(z_idx)))));
end

function txt = format_slice_list(sliceIndices)
txt = strjoin(arrayfun(@num2str, sliceIndices, 'UniformOutput', false), ',');
end
