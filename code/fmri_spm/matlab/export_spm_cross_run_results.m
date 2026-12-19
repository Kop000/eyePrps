function export_spm_cross_run_results(spmDir, contrastNumber, pUnc, clusterP, outputDir, atlasName)
% export_spm_cross_run_results
% Export report-ready products from an SPM second-level result:
%   - thresholded NIfTI after voxel p_unc and cluster p_FWE filtering
%   - left/right hemisphere PNG summaries
%   - cluster/peak CSV table with MNI coordinates, T, k, p values, labels
%   - voxel CSV table for every p_unc-thresholded coordinate in kept clusters
%
% Typical cross-run usage:
%   export_spm_cross_run_results('/path/L2/read_modulation_across_texts_subject_contrast', ...
%       1, 0.001, 0.05);

if nargin < 1 || isempty(spmDir)
    error('spmDir is required');
end
if nargin < 2 || isempty(contrastNumber)
    contrastNumber = 1;
end
if nargin < 3 || isempty(pUnc)
    pUnc = 0.001;
end
if nargin < 4 || isempty(clusterP)
    clusterP = 0.05;
end
if nargin < 5 || isempty(outputDir)
    outputDir = fullfile(spmDir, sprintf('report_p%s_clusterp%s_con%04d', ...
        p_token(pUnc), p_token(clusterP), contrastNumber));
end
if nargin < 6
    atlasName = 'Neuromorphometrics';
end

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

spmMatPath = fullfile(spmDir, 'SPM.mat');
if ~exist(spmMatPath, 'file')
    error('Missing SPM.mat: %s', spmMatPath);
end

spm('Defaults', 'fMRI');
spm_jobman('initcfg');

xSPM = struct();
xSPM.swd = spmDir;
xSPM.Ic = contrastNumber;
xSPM.Im = [];
xSPM.pm = [];
xSPM.Ex = [];
xSPM.u = pUnc;
xSPM.k = 0;
xSPM.thresDesc = 'none';
xSPM.STAT = 'T';

[SPM, xSPM] = spm_getSPM(xSPM);

if isempty(xSPM.XYZ)
    warning('No suprathreshold voxels at p_unc=%g for contrast %d', pUnc, contrastNumber);
    write_empty_outputs(outputDir, spmDir, contrastNumber, pUnc, clusterP);
    return;
end

cluster_ids = spm_clusters(xSPM.XYZ);
unique_clusters = unique(cluster_ids(:))';
threshold_t = xSPM.u;
atlas = load_atlas_safe(atlasName);

rows = {};
cluster_stats = struct('id', {}, 'k', {}, 'pFWE', {}, 'region', {});
kept_clusters = false(size(unique_clusters));
for idx = 1:numel(unique_clusters)
    cid = unique_clusters(idx);
    vox_idx = find(cluster_ids == cid);
    k = numel(vox_idx);
    [peak_t, rel_peak_idx] = max(xSPM.Z(vox_idx));
    peak_idx = vox_idx(rel_peak_idx);
    peak_xyz = xSPM.XYZ(:, peak_idx);
    peak_mni = xSPM.XYZmm(:, peak_idx);
    p_unc_peak = t_uncorrected_p(peak_t, xSPM.df);
    p_fwe_peak = spm_P(1, 0, peak_t, xSPM.df, xSPM.STAT, xSPM.R, xSPM.n, xSPM.S);
    p_fwe_cluster = spm_P(1, k, threshold_t, xSPM.df, xSPM.STAT, xSPM.R, xSPM.n, xSPM.S);
    region = atlas_query_safe(atlas, peak_mni);
    cluster_stats(idx).id = cid;
    cluster_stats(idx).k = k;
    cluster_stats(idx).pFWE = p_fwe_cluster;
    cluster_stats(idx).region = region;

    keep_cluster = p_fwe_cluster <= clusterP;
    kept_clusters(idx) = keep_cluster;
    rows(end + 1, :) = {cid, keep_cluster, region, k, ...
        peak_mni(1), peak_mni(2), peak_mni(3), ...
        peak_t, p_unc_peak, p_fwe_peak, p_fwe_cluster, ...
        peak_xyz(1), peak_xyz(2), peak_xyz(3)}; %#ok<AGROW>
end

result_table = cell2table(rows, 'VariableNames', { ...
    'cluster_id', 'cluster_pFWE_0p05_kept', 'brain_region', 'k_voxels', ...
    'peak_mni_x', 'peak_mni_y', 'peak_mni_z', ...
    'peak_t', 'peak_p_unc', 'peak_p_FWE', 'cluster_p_FWE', ...
    'peak_voxel_i', 'peak_voxel_j', 'peak_voxel_k'});
result_table = sortrows(result_table, {'cluster_pFWE_0p05_kept', 'cluster_p_FWE', 'peak_t'}, {'descend', 'ascend', 'descend'});

csvPath = fullfile(outputDir, 'cross_run_clusters_p001_clusterFWE05.csv');
writetable(result_table, csvPath);
write_paper_cluster_table(result_table, contrastNumber, outputDir);

kept_ids = unique_clusters(kept_clusters);
voxelCsvPath = fullfile(outputDir, 'cross_run_all_voxels_p001_clusterFWE05.csv');
voxel_table = write_voxel_table(xSPM, cluster_ids, kept_ids, cluster_stats, atlas, voxelCsvPath);
write_paper_voxel_table(voxel_table, contrastNumber, outputDir);

thresholdedPath = fullfile(outputDir, 'cross_run_thresholded_p001_clusterFWE05.nii');
write_thresholded_nifti(SPM, xSPM, cluster_ids, kept_ids, thresholdedPath);

render_left_right_png(thresholdedPath, outputDir);
write_summary(outputDir, spmDir, contrastNumber, pUnc, clusterP, threshold_t, height(result_table), numel(kept_ids), atlasName);

fprintf('Cross-run SPM report exported to: %s\n', outputDir);
fprintf('Table: %s\n', csvPath);
fprintf('Voxel table: %s\n', voxelCsvPath);
fprintf('Thresholded NIfTI: %s\n', thresholdedPath);
end

function voxel_table = write_voxel_table(xSPM, cluster_ids, kept_ids, cluster_stats, atlas, outPath)
if isempty(kept_ids)
    voxel_table = cell2table(cell(0, 12), 'VariableNames', { ...
        'cluster_id', 'brain_region', 'cluster_k_voxels', 'cluster_p_FWE', ...
        'mni_x', 'mni_y', 'mni_z', 't_value', 'p_unc', ...
        'voxel_i', 'voxel_j', 'voxel_k'});
    writetable(voxel_table, outPath);
    return;
end

rows = {};
for idx = 1:numel(kept_ids)
    cid = kept_ids(idx);
    vox_idx = find(cluster_ids == cid);
    stat_idx = find([cluster_stats.id] == cid, 1, 'first');
    if isempty(stat_idx)
        cluster_k = numel(vox_idx);
        cluster_p = NaN;
        cluster_region = 'NA';
    else
        cluster_k = cluster_stats(stat_idx).k;
        cluster_p = cluster_stats(stat_idx).pFWE;
        cluster_region = cluster_stats(stat_idx).region;
    end

    for v = 1:numel(vox_idx)
        current_idx = vox_idx(v);
        xyzmm = xSPM.XYZmm(:, current_idx);
        xyzvox = xSPM.XYZ(:, current_idx);
        t_value = xSPM.Z(current_idx);
        voxel_region = atlas_query_safe(atlas, xyzmm);
        if strcmp(voxel_region, 'NA')
            voxel_region = cluster_region;
        end
        rows(end + 1, :) = {cid, voxel_region, cluster_k, cluster_p, ...
            xyzmm(1), xyzmm(2), xyzmm(3), t_value, ...
            t_uncorrected_p(t_value, xSPM.df), ...
            xyzvox(1), xyzvox(2), xyzvox(3)}; %#ok<AGROW>
    end
end

voxel_table = cell2table(rows, 'VariableNames', { ...
    'cluster_id', 'brain_region', 'cluster_k_voxels', 'cluster_p_FWE', ...
    'mni_x', 'mni_y', 'mni_z', 't_value', 'p_unc', ...
    'voxel_i', 'voxel_j', 'voxel_k'});
voxel_table = sortrows(voxel_table, {'cluster_id', 't_value'}, {'ascend', 'descend'});
writetable(voxel_table, outPath);
end

function write_paper_cluster_table(result_table, contrastNumber, outputDir)
if isempty(result_table)
    paper_table = cell2table(cell(0, 10), 'VariableNames', paper_cluster_var_names());
else
    kept = result_table(result_table.cluster_pFWE_0p05_kept == true, :);
    rows = {};
    for idx = 1:height(kept)
        rows(end + 1, :) = { ...
            contrastNumber, ...
            kept.brain_region{idx}, ...
            hemisphere_label(kept.peak_mni_x(idx)), ...
            kept.k_voxels(idx), ...
            kept.peak_mni_x(idx), kept.peak_mni_y(idx), kept.peak_mni_z(idx), ...
            kept.peak_t(idx), kept.peak_p_unc(idx), kept.cluster_p_FWE(idx)}; %#ok<AGROW>
    end
    paper_table = cell2table(rows, 'VariableNames', paper_cluster_var_names());
end
writetable(paper_table, fullfile(outputDir, 'paper_cluster_table_p001_clusterFWE05.csv'));
write_markdown_table(paper_table, fullfile(outputDir, 'paper_cluster_table_p001_clusterFWE05.md'));
end

function names = paper_cluster_var_names()
names = {'contrast', 'brain_region', 'hemisphere', 'k', ...
    'peak_mni_x', 'peak_mni_y', 'peak_mni_z', ...
    'peak_t', 'peak_p_unc', 'cluster_p_FWE'};
end

function write_paper_voxel_table(voxel_table, contrastNumber, outputDir)
if isempty(voxel_table)
    paper_table = cell2table(cell(0, 11), 'VariableNames', paper_voxel_var_names());
else
    rows = {};
    for idx = 1:height(voxel_table)
        rows(end + 1, :) = { ...
            contrastNumber, ...
            voxel_table.cluster_id(idx), ...
            voxel_table.brain_region{idx}, ...
            hemisphere_label(voxel_table.mni_x(idx)), ...
            voxel_table.cluster_k_voxels(idx), ...
            voxel_table.mni_x(idx), voxel_table.mni_y(idx), voxel_table.mni_z(idx), ...
            voxel_table.t_value(idx), voxel_table.p_unc(idx), voxel_table.cluster_p_FWE(idx)}; %#ok<AGROW>
    end
    paper_table = cell2table(rows, 'VariableNames', paper_voxel_var_names());
end
writetable(paper_table, fullfile(outputDir, 'paper_all_voxels_table_p001_clusterFWE05.csv'));
end

function names = paper_voxel_var_names()
names = {'contrast', 'cluster_id', 'brain_region', 'hemisphere', 'cluster_k', ...
    'mni_x', 'mni_y', 'mni_z', 't_value', 'p_unc', 'cluster_p_FWE'};
end

function hemi = hemisphere_label(x)
if x < 0
    hemi = 'L';
elseif x > 0
    hemi = 'R';
else
    hemi = 'Midline';
end
end

function write_markdown_table(tbl, outPath)
fid = fopen(outPath, 'w');
if fid < 0
    warning('Could not write markdown table: %s', outPath);
    return;
end
fprintf(fid, '| Brain region | Hemi | k | Peak MNI x | y | z | T | p_unc | cluster p_FWE |\n');
fprintf(fid, '|---|---:|---:|---:|---:|---:|---:|---:|---:|\n');
for idx = 1:height(tbl)
    fprintf(fid, '| %s | %s | %d | %.1f | %.1f | %.1f | %.3f | %.3g | %.3g |\n', ...
        tbl.brain_region{idx}, tbl.hemisphere{idx}, tbl.k(idx), ...
        tbl.peak_mni_x(idx), tbl.peak_mni_y(idx), tbl.peak_mni_z(idx), ...
        tbl.peak_t(idx), tbl.peak_p_unc(idx), tbl.cluster_p_FWE(idx));
end
fclose(fid);
end

function write_thresholded_nifti(SPM, xSPM, cluster_ids, kept_ids, outPath)
sourceMap = xSPM.Vspm.fname;
if ~exist(sourceMap, 'file')
    sourceMap = fullfile(SPM.swd, xSPM.Vspm.fname);
end
Vsrc = spm_vol(sourceMap);
Y = zeros(Vsrc.dim);
keep_vox = ismember(cluster_ids, kept_ids);
if any(keep_vox)
    lin_idx = sub2ind(Vsrc.dim, xSPM.XYZ(1, keep_vox), xSPM.XYZ(2, keep_vox), xSPM.XYZ(3, keep_vox));
    Y(lin_idx) = xSPM.Z(keep_vox);
end
Vout = Vsrc;
Vout.fname = outPath;
Vout.descrip = sprintf('SPM T, p_unc height T>%.4g, kept clusters=%d', xSPM.u, numel(kept_ids));
spm_write_vol(Vout, Y);
end

function render_left_right_png(niftiPath, outputDir)
V = spm_vol(niftiPath);
Y = double(spm_read_vols(V));
[I, J, K] = ndgrid(1:size(Y, 1), 1:size(Y, 2), 1:size(Y, 3));
mm = V.mat * [I(:)'; J(:)'; K(:)'; ones(1, numel(I))];
Xmm = reshape(mm(1, :), size(Y));

left = Y;
left(Xmm >= 0) = 0;
right = Y;
right(Xmm < 0) = 0;

render_hemi_mip(left, fullfile(outputDir, 'cross_run_left_hemisphere.png'), 'Left hemisphere');
render_hemi_mip(right, fullfile(outputDir, 'cross_run_right_hemisphere.png'), 'Right hemisphere');
render_bilateral_mip(left, right, fullfile(outputDir, 'cross_run_left_right_summary.png'));
end

function render_hemi_mip(Y, outPng, figTitle)
clim = image_clim(Y);
mip_sagittal = squeeze(max(Y, [], 1));
mip_coronal = squeeze(max(Y, [], 2));
mip_axial = squeeze(max(Y, [], 3));

h = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1200 380]);
subplot(1, 3, 1); imagesc(rot90(mip_sagittal)); axis image off; title('Sagittal MIP'); caxis(clim); colorbar;
subplot(1, 3, 2); imagesc(rot90(mip_coronal)); axis image off; title('Coronal MIP'); caxis(clim); colorbar;
subplot(1, 3, 3); imagesc(rot90(mip_axial)); axis image off; title('Axial MIP'); caxis(clim); colorbar;
colormap(hot);
sgtitle(figTitle, 'Interpreter', 'none');
saveas(h, outPng);
close(h);
end

function render_bilateral_mip(left, right, outPng)
clim = image_clim(left + right);
h = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1000 760]);
subplot(2, 2, 1); imagesc(rot90(squeeze(max(left, [], 1)))); axis image off; title('Left sagittal'); caxis(clim); colorbar;
subplot(2, 2, 2); imagesc(rot90(squeeze(max(right, [], 1)))); axis image off; title('Right sagittal'); caxis(clim); colorbar;
subplot(2, 2, 3); imagesc(rot90(squeeze(max(left, [], 3)))); axis image off; title('Left axial'); caxis(clim); colorbar;
subplot(2, 2, 4); imagesc(rot90(squeeze(max(right, [], 3)))); axis image off; title('Right axial'); caxis(clim); colorbar;
colormap(hot);
sgtitle('Cross-run thresholded result, left/right hemispheres', 'Interpreter', 'none');
saveas(h, outPng);
close(h);
end

function clim = image_clim(Y)
vals = Y(Y ~= 0 & isfinite(Y));
if isempty(vals)
    clim = [0, 1];
else
    clim = [0, max(vals)];
    if clim(2) <= clim(1)
        clim = [0, 1];
    end
end
end

function p = t_uncorrected_p(tValue, df)
try
    p = 1 - spm_Tcdf(tValue, df(end));
catch
    p = NaN;
end
end

function atlas = load_atlas_safe(atlasName)
atlas = [];
if isempty(atlasName)
    return;
end
try
    atlas = spm_atlas('load', atlasName);
catch ME
    warning('Could not load atlas "%s": %s', atlasName, ME.message);
    atlas = [];
end
end

function region = atlas_query_safe(atlas, xyzmm)
region = 'NA';
if isempty(atlas)
    return;
end
try
    labels = spm_atlas('query', atlas, xyzmm(:));
    if iscell(labels) && ~isempty(labels)
        region = char(labels{1});
    elseif isstring(labels) || ischar(labels)
        region = char(labels);
    elseif istable(labels) && height(labels) > 0
        region = char(labels{1, 1});
    end
catch
    region = 'NA';
end
end

function write_empty_outputs(outputDir, spmDir, contrastNumber, pUnc, clusterP)
empty_table = cell2table(cell(0, 14), 'VariableNames', { ...
    'cluster_id', 'cluster_pFWE_0p05_kept', 'brain_region', 'k_voxels', ...
    'peak_mni_x', 'peak_mni_y', 'peak_mni_z', ...
    'peak_t', 'peak_p_unc', 'peak_p_FWE', 'cluster_p_FWE', ...
    'peak_voxel_i', 'peak_voxel_j', 'peak_voxel_k'});
writetable(empty_table, fullfile(outputDir, 'cross_run_clusters_p001_clusterFWE05.csv'));
empty_voxel_table = cell2table(cell(0, 12), 'VariableNames', { ...
    'cluster_id', 'brain_region', 'cluster_k_voxels', 'cluster_p_FWE', ...
    'mni_x', 'mni_y', 'mni_z', 't_value', 'p_unc', ...
    'voxel_i', 'voxel_j', 'voxel_k'});
writetable(empty_voxel_table, fullfile(outputDir, 'cross_run_all_voxels_p001_clusterFWE05.csv'));
write_summary(outputDir, spmDir, contrastNumber, pUnc, clusterP, NaN, 0, 0, '');
end

function write_summary(outputDir, spmDir, contrastNumber, pUnc, clusterP, thresholdT, nClusters, nKept, atlasName)
fid = fopen(fullfile(outputDir, 'cross_run_report_summary.txt'), 'w');
fprintf(fid, 'spmDir=%s\n', spmDir);
fprintf(fid, 'contrastNumber=%d\n', contrastNumber);
fprintf(fid, 'voxel_p_unc=%g\n', pUnc);
fprintf(fid, 'cluster_p_FWE=%g\n', clusterP);
fprintf(fid, 'threshold_t=%g\n', thresholdT);
fprintf(fid, 'n_suprathreshold_clusters=%d\n', nClusters);
fprintf(fid, 'n_clusters_kept_cluster_p_FWE=%d\n', nKept);
fprintf(fid, 'atlasName=%s\n', atlasName);
fclose(fid);
end

function token = p_token(pValue)
token = strrep(num2str(pValue, '%.6g'), '.', 'p');
end
