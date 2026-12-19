function qc_spm_contrasts(root_dir, out_dir, p_unc)
% qc_spm_contrasts - Batch QC for SPM first-level contrasts (spmT_*.nii)
% Usage:
%   qc_spm_contrasts('/path/to/glm_results', '/path/to/qc_out', 0.001)
%
% Outputs:
%   - qc_spm_contrasts_report.csv
%   - PNG MIP images per spmT map

if nargin < 1 || isempty(root_dir)
    error('root_dir is required');
end
if nargin < 2 || isempty(out_dir)
    out_dir = fullfile(root_dir, 'qc_spm_contrasts');
end
if nargin < 3 || isempty(p_unc)
    p_unc = 0.001;
end

if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

spmT_files = dir(fullfile(root_dir, '**', 'spmT_*.nii'));
if isempty(spmT_files)
    fprintf('No spmT_*.nii found under %s\n', root_dir);
    return;
end

report_path = fullfile(out_dir, 'qc_spm_contrasts_report.csv');
fid = fopen(report_path, 'w');
fprintf(fid, 'spmT_path,spmMat_path,df,thr_p,thr_t,max_t,voxels_gt_thr,clusters_gt_thr,max_cluster_size\n');

for i = 1:numel(spmT_files)
    spmT_path = fullfile(spmT_files(i).folder, spmT_files(i).name);
    spmMat_path = fullfile(spmT_files(i).folder, 'SPM.mat');

    df = NaN;
    tthr = NaN;
    if exist(spmMat_path, 'file')
        try
            SPM_load = load(spmMat_path, 'SPM');
            df = SPM_load.SPM.xX.erdf;
            tthr = spm_invTcdf(1 - p_unc, df);
        catch
            df = NaN;
            tthr = NaN;
        end
    end

    V = spm_vol(spmT_path);
    T = spm_read_vols(V);
    T = double(T);
    max_t = max(T(~isnan(T)));

    voxels_gt = NaN;
    clusters_gt = NaN;
    max_cluster = NaN;
    if ~isnan(tthr)
        mask = T > tthr;
        voxels_gt = sum(mask(:));
        if voxels_gt > 0
            [L, num] = spm_bwlabel(mask, 26);
            clusters_gt = num;
            if num > 0
                counts = accumarray(L(L > 0), 1);
                max_cluster = max(counts);
            else
                max_cluster = 0;
            end
        else
            clusters_gt = 0;
            max_cluster = 0;
        end
    end

    fprintf(fid, '"%s","%s",%.6f,%.6f,%.6f,%.6f,%d,%d,%d\n', ...
        spmT_path, spmMat_path, df, p_unc, tthr, max_t, ...
        int32(voxels_gt), int32(clusters_gt), int32(max_cluster));

    % Quick MIP visualization (positive T only)
    try
        mip_xy = squeeze(max(T, [], 3));
        mip_xz = squeeze(max(T, [], 2));
        mip_yz = squeeze(max(T, [], 1));

        h = figure('Visible', 'off', 'Color', 'w');
        subplot(1,3,1); imagesc(mip_xy'); axis image off; title('MIP XY');
        subplot(1,3,2); imagesc(mip_xz'); axis image off; title('MIP XZ');
        subplot(1,3,3); imagesc(mip_yz'); axis image off; title('MIP YZ');
        colormap('hot');

        [~, name, ~] = fileparts(spmT_files(i).name);
        out_png = fullfile(out_dir, [name, '_mip.png']);
        saveas(h, out_png);
        close(h);
    catch
        % Ignore visualization errors for headless runs
    end
end

fclose(fid);
fprintf('QC report saved: %s\n', report_path);
fprintf('MIP images saved in: %s\n', out_dir);
end

