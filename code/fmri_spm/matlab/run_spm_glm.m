function run_spm_glm(subj_id, fmriprep_dir, output_dir, tr)
% SPM12 First Level GLM Batch Script
    % --- 1. 初始化 SPM ---
    spm_path = getenv('SPM_PATH');
    if isempty(spm_path)
        spm_path = 'REPLACE_ME_DATA_ROOT/software/spm'; % 修改为你的实际路径
    end
    
    if ~exist(spm_path, 'dir')
        error('找不到 SPM 安装路径：%s', spm_path);
    end
    fprintf('SPM Version: %s\n', spm('Ver'));
    addpath(spm_path);
    spm('Defaults', 'fMRI');
    spm_jobman('initcfg');

    % --- 2. 参数设置 ---
    subj_str = sprintf('sub-%s', subj_id);
    func_dir = fullfile(fmriprep_dir, subj_str, 'func');
    events_dir = fullfile('REPLACE_ME_PROJECT_ROOT/fmri/processed_events/', subj_str, 'func');
    out_subj_dir = fullfile(output_dir, subj_str);

    % 验证输入目录
    if ~exist(fmriprep_dir, 'dir')
        error('预处理目录不存在：%s', fmriprep_dir);
    end
    
    if ~exist(func_dir, 'dir')
        error('func 目录不存在：%s', func_dir);
    end
    
    % 创建输出目录
    if ~exist(out_subj_dir, 'dir')
        mkdir(out_subj_dir);
    end

    fprintf('Processing %s...\n', subj_str);

    % --- 查找文件 ---
    bold_pattern = sprintf('^%s_task-read_run-.*_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz$', subj_str);
    events_pattern = sprintf('^%s_task-read_run-.*_events.tsv$', subj_str);
    confounds_pattern = sprintf('^%s_task-read_run-.*_desc-confounds_timeseries.tsv$', subj_str);

    bold_files = spm_select('FPList', func_dir, bold_pattern);
    events_files = spm_select('FPList', events_dir, events_pattern);
    confounds_files = spm_select('FPList', func_dir, confounds_pattern);

    n_runs = size(bold_files, 1);
    if n_runs == 0
        error('在%s中未找到 BOLD 文件 (pattern: %s)', func_dir, bold_pattern);
    end

    % 验证文件数量匹配
    n_events = size(events_files, 1);
    n_confounds = size(confounds_files, 1);
    
    if n_events ~= n_runs || n_confounds ~= n_runs
        warning('文件数量不匹配：BOLD=%d, Events=%d, Confounds=%d', n_runs, n_events, n_confounds);
        n_runs = min([n_runs, n_events, n_confounds]);
        if n_runs == 0
            error('没有匹配的文件组合可用于处理');
        end
    end

    fprintf('为%s找到%d个 run...\n', subj_str, n_runs);

    % --- 4. 构建 matlabbatch (按照SPM GUI标准格式) ---
    clear matlabbatch
    
    % === Batch 1: Model Specification ===
    matlabbatch{1}.spm.stats.fmri_spec.dir = {out_subj_dir};
    matlabbatch{1}.spm.stats.fmri_spec.timing.units = 'secs';
    matlabbatch{1}.spm.stats.fmri_spec.timing.RT = tr;
    matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t = 16;
    matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t0 = 8;
    matlabbatch{1}.spm.stats.fmri_spec.bases.hrf.derivs = [0 0];
    matlabbatch{1}.spm.stats.fmri_spec.volt = 1;
    matlabbatch{1}.spm.stats.fmri_spec.global = 'None';
    matlabbatch{1}.spm.stats.fmri_spec.mthresh = 0.8;
    matlabbatch{1}.spm.stats.fmri_spec.mask = {''};
    matlabbatch{1}.spm.stats.fmri_spec.cvi = 'AR(1)';
    
    % 初始化所有会话
    for i = 1:n_runs
        bold = deblank(bold_files(i,:));
        events = deblank(events_files(i,:));
        conf_tsv = deblank(confounds_files(i,:));
        
        % === 读取 Events ===
        E = readtable(events, 'FileType','text','Delimiter','\t');
        valid = strcmp(E.trial_type,'sentence') & ~isnan(E.onset) & ~isnan(E.duration) & ~isnan(E.modulation);
        E = E(valid, :);
        if height(E) < 5, continue; end
        
        % === scans ===
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).scans = {bold};
        
        % === 条件设置 ===
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond = struct('name', {}, 'onset', {}, 'duration', {}, 'tmod', {}, 'pmod', {}, 'orth', {});
        
        % 第一个条件 (sentence)
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond(1).name = 'sentence';
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond(1).onset = E.onset;
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond(1).duration = E.duration;
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond(1).tmod = 1;
        
        % pmod 设置
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond(1).pmod = struct('name', {}, 'param', {}, 'poly', {});
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond(1).pmod(1).name = {'modulation'};
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond(1).pmod(1).param = E.modulation;
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond(1).pmod(1).poly = 1;
        
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).cond(1).orth = 1;
        
        % === 协变量设置 ===
        if exist(conf_tsv, 'file')
            T = readtable(conf_tsv, 'FileType','text','Delimiter','\t');
            vars = T.Properties.VariableNames;
            cols = {};
            
            % 选择协变量列
            idx = startsWith(vars, 'aroma_motion_');
            if sum(idx)>0, cols = [cols, vars(idx)]; cols = cols(1:min(6,end)); end
            if any(strcmp(vars,'white_matter')), cols = [cols, 'white_matter']; end
            if any(strcmp(vars,'csf')), cols = [cols, 'csf']; end
            
            % 设置协变量结构
            if ~isempty(cols)
                % 从 table 提取为 numeric 矩阵
                conf_data = T{:, cols};  % 使用 {} 提取为 numeric
                
                % 确保是 double 类型
                conf_data = double(conf_data);
                
                % 填充 NaN/Inf 为 0
                conf_data(isnan(conf_data)) = 0;
                conf_data(isinf(conf_data)) = 0;
                
                % 初始化 regress 结构
                matlabbatch{1}.spm.stats.fmri_spec.sess(i).regress = struct('name', {}, 'val', {});
                
                % 为每个协变量创建结构
                for r = 1:size(conf_data, 2)
                    matlabbatch{1}.spm.stats.fmri_spec.sess(i).regress(r).name = sprintf('confound_%s', cols{r});
                    matlabbatch{1}.spm.stats.fmri_spec.sess(i).regress(r).val = conf_data(:, r);  % 确保是列向量
                    
                    % 调试输出
                    fprintf('  Regress %d: %s, size=%s, class=%s\n', ...
                        r, matlabbatch{1}.spm.stats.fmri_spec.sess(i).regress(r).name, ...
                        mat2str(size(matlabbatch{1}.spm.stats.fmri_spec.sess(i).regress(r).val)), ...
                        class(matlabbatch{1}.spm.stats.fmri_spec.sess(i).regress(r).val));
                end
            else
                % 如果没有协变量，初始化为空结构
                matlabbatch{1}.spm.stats.fmri_spec.sess(i).regress = struct('name', {}, 'val', {});
            end
        else
            % 如果协变量文件不存在，初始化为空结构
            matlabbatch{1}.spm.stats.fmri_spec.sess(i).regress = struct('name', {}, 'val', {});
        end
        
        % === 其他会话参数 ===
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).multi = {''};
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).multi_reg = {''};
        matlabbatch{1}.spm.stats.fmri_spec.sess(i).hpf = 128;
    end
    
    % 因素设置 (如果需要的话)
    matlabbatch{1}.spm.stats.fmri_spec.fact = struct('name', {}, 'levels', {});

    % === Batch 2: Model Estimation ===
    matlabbatch{2}.spm.stats.fmri_est.spmmat = {fullfile(out_subj_dir, 'SPM.mat')};
    matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

    % === Batch 3: Contrasts ===
    matlabbatch{3}.spm.stats.con.spmmat = {fullfile(out_subj_dir, 'SPM.mat')};
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.name = 'sentence>baseline';
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = [0 1];
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';

    % --- 5. 运行批处理 ---
    try
        fprintf('\n--- Running SPM Batch ---\n');
        spm_jobman('run', matlabbatch);
        fprintf('✅ SPM GLM completed for %s\n', subj_str);
        
        fprintf('\n=== Results ===\n');
        system(sprintf('ls -lh %s/spmT_*.nii %s/con_*.nii 2>/dev/null | head -5', out_subj_dir, out_subj_dir));
        
    catch ME
        disp(ME.message);
        rethrow(ME);
    end

end