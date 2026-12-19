function run_spm_second_level_batch(matlabbatch, outputDir)
% Run L2 design, estimation, and contrasts sequentially with validation.

spmMatPath = fullfile(outputDir, 'SPM.mat');

spm_jobman('run', matlabbatch(1));
if exist(spmMatPath, 'file') ~= 2
    error('Factorial design did not create SPM.mat: %s', spmMatPath);
end

spm_jobman('run', matlabbatch(2));
if exist(fullfile(outputDir, 'beta_0001.nii'), 'file') ~= 2
    error('Second-level model estimation did not create beta_0001.nii in %s', outputDir);
end

spm_jobman('run', matlabbatch(3));
end
