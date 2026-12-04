addpath(genpath('./Quality_Indices'));
addpath(genpath('./Tools'));
% =============================================================
%  WFANet_batch_eval_withToolbox.m
%  toolbox ԭ  indexes_evaluation()  ͼ
%    м PSNR  Q8
% =============================================================
clear; clc;

%%·
sr_dir  = '../results/wv3/example';     % CovaNet *.mat
gt_mat  = '../../datasets/GT/GT_WV3_batch.mat';          %  BCHW  GT
sr_var  = 'sr';   % *.mat  SRı
gt_var  = 'GT';   % GT_batch.mat  GTı
%%/ָ ( indexes_evaluationһ)
sensor   = 'WV3';  ratio  = 4;  L = 11;   % 11 for WV3 and QB; 10 for GF2
val_bit  = 2^L - 1;                % 2047
Qblocks_size = 32; flag_cut_bounds = 1; dim_cut = 21; thvalues = 0;

%% ---------- ��ȡ GT ------------
gt_data = load(gt_mat, gt_var);
GT_all  = gt_data.(gt_var);            % [B C H W]
if ndims(GT_all)~=4, error('GT ά��ӦΪ (B,C,H,W)'); end
[B,C,H,W] = size(GT_all);
fprintf('>> Loaded GT batch : [%d  %d  %d  %d]\n', B,C,H,W);

%% ---------- SR �б� (��Ȼ����) ----
sr_files = dir(fullfile(sr_dir,'*.mat'));
if isempty(sr_files), error('SR mat �ļ���Ϊ��'); end

% --- ��Ȼ������ȡ�ļ����е����һ������ ---
fileIdx  = zeros(numel(sr_files),1);
for i = 1:numel(sr_files)
    tok = regexp(sr_files(i).name,'(\d+)(?=[^0-9]*$)','match'); % ĩβ����
    fileIdx(i) = str2double(tok{1});
end
[~,order] = sort(fileIdx);          % ����ֵ����
sr_files  = sr_files(order);

assert(numel(sr_files)==B, ...
    'SR �ļ�����(%d) �� GT(%d) ��һ��', numel(sr_files), B);

%% ---------- ������� --------------
PSNRs = zeros(B,1); Q2ns = PSNRs; SAMs = PSNRs;
ERGASs = PSNRs; Q8s = PSNRs;

%% ========== ��ͼ���� =============
for k = 1:B
    % 1) �� SR
    S = load(fullfile(sr_dir, sr_files(k).name), sr_var);
    I_SR = double(S.(sr_var));           % [H W C] 0~2047

    % ���ݴ�������� (C,H,W) �Զ�ת
    if size(I_SR,3) ~= C
        I_SR = permute(I_SR,[2 3 1]);    % (C,H,W)->(H,W,C)
    end

    % 2) GT
    I_GT = double(permute( squeeze(GT_all(k,:,:,:)), [2 3 1] )); % [H W C]

    % 3) toolbox ָ�� (Q2n/SAM/ERGAS)
    [~, SAM_val, ERGAS_val, ~, Q2n_val] = ...
        indexes_evaluation(I_SR,I_GT,ratio,L,...
                           Qblocks_size,flag_cut_bounds,dim_cut,thvalues);

    % 4) PSNR
    % 4) PSNR (per band then averaged)
    PSNRs_band = zeros(1, size(I_SR, 3));  % ͨ���� C
    for c = 1:size(I_SR, 3)
        diff = double(I_SR(:,:,c)) - double(I_GT(:,:,c));
        mse  = mean(diff(:).^2);  % �� չƽ���ֵ���������
        PSNRs_band(c) = 10 * log10((val_bit^2) / mse);
    end
    PSNRs(k) = mean(PSNRs_band);  % ƽ��ͨ�� PSNR


    % 5) Q8 (ͨ��ƽ���� img_qi) ���� img_qi ���� uint16
    qtmp = zeros(1,C);
    for c = 1:C
        qtmp(c) = img_qi(uint16(I_GT(:,:,c)), uint16(I_SR(:,:,c)), 8);
    end
    Q8s(k)    = mean(qtmp);

    % ������
    Q2ns(k)   = Q2n_val;  SAMs(k) = SAM_val;  ERGASs(k) = ERGAS_val;

    fprintf('Img %-3d | PSNR %.3f | Q2n %.3f | SAM %.3f | ERGAS %.3f \n' ,...
            k, PSNRs(k), Q2ns(k), SAMs(k), ERGASs(k));
end

%% ---------- ���� ------------------
fprintf('\n================  Batch?Average  ================\n');
fprintf('PSNR   (dB) : %.3f\n' , mean(PSNRs ));
fprintf('Q2n    (�� ) : %.3f\n' , mean(Q2ns));
fprintf('SAM    (�� ) : %.3f��\n', mean(SAMs ));
fprintf('ERGAS  (�� ) : %.3f\n' , mean(ERGASs));% =============================================================
