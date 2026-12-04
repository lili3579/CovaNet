import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint  # 引入显存优化检查点
from .layers import *


class Stage(nn.Module):
    def __init__(self, device, cx, cg, stage_idx, total_stages, eta_fixed):
        super(Stage, self).__init__()
        self.device = device
        self.stage_idx = stage_idx
        self.total_stages = total_stages
        self.hidden_dim = 40

        # --- 固定步长 ---
        self.eta_fixed = eta_fixed
        
        # --- 可学习步长(GF2) ---
        # self.eta_x = nn.Parameter(torch.tensor([0.5413], device=self.device))    # softplus(0.5413) ≈ 1.0
        # self.eta_c = nn.Parameter(torch.tensor([0.5413], device=self.device))
        # self.eta_s = nn.Parameter(torch.tensor([0.5413], device=self.device))

        self.alpha = nn.Parameter(torch.tensor([0.5], device=self.device))   # 0.5
        self.beta  = nn.Parameter(torch.tensor([1.0], device=self.device))

        # lambda: 正则化权重，初始 softplus(0.5413)≈1.0 
        self.lambda1 = nn.Parameter(torch.tensor([0.5413], device=self.device))   
        self.lambda2 = nn.Parameter(torch.tensor([0.5413], device=self.device))
        self.lambda3 = nn.Parameter(torch.tensor([0.5413], device=self.device))

        self.zeta_x = nn.Parameter(torch.tensor([-7.0], device=self.device))
        self.zeta_s = nn.Parameter(torch.tensor([-5.0], device=self.device))   # softplus(-5)≈0.0067

        # --- 物理退化建模网络 ---
        self.net_A   = MultiScaleCNNExtractor(in_channels=cx, embed_dim=cx).to(device)
        self.net_A_T = MultiScaleCNNExtractor(in_channels=cx, embed_dim=cx).to(device)

        # --- 跨模态共有空间对齐网络 ---
        self.net_Bx = BxOperator(in_c=cx, feat_c=self.hidden_dim).to(device)
        self.net_Bc = BcOperator(in_c=cg, feat_c=self.hidden_dim).to(device)

        # --- 隐式深度先验网络 ---
        self.up_x   = nn.Conv2d(cx, self.hidden_dim, kernel_size=1).to(device)
        self.net_Rx = nn.Sequential(MultiDirectionScanBlock(self.hidden_dim).to(device),
                                     MultiDirectionScanBlock(self.hidden_dim).to(device))
        self.down_x = nn.Conv2d(self.hidden_dim, cx, kernel_size=1).to(device)

        self.up_c   = nn.Conv2d(cg, self.hidden_dim, kernel_size=1).to(device)
        self.net_Rc = nn.Sequential(MultiDirectionScanBlock(self.hidden_dim).to(device),
                                     MultiDirectionScanBlock(self.hidden_dim).to(device))
        self.down_c = nn.Conv2d(self.hidden_dim, cg, kernel_size=1).to(device)

        self.up_s   = nn.Conv2d(cg, self.hidden_dim, kernel_size=1).to(device)
        self.net_Rs = nn.Sequential(*[LocalDetailBlock(self.hidden_dim).to(device) for _ in range(3)])
        self.down_s = nn.Conv2d(self.hidden_dim, cg, kernel_size=1).to(device)

        # ============ 梯度域投影 ============
        self.grad_up_x,   self.grad_down_x = nn.Conv2d(cx, self.hidden_dim, 1).to(device), nn.Conv2d(self.hidden_dim, cx, 1).to(device)
        self.grad_up_c,   self.grad_down_c = nn.Conv2d(cg, self.hidden_dim, 1).to(device), nn.Conv2d(self.hidden_dim, cg, 1).to(device)
        self.grad_up_s,   self.grad_down_s = nn.Conv2d(cg, self.hidden_dim, 1).to(device), nn.Conv2d(self.hidden_dim, cg, 1).to(device)

        # ============ 动量模块 ============
        self.momentum_x = CrossStageGradientMomentum(stage_idx, self.hidden_dim, scale_factor=0.5).to(device)   #0.5
        self.momentum_c = CrossStageGradientMomentum(stage_idx, self.hidden_dim, scale_factor=0.5).to(device)
        self.momentum_s = CrossStageGradientMomentum(stage_idx, self.hidden_dim, scale_factor=0.3).to(device)    #0.3
    
    def local_covariance(self, z_s, z_x, box):
        mean_s = box(z_s)
        mean_x = box(z_x)
        C_sx = box((z_s - mean_s) * (z_x - mean_x))
        C_sx = torch.clamp(C_sx, -10.0, 10.0)
        return C_sx, mean_s, mean_x

    def _inner_forward(self, Y_in, G, X, C, S, hist_x, hist_c, hist_s):
        # --- 固定步长 ---
        eta_x_val = self.eta_fixed  
        eta_c_val = self.eta_fixed
        eta_s_val = self.eta_fixed

        # --- 可学习步长（GF2）---
        # eta_x_val = F.softplus(self.eta_x)
        # eta_c_val = F.softplus(self.eta_c)
        # eta_s_val = F.softplus(self.eta_s)

        alpha_val = F.softplus(self.alpha)
        beta_val = F.softplus(self.beta)

        zeta_x_val = F.softplus(self.zeta_x)
        zeta_s_val = F.softplus(self.zeta_s)

        lam1 = F.softplus(self.lambda1)
        lam2 = F.softplus(self.lambda2)
        lam3 = F.softplus(self.lambda3)

        box = lambda t: F.avg_pool2d(t, 11, stride=1, padding=5, count_include_pad=False)

        # ------------------ X-Update ------------------

        AX_minus_Y = self.net_A(X) - Y_in
        term1_x = 2 * self.net_A_T(AX_minus_Y)

        BxX_minus_BcC = self.net_Bx(X) - self.net_Bc(C)
        term2_x = 2 * alpha_val * self.net_Bx.adjoint(BxX_minus_BcC)

        Z_s = torch.clamp(self.net_Bc(S), -6.0, 6.0)
        Z_x = torch.clamp(self.net_Bx(X), -6.0, 6.0)
        C_sx, mean_s, mean_x = self.local_covariance(Z_s, Z_x, box)

        tmp_x = box(C_sx * (Z_s - mean_s))
        Psi_x_cov = tmp_x - box(tmp_x)
        Psi_x_cov = safe_term(Psi_x_cov, clip=20.0)
        Psi_x_cov = self.net_Bx.adjoint(Psi_x_cov)

        D_x = term1_x + term2_x + 2 * zeta_x_val * Psi_x_cov
        prior_x = lam1 * self.down_x(self.net_Rx(self.up_x(X)))
        g_x = D_x + prior_x

        g_x_feat = self.grad_up_x(g_x)
        m_x_feat = self.momentum_x(g_x_feat, hist_x)
        m_x = self.grad_down_x(m_x_feat)

        X_new = X - eta_x_val * m_x

        # ------------------ C-Update ------------------

        CS_minus_G = C + S - G
        term1_c = 2 * beta_val * CS_minus_G
        BcC_minus_BxX = self.net_Bc(C) - self.net_Bx(X_new)
        term2_c = 2 * alpha_val * self.net_Bc.adjoint(BcC_minus_BxX)

        D_c = term1_c + term2_c
        prior_c = lam2 * self.down_c(self.net_Rc(self.up_c(C)))
        g_c = D_c + prior_c

        g_c_feat = self.grad_up_c(g_c)
        m_c_feat = self.momentum_c(g_c_feat, hist_c)
        m_c = self.grad_down_c(m_c_feat)

        C_new = C - eta_c_val * m_c

        # ------------------ S-Update ------------------

        SC_minus_G = S + C_new - G
        term1_s = 2 * beta_val * SC_minus_G

        Z_s = torch.clamp(self.net_Bc(S), -6.0, 6.0)
        Z_x = torch.clamp(self.net_Bx(X_new), -6.0, 6.0)
        C_sx, mean_s, mean_x = self.local_covariance(Z_s, Z_x, box)

        tmp_s = box(C_sx * (Z_x - mean_x))
        Psi_s_cov = tmp_s - box(tmp_s)
        Psi_s_cov = safe_term(Psi_s_cov, clip=20.0)
        Psi_s_cov = self.net_Bc.adjoint(Psi_s_cov)

        D_s = term1_s + 2 * zeta_s_val * Psi_s_cov
        prior_s = lam3 * self.down_s(self.net_Rs(self.up_s(S)))
        g_s = D_s + prior_s

        g_s_feat = self.grad_up_s(g_s)
        m_s_feat = self.momentum_s(g_s_feat, hist_s)
        m_s = self.grad_down_s(m_s_feat)

        S_new = S - eta_s_val * m_s

        # ------------------ History ------------------

        if self.stage_idx < self.total_stages - 1:
            if hist_x is None:
                new_hist_x, new_hist_c, new_hist_s = g_x_feat, g_c_feat, g_s_feat
            else:
                new_hist_x = torch.cat([g_x_feat, hist_x], dim=1)
                new_hist_c = torch.cat([g_c_feat, hist_c], dim=1)
                new_hist_s = torch.cat([g_s_feat, hist_s], dim=1)
        else:
            new_hist_x, new_hist_c, new_hist_s = None, None, None

        return X_new, C_new, S_new, new_hist_x, new_hist_c, new_hist_s

    def forward(self, Y_in, G, X, C, S, hist_x=None, hist_c=None, hist_s=None):
        if self.training:
            return checkpoint(self._inner_forward, Y_in, G, X, C, S, hist_x, hist_c, hist_s, use_reentrant=False)
        else:
            return self._inner_forward(Y_in, G, X, C, S, hist_x, hist_c, hist_s)


# ==================== CovaNet ====================
class CovaNet(nn.Module):
    def __init__(self, L_up_channel, pan_channel, pan_target_channel, ms_target_channel, head_channel, dropout):
        super(CovaNet, self).__init__()
        self.N_iter = 4
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        cx = ms_target_channel
        cg = pan_target_channel

        eta_fixed = 1.18    # 步长参数
        self.network = nn.ModuleList([
            Stage(self.device, cx=cx, cg=cg, stage_idx=i, total_stages=self.N_iter, eta_fixed=eta_fixed)
            for i in range(self.N_iter)
        ])

        in_c_total = cx + cg
        self.layers1 = init_net(in_channels=in_c_total, out_channels=cx).to(self.device)
       
        self.split_gate = SplitGate(in_c_total, cg).to(self.device)
        self.res_c = init_net(in_channels=in_c_total, out_channels=cg).to(self.device)
        self.res_s = init_net(in_channels=in_c_total, out_channels=cg).to(self.device)

    def forward(self, pan, ms, lms):
        Y_in = lms
        G = pan
        x_cat = torch.cat((lms, pan), dim=1)

        X = self.layers1(x_cat) + lms

        mask, C_base, S_base = self.split_gate(x_cat, G)   # C_base + S_base = G
        C = C_base + self.res_c(x_cat)
        S = S_base + self.res_s(x_cat)

        hist_x, hist_c, hist_s = None, None, None

        for i in range(self.N_iter):
            X, C, S, hist_x, hist_c, hist_s = self.network[i](
                Y_in, G, X, C, S, hist_x, hist_c, hist_s
            )

        result = X + lms
        return result

    def name(self):
        return 'CovaNet'