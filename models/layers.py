import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================================
# 1. 原有公共组件 
# =========================================================================
class init_net(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(init_net, self).__init__()
        self.conv_up = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.block1 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv_down = nn.Conv2d(32, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv_up(x)
        x = self.block1(x)
        x = self.conv_down(x)
        return x

class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        N, C, H, W = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps
        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_tensors
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)
        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1. / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(dim=0), None

class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
        self.eps = eps
    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


# =========================================================================
# 2. BxOperator / BcOperator (全局-局部协同对齐)
# =========================================================================
class GlobalLocalAlignmentBlock(nn.Module):
    """
    全局-局部协同表征映射模块
    用于 Bx / Bc，将 X、C 或 S 映射到统一的 hidden_dim 表征空间，
    便于后续共享一致性约束与局部协方差计算。
    由局部卷积、膨胀卷积和全局通道调制共同完成多尺度结构表征。
    """
    def __init__(self, in_c, feat_c):
        super().__init__()
        self.local_branch = nn.Sequential(
            nn.Conv2d(in_c, feat_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_c, feat_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_c, feat_c, kernel_size=3, padding=1),
        )

        # ===== 轻量多尺度分支: 分组膨胀卷积,参数量可控 =====
        # groups=4: 把全连接卷积(feat_c*feat_c*9)压缩到约1/10的参数量
        self.dilated_branch = nn.Sequential(
            nn.Conv2d(feat_c, feat_c, kernel_size=3, padding=2, dilation=2, groups=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_c, feat_c, kernel_size=1)   # 1x1做跨组信息融合,弥补分组卷积组间不通信的问题
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_fc = nn.Sequential(
            nn.Conv2d(feat_c, feat_c // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_c // 2, feat_c, kernel_size=1),
            nn.Sigmoid()
        )
        self.fusion = nn.Conv2d(feat_c, feat_c, kernel_size=1)

    def forward(self, x):
        local_feat = self.local_branch(x)
        local_feat = local_feat + self.dilated_branch(local_feat)   # 残差式叠加,不需要额外的拼接融合层
        global_weight = self.global_fc(self.global_pool(local_feat))
        out = local_feat * global_weight
        return self.fusion(out)

class BxOperator(nn.Module):
    def __init__(self, in_c, feat_c=40):
        super().__init__()
        self.op = GlobalLocalAlignmentBlock(in_c, feat_c)
        self.op_T = nn.Conv2d(feat_c, in_c, kernel_size=3, padding=1)
    def forward(self, x): return self.op(x)
    def adjoint(self, f): return self.op_T(f)

class BcOperator(nn.Module):
    def __init__(self, in_c, feat_c=40):
        super().__init__()
        self.op = GlobalLocalAlignmentBlock(in_c, feat_c)
        self.op_T = nn.Conv2d(feat_c, in_c, kernel_size=3, padding=1)
    def forward(self, x): return self.op(x)
    def adjoint(self, f): return self.op_T(f)


# =========================================================================
# 3. MultiDirectionScanBlock (多方向长核上下文建模)
# =========================================================================
class MultiDirectionScanBlock(nn.Module):
    """
    多方向长核上下文建模模块
    主要用于 X 和 C 的上下文型先验建模，通过水平/垂直长核深度卷积
    提取不同方向的空间结构，并利用逐像素 softmax 自适应选择各方向响应。
    注意：这里是多方向卷积建模，不是真正的 Mamba / SSM 顺序扫描。
    """
    def __init__(self, c):
        super().__init__()
        self.scan_hf = nn.Conv2d(c, c, kernel_size=(1, 9), padding=(0, 4), groups=c)
        self.scan_hb = nn.Conv2d(c, c, kernel_size=(1, 9), padding=(0, 4), groups=c)
        self.scan_vf = nn.Conv2d(c, c, kernel_size=(9, 1), padding=(4, 0), groups=c)
        self.scan_vb = nn.Conv2d(c, c, kernel_size=(9, 1), padding=(4, 0), groups=c)

        self.channel_mixer = nn.Conv2d(c, c, kernel_size=1)

        # 对4个方向分支各做 avg+max pool(沿通道维度压成1通道),拼成8通道的空间描述子
        self.spatial_select = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 4, kernel_size=5, padding=2)   # 输出4个分支各自的空间权重图
        )

        self.gate = nn.Sequential(nn.Conv2d(c, c, kernel_size=1), nn.Sigmoid())
        self.fusion = nn.Conv2d(c, c, kernel_size=1)

    def forward(self, x):
        f_hf = self.scan_hf(x)
        f_hb = self.scan_hb(x)
        f_vf = self.scan_vf(x)
        f_vb = self.scan_vb(x)
        branches = [f_hf, f_hb, f_vf, f_vb]

        # 每个分支: 通道avg + 通道max,拼接成空间描述(不依赖通道数c,参数量很省)
        pooled = []
        for b in branches:
            pooled.append(b.mean(dim=1, keepdim=True))
            pooled.append(b.max(dim=1, keepdim=True)[0])
        pooled_cat = torch.cat(pooled, dim=1)                      # (B, 8, H, W)

        weights = torch.softmax(self.spatial_select(pooled_cat), dim=1)  # (B, 4, H, W), 逐像素、4分支间softmax

        scanned = sum(branches[i] * weights[:, i:i+1] for i in range(4))
        scanned = self.channel_mixer(scanned)

        gate_weight = self.gate(x)
        out = self.fusion(scanned)
        return x + out * gate_weight


# =========================================================================
# 4. LocalDetailBlock (纯局部高性能 CNN 门控细节提取块)
# =========================================================================
class LocalDetailBlock(nn.Module):
    """
    面向 S 的局部细节型先验模块
    以深度卷积和乘法门控为主要空间建模方式，强调局部纹理与指导图像特有结构，
    避免像 X / C 先验那样进行显式的大范围空间上下文传播。
    SCA 中的全局池化仅用于生成通道调制权重，不直接进行长程空间特征交互。
    """
    def __init__(self, c):
        super().__init__()
        dw_channel = c * 2
        self.conv1 = nn.Conv2d(c, dw_channel, kernel_size=1)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, kernel_size=3, padding=1, groups=dw_channel)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, kernel_size=1)
        
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, kernel_size=1)
        )
        
        self.conv4 = nn.Conv2d(c, c * 2, kernel_size=1)
        self.conv5 = nn.Conv2d(c, c, kernel_size=1)

        # 新增：两个可学习残差缩放因子
        self.res_scale1 = nn.Parameter(torch.tensor([0.5], requires_grad=True))
        self.res_scale2 = nn.Parameter(torch.tensor([0.5], requires_grad=True))

    def forward(self, x):
        identity = x

        # 局部纹理增强分支
        feat = self.conv1(x)
        feat = self.conv2(feat)
        feat = self.sg(feat)
        feat = feat * self.sca(feat)
        feat = self.conv3(feat)
        y = identity + feat * self.res_scale1
        
        # 局部感知对齐混洗分支
        feat2 = self.conv4(y)
        feat2 = self.sg(feat2)
        feat2 = self.conv5(feat2)
        return y + feat2 * self.res_scale2
        


# =========================================================================
# 5. 核心多尺度频域提取组件
# =========================================================================
class MultiScaleCNNExtractor(nn.Module):
    """
    空间-频域多尺度特征提取模块
    将输入特征划分为三个分支，分别采用普通卷积、膨胀卷积和 FFT 频域变换，
    联合建模局部结构、较大感受野结构和频率响应，
    最后通过 1x1 卷积融合到指定的 embed_dim 空间。
    """
    def __init__(self, in_channels, embed_dim):
        super().__init__()
        self.inter_channels = 96 
        assert self.inter_channels % 3 == 0, "中间通道必须能均分为3份"
        self.branch_channels = self.inter_channels // 3 

        self.initial = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1, padding=0)
        self.conv_d1 = nn.Conv2d(self.branch_channels, self.branch_channels, kernel_size=3, padding=1, dilation=1)
        self.conv_d2 = nn.Conv2d(self.branch_channels, self.branch_channels, kernel_size=3, padding=2, dilation=2)
        self.freq_conv = nn.Conv2d(self.branch_channels * 2, self.branch_channels * 2, kernel_size=1) 

        self.conv_mix = nn.Conv2d(self.inter_channels, embed_dim, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.initial(x)) 
        b, c, h, w = x.shape
        c_each = self.branch_channels 

        x1 = x[:, :c_each] 
        x2 = x[:, c_each:2*c_each] 
        x3 = x[:, 2*c_each:] 

        x1 = self.relu(self.conv_d1(x1)) 
        x2 = self.relu(self.conv_d2(x2)) 

        x3_fft = torch.fft.fft2(x3, norm='ortho') 
        real = x3_fft.real 
        imag = x3_fft.imag 
        x3_cat = torch.cat([real, imag], dim=1) 
        x3_feat = self.relu(self.freq_conv(x3_cat)) 

        real_out = x3_feat[:, :c_each] 
        imag_out = x3_feat[:, c_each:] 
        x3_ifft = torch.fft.ifft2(torch.complex(real_out, imag_out), norm='ortho').real

        x_cat = torch.cat([x1, x2, x3_ifft], dim=1) 
        out = self.relu(self.conv_mix(x_cat)) 
        return out


#  6. NAFBlock 
class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1, groups=1, bias=True),
        )
        self.sg = SimpleGate()
        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return y + x * self.gamma


class CrossStageGradientMomentum(nn.Module):
    """
    跨阶段历史【梯度状态】自适应动量聚合模块
    输入 out_feat 为当前完整更新梯度 g^t 投影到 hidden_dim 后的梯度状态，
    hist_feat 为此前各展开阶段保存的历史梯度状态，而非普通图像特征或先验中间特征。
    通过可学习历史权重和非线性融合网络生成历史修正，并残差注入当前梯度状态。
    """
    def __init__(self, stage_idx, hidden_dim, scale_factor=0.5):
        super(CrossStageGradientMomentum, self).__init__()
        self.stage_idx = stage_idx
        self.hidden_dim = hidden_dim
        self.scale_factor = scale_factor

        if stage_idx > 0:
            # recency-biased 初始化：越靠近当前阶段的历史，初始权重越大，但仍可学习调整
            init_w = torch.linspace(1.0, 0.3, stage_idx)
            self.hist_weight = nn.Parameter(init_w)

            self.momentum_net = nn.Sequential(
                nn.Conv2d(hidden_dim * (stage_idx + 1), hidden_dim, kernel_size=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                NAFBlock(hidden_dim, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.1)
            )

    def forward(self, out_feat, hist_feat):
        # out_feat 现在传入的是 g^t 投影到 hidden_dim 后的特征
        if self.stage_idx == 0 or hist_feat is None:
            return out_feat

        hist_list = torch.chunk(hist_feat, chunks=self.stage_idx, dim=1)
        weights = torch.softmax(self.hist_weight * 0.5, dim=0)
        weights = weights + 0.05
        weights = weights / weights.sum()

        weighted_hist = [feat * weights[i] for i, feat in enumerate(hist_list)]
        fused_cat = torch.cat([out_feat] + weighted_hist, dim=1)

        hist_part = self.momentum_net(fused_cat)
        # 这里直接输出融合后的“动量特征”，不再做外层残差相加，
        # 因为它现在就是 m_x^t 本身（梯度域），不是对先验的修正
        output_feat = out_feat + self.scale_factor * hist_part
        return output_feat


# ============= C/S 分解的可学习门控 =============
class SplitGate(nn.Module):
    """
    保证 C0 + S0 ≈ G 的初始化门控：
    C0 = mask * G + res_c,   S0 = (1-mask) * G + res_s
    mask 由 lms 和 pan 联合预测，代表"这部分结构该分给 C 还是 S"
    """
    def __init__(self, in_c_total, cg):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(in_c_total, cg, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x_cat, G):
        mask = self.gate(x_cat)   # (B, cg, H, W), in (0,1)
        return mask, G * mask, G * (1 - mask)
        
def safe_term(t, clip=20.0):
    """通用安全阀: 数值截断+异常值兜底,不改变正常范围内的数值,只挡住极端情况"""
    t = torch.clamp(t, -clip, clip)
    t = torch.nan_to_num(t, nan=0.0, posinf=clip, neginf=-clip)
    return t
