import os, torch, scipy.io as sio, h5py
import numpy as np
from torch import nn
from models import CovaNet

# ====== 配置 ======
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 路径配置（修改为对应数据集）
test_h5 = '../datasets/pan_test/test_wv3_multiExm1.h5'
ckpt_path = './checkpoints/CovaNet_wv3.pth'
result_dir = './results/wv3/example'

# ====== 加载权重及超参数 ======
print('[1/4] Loading checkpoint...')
checkpoint = torch.load(ckpt_path, map_location=device)
P = checkpoint['para']

ratio = P['ratio']
pan_c = P['pan_target_channel']
ms_c = P['ms_target_channel']
head_c = P['head_channel']
dropout = P['dropout']

print(f'[✓] Checkpoint loaded from: {ckpt_path}')

# ====== 加载测试集 ======
print('[2/4] Loading test data...')
with h5py.File(test_h5, 'r') as f:
    test_pan = torch.tensor(f['pan'][:], dtype=torch.float32) / ratio
    test_gt = torch.tensor(f['gt'][:], dtype=torch.float32) / ratio
    test_ms = torch.tensor(f['ms'][:], dtype=torch.float32) / ratio
    test_lms = torch.tensor(f['lms'][:], dtype=torch.float32) / ratio

print(f'[✓] Test set loaded: {len(test_pan)} samples')

# ====== 构建并加载模型 ======
print('[3/4] Building model...')
net = CovaNet(
    L_up_channel=test_ms.shape[1],
    pan_channel=test_pan.shape[1],
    ms_target_channel=ms_c,
    pan_target_channel=pan_c,
    head_channel=head_c,
    dropout=dropout
).to(device)

net.load_state_dict(checkpoint['model'], strict=True)
net.eval()

print('[✓] Model restored successfully')

# ====== 生成结果 ======
print(f'[4/4] Generating results for {len(test_pan)} test samples...')
os.makedirs(result_dir, exist_ok=True)

criterion = nn.L1Loss()
test_l = []

with torch.no_grad():
    for i in range(len(test_pan)):
        pan = test_pan[i:i+1].to(device)
        gt = test_gt[i:i+1].to(device)
        ms = test_ms[i:i+1].to(device)
        lms = test_lms[i:i+1].to(device)

        sr = torch.clamp(net(pan=pan, ms=ms, lms=lms), 0, 1)
        test_l.append(criterion(sr, gt).item())

        # 保存为mat文件
        out = (sr.squeeze(0).cpu().numpy().transpose(1,2,0) * ratio)
        sio.savemat(os.path.join(result_dir, f'sr_{i}.mat'), {'sr': out})

        print(f'  [{i+1}/{len(test_pan)}] Saved sr_{i}.mat')

print(f'\n[✓] Test L1: {np.mean(test_l):.6f}')
print(f'[✓] Results saved to: {result_dir}')
print(f'[✓] Total {len(test_pan)} .mat files generated')