# train_and_test.py  ──  一键训练 + 测试 + 保存
# ----------------------------------------------------------
import os, time, math, yaml, h5py, warnings, scipy.io as sio
import torch
import numpy as np
import random
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from models import CovaNet         # ← 你的网络实现

# ----------------------------------------------------------
warnings.filterwarnings('ignore')
# torch.backends.cudnn.benchmark = True               # 加速卷积

# ========= 路径 / 设备 ======================================================
os.environ['CUDA_VISIBLE_DEVICES'] = '0'            # 改成自己的卡
super_yml   = './configs/super_para_wv3.yml'                   # 改成对应超参文件
train_h5    = '../datasets/pan_train/train_wv3.h5'               # 改成对应训练集
test_h5     = '../datasets/pan_test/test_wv3_multiExm1.h5'      # 改成对应测试集
ckpt_dir    = './checkpoints/wv3';   os.makedirs(ckpt_dir, exist_ok=True)   # 改成对应保存路径
result_dir  = './results/wv3';     os.makedirs(result_dir,  exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ========= 超参读取 =========
with open(super_yml) as f:
    P = yaml.safe_load(f)

lr_max       = P['lr_max']
epochs       = P['epochs']
batch_size   = P['batch_size']
ratio        = P['ratio']             
weight_decay = P['weight_decay']
pan_c        = P['pan_target_channel']
ms_c         = P['ms_target_channel']
head_c       = P['head_channel']
dropout      = P['dropout']

# ========= 加载数据 =========
def load_h5(fn):
    with h5py.File(fn, 'r') as f:
        return [torch.tensor(f[k][:], dtype=torch.float32) for k in ('pan', 'gt', 'ms', 'lms')]

train_pan, train_gt, train_ms, train_lms = load_h5(train_h5)
test_pan , test_gt , test_ms , test_lms  = load_h5(test_h5)

train_pan /= ratio; train_gt /= ratio; train_ms /= ratio; train_lms /= ratio
test_pan  /= ratio; test_gt  /= ratio; test_ms  /= ratio; test_lms  /= ratio

train_loader = DataLoader(
    TensorDataset(train_pan, train_gt, train_ms, train_lms),
    batch_size=batch_size, shuffle=True)

# ========= 构建模型 =========
net = CovaNet(
    L_up_channel=train_ms.shape[1],
    pan_channel=train_pan.shape[1],
    ms_target_channel=ms_c,
    pan_target_channel=pan_c,
    head_channel=head_c,
    dropout=dropout).to(device)
# net = Net().to(device)
opt = optim.Adam(
    [{'params':[p for n,p in net.named_parameters() if not n.endswith('bias')],
      'weight_decay':weight_decay},
     {'params':[p for n,p in net.named_parameters() if     n.endswith('bias')]}],
    lr=lr_max)

criterion = nn.L1Loss()
def lr_schedule(epoch): return lr_max * math.exp(-math.log(2)/100 * epoch)  # gf2 /150

print(f'[✓] Total trainable params: {sum(p.numel() for p in net.parameters() if p.requires_grad):,}')

# ========= 训练 + 测试 + 保存 =========
all_train_loss, all_test_loss = [], []
t0 = time.time()

for ep in range(1, epochs+1):
    net.train()
    epoch_loss = 0
    for pan, gt, ms, lms in train_loader:
        pan, gt, ms, lms = [x.to(device) for x in (pan, gt, ms, lms)]
        opt.zero_grad()
        pred = net(pan=pan, ms=ms, lms=lms)
        loss = criterion(pred, gt)
        # loss.backward(); opt.step()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)   # 新增
        opt.step()
        epoch_loss += loss.item()
    
    epoch_loss /= len(train_loader)
    all_train_loss.append(epoch_loss)

    # 更新学习率
    new_lr = lr_schedule(ep)
    for g in opt.param_groups: g['lr'] = new_lr

    # ========== 测试集 ==========
    net.eval()
    test_l = []
    with torch.no_grad():
        for i in range(len(test_pan)):
            pan, gt, ms, lms = [x[i:i+1].to(device) for x in (test_pan, test_gt, test_ms, test_lms)]
            sr = torch.clamp(net(pan=pan, ms=ms, lms=lms), 0, 1)
            test_l.append(criterion(sr, gt).item())

            # 保存当前 epoch 测试结果（可选）
            if ep == epochs:  # 只保存最后 epoch 的 .mat 文件
                out = (sr.squeeze(0).cpu().numpy().transpose(1,2,0) * ratio)
                sio.savemat(os.path.join(result_dir, f'sr_ep{ep}_{i}.mat'), {'sr': out})

    avg_test_l = np.mean(test_l)
    all_test_loss.append(avg_test_l)

    # ========== 保存权重 ==========
    ckpt_path = os.path.join(ckpt_dir, f'CovaNet_epoch_{ep:03d}.pth')
    torch.save({
        'model': net.state_dict(),
        'optim': opt.state_dict(),
        'para' : P
    }, ckpt_path)

    print(f'[Epoch {ep:03d}] train L1: {epoch_loss:.6f} | test L1: {avg_test_l:.6f} | lr: {new_lr:.2e}')
    print(f'         [✓] ckpt saved to: {ckpt_path}')


# ========= 保存日志 =========
log_path = os.path.join(ckpt_dir, f'CovaNet_log_{time.strftime("%m%d-%H%M")}.yml')
with open(log_path, 'w') as f:
    yaml.dump({'train_loss': all_train_loss,
               'test_loss': all_test_loss,
               'train_time': time.time()-t0}, f)
print(f'[✓] training log saved → {log_path}')

# ========= 找出最佳epoch =========
best_epoch = np.argmin(all_test_loss) + 1
best_test_loss = all_test_loss[best_epoch - 1]
print(f'\n[✓] 最佳测试结果: Epoch {best_epoch:03d} | test L1: {best_test_loss:.6f}')