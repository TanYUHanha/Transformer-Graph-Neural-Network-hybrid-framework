
""" 利用 Hilbert 包络分析 + 能量阈值判断 检测波形中“活跃区域”，从而提取有效事件段 
每段含键：

'data'：波形矩阵（N, 5）

'time'：时间向量

'fs'：采样率"""
import os
import numpy as np
import scipy.io as sio
import scipy.signal as sig
import matplotlib.pyplot as plt

# 配置路径
input_path = "./data/processed/多螺栓/bolt1(12cNm)3(18cNm)/bolt1(12cNm)3(18cNm)_processed.mat"
output_dir = "./data/processed/多螺栓/bolt1(12cNm)3(18cNm)/segments"
os.makedirs(output_dir, exist_ok=True)

# 事件判定参数
threshold_scale = 3      # 包络均值 + 3*std 为事件门限
win_pre = 0.001          # 前置窗口 1 ms
win_post = 0.001         # 后置窗口 1 ms

# 加载预处理后的信号
mat = sio.loadmat(input_path)
signal = mat['signal']     # shape (N, 5)
time = mat['time'].ravel()
fs = int(mat['fs'].squeeze())
dt = 1 / fs
N = signal.shape[0]

# 步骤1：计算Hilbert包络
analytic = sig.hilbert(signal, axis=0)
envelope = np.abs(analytic)     # shape (N, 5)

# 步骤2：事件检测掩码（任一通道超过能量阈值）
mean_env = envelope.mean(axis=0)
std_env = envelope.std(axis=0)
thresholds = mean_env + threshold_scale * std_env
mask = np.any(envelope > thresholds, axis=1)

# 步骤3：连续段检测
d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
starts = np.where(d == 1)[0]
ends = np.where(d == -1)[0] - 1

# 步骤4：扩展前后窗口（避免截断能量尾部）
pre_samples = int(win_pre * fs)
post_samples = int(win_post * fs)
starts = np.maximum(0, starts - pre_samples)
ends = np.minimum(N - 1, ends + post_samples)

# 步骤5：合并重叠段
segments = []
s0, e0 = starts[0], ends[0]
for s, e in zip(starts[1:], ends[1:]):
    if s <= e0:
        e0 = max(e0, e)
    else:
        segments.append((s0, e0))
        s0, e0 = s, e
segments.append((s0, e0))

# 步骤6：保存每一段为单独 .mat 文件
for idx, (s, e) in enumerate(segments, start=1):
    seg = signal[s:e+1, :]
    t_seg = time[s:e+1]
    out_name = f"segment_{idx:02d}.mat"
    sio.savemat(os.path.join(output_dir, out_name), {
        'data': seg,
        'time': t_seg,
        'fs': fs
    })
    print(f"✅ 保存事件段: {out_name}, 采样点: {e-s+1}")

print(f"🎯 事件分段完成，共提取 {len(segments)} 段，保存在 {output_dir}")
