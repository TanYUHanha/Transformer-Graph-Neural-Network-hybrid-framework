import os
import numpy as np
import scipy.io as sio
import scipy.signal as sig
import matplotlib.pyplot as plt

# 配置路径
segment_dir = "./data/processed/单螺栓/case02l/segments/bolt2"
output_dir = "./data/processed/单螺栓/case02l/segment_plots/bolt2"
os.makedirs(output_dir, exist_ok=True)

# 通道标签
channels = ['CHO1', 'CHO2', 'CHO3', 'CHO4', 'CHO5']

# 遍历所有 segment 文件
for fname in sorted(os.listdir(segment_dir)):
    if not fname.endswith(".mat"):
        continue

    path = os.path.join(segment_dir, fname)
    mat = sio.loadmat(path)
    signal = mat['data']              # (N, 5)
    time = mat['time'].ravel()
    fs = int(mat['fs'].squeeze())
    
    # Hilbert 包络
    analytic = sig.hilbert(signal, axis=0)
    envelope = np.abs(analytic)

    # 可视化：原始信号 + 包络（每通道）
    fig, axes = plt.subplots(5, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"{fname} - AE Waveform & Envelope", fontsize=14)

    for ch in range(signal.shape[1]):
        axes[ch].plot(time, signal[:, ch], label='Signal', alpha=0.6, color='tab:blue')
        axes[ch].plot(time, envelope[:, ch], label='Envelope', alpha=0.8, color='tab:red')
        axes[ch].set_ylabel(channels[ch])
        axes[ch].legend(loc='upper right', fontsize=8)
        axes[ch].grid(True, linestyle='--', alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # 保存图像
    out_path = os.path.join(output_dir, f"{fname.replace('.mat', '')}_plot.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ 保存图像: {out_path}")

print("🎉 所有事件段波形图和包络图已生成完毕。")
