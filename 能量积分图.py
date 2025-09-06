# plot_segment_energy.py
import os
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

# 配置路径
segment_dir = "./data/processed/case01t/segments"
output_dir = "./data/processed/case01t/segment_plots_energy"
os.makedirs(output_dir, exist_ok=True)

channels = ['CHO1', 'CHO2', 'CHO3', 'CHO4', 'CHO5']

for fname in sorted(os.listdir(segment_dir)):
    if not fname.endswith(".mat"):
        continue

    path = os.path.join(segment_dir, fname)
    mat = sio.loadmat(path)
    signal = mat['data']        # shape: (N, 5)
    time = mat['time'].ravel()

    # 计算每通道能量积分
    cumulative_energy = np.cumsum(signal ** 2, axis=0)

    # 绘图
    fig, axes = plt.subplots(5, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"{fname} - Energy Accumulation", fontsize=14)

    for ch in range(5):
        axes[ch].plot(time, cumulative_energy[:, ch], color='tab:purple')
        axes[ch].set_ylabel(f"{channels[ch]}\nEnergy")
        axes[ch].grid(True, linestyle='--', alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = os.path.join(output_dir, fname.replace(".mat", "_energy.png"))
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ 保存能量图: {out_path}")

print("🎯 所有能量积分图已完成。")
