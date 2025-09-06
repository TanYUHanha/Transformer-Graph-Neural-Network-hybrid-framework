import os
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import pywt

# 配置路径
data_dir = "./data/processed/单螺栓/case02l/segments"  # 输入目录（每个 .mat 是一个 segment）
output_dir = "./feature/scalograms/case01t"
os.makedirs(output_dir, exist_ok=True)

# 小波参数
wavelet = 'morl'
fs = 1_000_000  # 已降采样后的采样率
f_min, f_max = 50, 50e3
num_freqs = 100

# scale计算
central_freq = pywt.central_frequency(wavelet)
freqs = np.linspace(f_min, f_max, num_freqs)
scales = central_freq * fs / freqs
dt = 1 / fs

# 扫描所有segment
for fname in sorted(os.listdir(data_dir)):
    if not fname.endswith(".mat"):
        continue
    mat_path = os.path.join(data_dir, fname)
    mat = sio.loadmat(mat_path)

    if 'data' not in mat:
        print(f"❌ 跳过：{fname}（无 'data' 键）")
        continue

    data = mat['data']  # shape: (N_samples, N_channels)
    seg_name = os.path.splitext(fname)[0]
    t = np.arange(data.shape[0]) / fs

    for ch in range(data.shape[1]):
        sig = data[:, ch]
        coef, _ = pywt.cwt(sig, scales, wavelet, sampling_period=dt)
        power = np.abs(coef) ** 2  # (num_freqs, time_steps)

        # 保存 numpy 文件
        npy_dir = os.path.join(output_dir, "npy", seg_name)
        os.makedirs(npy_dir, exist_ok=True)
        np.save(os.path.join(npy_dir, f"{seg_name}_CHO{ch+1}.npy"), power)

        # 保存图像
        fig, ax = plt.subplots(figsize=(6, 3))
        im = ax.imshow(power,
                       extent=[t[0], t[-1], f_min, f_max],
                       aspect='auto',
                       origin='lower',
                       cmap='jet')
        ax.set_title(f"{seg_name} - CHO{ch+1}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        cbar = fig.colorbar(im, ax=ax, label="Power")
        img_dir = os.path.join(output_dir, "png", seg_name)
        os.makedirs(img_dir, exist_ok=True)
        fig.tight_layout()
        fig.savefig(os.path.join(img_dir, f"{seg_name}_CHO{ch+1}.png"), dpi=200)
        plt.close()

    print(f"✅ {fname} 的所有通道 scalogram 已完成保存")

print("🎉 全部 scalogram 已生成完毕并保存。")
