""" 生成对应的 .pt 格式数据（用于 PyTorch 中直接调用）？ """
import os
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import pywt

# 配置路径
data_dir = "./data/processed/case01t/segments"
output_dir = "./feature/scalograms/case01t_avg"
os.makedirs(output_dir, exist_ok=True)

# 小波参数
wavelet = 'morl'
fs = 1_000_000
f_min, f_max = 100, 100e3
num_freqs = 100

# scale 计算
central_freq = pywt.central_frequency(wavelet)
freqs = np.linspace(f_min, f_max, num_freqs)
scales = central_freq * fs / freqs
dt = 1 / fs

# 遍历 segment
for fname in sorted(os.listdir(data_dir)):
    if not fname.endswith(".mat"):
        continue

    path = os.path.join(data_dir, fname)
    mat = sio.loadmat(path)
    if 'data' not in mat:
        print(f"❌ 无效文件：{fname}")
        continue

    data = mat['data']  # shape: (N_samples, N_channels)
    seg_name = os.path.splitext(fname)[0]
    t = np.arange(data.shape[0]) / fs

    # 累加所有通道的 power
    power_sum = None
    for ch in range(data.shape[1]):
        sig = data[:, ch]
        coef, _ = pywt.cwt(sig, scales, wavelet, sampling_period=dt)
        power = np.abs(coef) ** 2
        power_sum = power if power_sum is None else power_sum + power

    power_avg = power_sum / data.shape[1]

    # 保存 numpy
    npy_dir = os.path.join(output_dir, "npy")
    os.makedirs(npy_dir, exist_ok=True)
    np.save(os.path.join(npy_dir, f"{seg_name}_avg.npy"), power_avg)

    # 保存图像
    plt.figure(figsize=(8, 4))
    im = plt.imshow(power_avg,
                    extent=[t[0], t[-1], f_min, f_max],
                    aspect='auto',
                    origin='lower',
                    cmap='jet')
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title(f"{seg_name} - Averaged Scalogram")
    plt.colorbar(im, label="Power")
    plt.tight_layout()

    png_dir = os.path.join(output_dir, "png")
    os.makedirs(png_dir, exist_ok=True)
    plt.savefig(os.path.join(png_dir, f"{seg_name}_avg.png"), dpi=200)
    plt.close()

    print(f"✅ 平均 scalogram 完成：{seg_name}")

print("🎉 所有 segment 平均 scalogram 已生成完毕。")
