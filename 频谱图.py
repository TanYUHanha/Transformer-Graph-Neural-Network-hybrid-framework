""" 图类型	  含义	                       应用
能量积分图	∑𝑥(𝑡)2随时间积累	             识别脉冲能量强弱、事件是否显著
FFT频谱图	显示频率成分（幅度 vs 频率）	判断信号特征频率范围，是否含高频噪声或结构性特征 """
import os
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

# 配置路径
segment_dir = "./data/processed/单螺栓/case02l/segments"
output_dir = "./data/processed/单螺栓/case02l/segment_plots_fft"
os.makedirs(output_dir, exist_ok=True)

channels = ['CHO1', 'CHO2', 'CHO3', 'CHO4', 'CHO5']

for fname in sorted(os.listdir(segment_dir)):
    if not fname.endswith(".mat"):
        continue

    path = os.path.join(segment_dir, fname)
    mat = sio.loadmat(path)
    signal = mat['data']
    fs = int(mat['fs'].squeeze())
    N = signal.shape[0]

    # FFT 设置
    freqs = fftfreq(N, 1/fs)[:N//2]

    fig, axes = plt.subplots(5, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"{fname} - Frequency Spectrum", fontsize=14)

    for ch in range(5):
        spectrum = fft(signal[:, ch])
        magnitude = np.abs(spectrum)[:N//2]

        axes[ch].plot(freqs / 1000, magnitude, color='tab:green')
        axes[ch].set_ylabel(f"{channels[ch]}\nAmp")
        axes[ch].grid(True, linestyle='--', alpha=0.3)

    axes[-1].set_xlabel("Frequency (kHz)")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = os.path.join(output_dir, fname.replace(".mat", "_fft.png"))
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ 保存频谱图: {out_path}")

print("🎯 所有频谱图已完成。")
