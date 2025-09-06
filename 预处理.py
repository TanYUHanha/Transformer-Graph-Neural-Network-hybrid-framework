""" 基线矫正+带通滤波+小波降噪 """
import os
import numpy as np
import scipy.io as sio
import scipy.signal as sig
import pywt
import matplotlib.pyplot as plt

# 配置
input_mat = "./data/rawdata/多螺栓/bolt1(12cNm)3(18cNm)/bolt1(12cNm)3(18cNm)_CHO1to5_downsampled.mat"
output_dir = "./data/processed/多螺栓/bolt1(12cNm)3(18cNm)/"
os.makedirs(output_dir, exist_ok=True)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 使用微软雅黑字体
plt.rcParams['axes.unicode_minus'] = False  # 处理负号显示异常
# 读取信号
mat = sio.loadmat(input_mat)
signal = mat["signal"]    # 所有通道数据 [样本数, 通道数]
time = mat["time"].ravel()  # 时间向量
fs = int(mat["fs"].squeeze())  # 采样率
# ———— 基线矫正 ————移除直流偏移
signal = signal - np.mean(signal, axis=0)

# 带通滤波 1kHz–200kHz
fc_low, fc_high = 1e3, 2e5
sos = sig.butter(6, [fc_low, fc_high], btype="bandpass", fs=fs, output="sos")

# Force Denoise 函数
def force_denoise(x, wavelet="db4", level=5):
    coeffs = pywt.wavedec(x, wavelet, level=level)
    coeffs[1:] = [np.zeros_like(c) for c in coeffs[1:]]  # 仅保留近似系数
    return pywt.waverec(coeffs, wavelet)[:len(x)]

# 处理所有通道
num_channels = signal.shape[1]
processed_signal = np.zeros_like(signal)

for ch in range(num_channels):
    # 带通滤波
    filtered_ch = sig.sosfiltfilt(sos, signal[:, ch])
    # Force Denoise
    processed_ch = force_denoise(filtered_ch)
    processed_signal[:, ch] = processed_ch
    
    print(f"✅ 通道 {ch+1} 处理完成")

# 保存处理后的数据
output_mat = os.path.join(output_dir, "bolt1(12cNm)3(18cNm)_processed.mat")
sio.savemat(output_mat, {
    'signal': processed_signal,
    'time': time,
    'fs': fs
})
print(f"✅ 处理后数据已保存至: {output_mat}")

# 绘制0.1-0.11秒时间段的对比图
time_start, time_end = 0.1, 0.11
idx_start = int(time_start * fs)
idx_end = int(time_end * fs)

time_segment = time[idx_start:idx_end]

for ch in range(num_channels):
    plt.figure(figsize=(12, 5))
    plt.plot(time_segment, signal[idx_start:idx_end, ch], 
             label="Raw signal", alpha=0.6, color='green')
    plt.plot(time_segment, processed_signal[idx_start:idx_end, ch], 
             label="Denoised signal", alpha=0.8, color='red')
    
    plt.title(f"CHO{ch+1} 降噪对比 (0.1-0.11秒)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    output_img = os.path.join(output_dir, f"CHO{ch+1}_denoise_comparison.png")
    plt.savefig(output_img, dpi=300)
    plt.close()
    
    print(f"✅ 通道 {ch+1} 对比图已保存")

print(f"🎉 所有处理和可视化已完成，结果保存在: {output_dir}")

