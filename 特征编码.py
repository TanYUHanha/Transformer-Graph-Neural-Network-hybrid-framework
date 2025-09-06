import os
import glob
import scipy.io as sio
import numpy as np
import pandas as pd
import pywt
from scipy.signal import correlate
from scipy.stats import skew, kurtosis

# ———— 配置 ————
BASE_DIR    = "./data/processed/单螺栓/bolt2_24cNm/segments"
LABELS_CSV  = "./data/processed/单螺栓/labels_bolt2_24.csv"
output_dir = "./data/processed/features/单螺栓/"
os.makedirs(output_dir, exist_ok=True)
OUT_CSV     = "./data/processed/features/单螺栓/features_bolt2_24cNm.csv"

WAVELET     = 'db4'
WP_LEVEL    = 3            # 小波包分解层数
FS          = 1_000_000    # 降采样后采样率

# ———— 工具函数 ————
def wavelet_packet_features(signal, wavelet, level, fs):
    """
    对一维信号做 wavelet packet 分解，返回每个频带的
      - 能量 (E)
      - 熵    (H)
      - 中心频率 (CF)
    共 2**level 个频带。
    """
    wp = pywt.WaveletPacket(data=signal, wavelet=wavelet, mode='symmetric', maxlevel=level)
    nodes = wp.get_level(level, order='freq')
    energies, entropies, center_freqs = [], [], []
    band = fs / (2**level)
    for i, node in enumerate(nodes):
        coeff = node.data
        E = np.sum(coeff**2)
        energies.append(E)
        p = np.abs(coeff) / (np.sum(np.abs(coeff)) + 1e-12)
        H = -np.sum(p * np.log2(p + 1e-12))
        entropies.append(H)
        cf = (i + 0.5) * band
        center_freqs.append(cf)
    return energies, entropies, center_freqs

def tdoa_features(signals, fs):
    """
    以第 1 通道为 reference，计算各通道到达时间差（TDOA）。
    返回长度 = num_channels 的列表，第一项恒为 0.0。
    """
    ref = signals[:, 0]
    tdoas = [0.0]
    for ch in range(1, signals.shape[1]):
        corr = correlate(signals[:, ch], ref, mode='full')
        lag = np.argmax(np.abs(corr)) - (len(ref) - 1)
        tdoas.append(lag / fs)
    return tdoas

def time_domain_stats(signal):
    """
    计算时域 5 个统计特征：
      RMS, Peak, Peak-to-Peak, Skewness, Kurtosis
    """
    return [
        np.sqrt(np.mean(signal**2)),  # RMS
        np.max(np.abs(signal)),       # Peak
        np.ptp(signal),               # Peak-to-Peak
        skew(signal),                 # Skewness
        kurtosis(signal)              # Kurtosis
    ]

# ———— 主流程 ————

# 1. 读取标签文件
labels_df = pd.read_csv(LABELS_CSV, dtype={'segment_file': str})
labels_df.set_index('segment_file', inplace=True)

# 2. 准备列名
channels = ['CHO1','CHO2','CHO3','CHO4','CHO5']
col_names = []

# wavelet packet
for ch in channels:
    for feat in ['E','H','CF']:
        for i in range(2**WP_LEVEL):
            col_names.append(f"{ch}_{feat}{i}")

# TDOA
for ch in channels:
    col_names.append(f"TDOA_{ch}")

# 时域统计
for ch in channels:
    for stat in ['RMS','Peak','P2P','Skew','Kurt']:
        col_names.append(f"{ch}_{stat}")

# 最后加上标签列
col_names += ['bolt_id','loosen_value']

# 3. 遍历所有 segment 文件
records = []
for bolt_dir in sorted(os.listdir(BASE_DIR)):
    bolt_path = os.path.join(BASE_DIR, bolt_dir)
    if not os.path.isdir(bolt_path): 
        continue

    for seg_file in sorted(os.listdir(bolt_path)):
        if not seg_file.endswith('.mat'):
            continue
        seg_path = os.path.join(bolt_path, seg_file)
        seg_name = seg_file  # e.g. 'segment_036.mat'

        # 3.1 加载 .mat
        m = sio.loadmat(seg_path)
        data = m['data']     # shape = (N_samples, 5)
        # sanity
        if data.ndim != 2 or data.shape[1] != len(channels):
            raise ValueError(f"Unexpected data shape in {seg_path}")

        row = []

        # 3.2 Wavelet Packet 特征
        for ch_idx in range(data.shape[1]):
            E,H,CF = wavelet_packet_features(data[:,ch_idx], WAVELET, WP_LEVEL, FS)
            row += E + H + CF

        # 3.3 TDOA 特征
        row += tdoa_features(data, FS)

        # 3.4 时域统计
        for ch_idx in range(data.shape[1]):
            row += time_domain_stats(data[:,ch_idx])

        # 3.5 标签
        if seg_name not in labels_df.index:
            raise KeyError(f"{seg_name} not found in labels csv")
        bolt_id     = int(labels_df.at[seg_name,'bolt_id'])
        loosen_value= float(labels_df.at[seg_name,'loosen_value'])
        row += [bolt_id, loosen_value]

        records.append(row)

# 4. 保存为 DataFrame → CSV
feat_df = pd.DataFrame(records, columns=col_names)
feat_df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
print(f"✅ 特征提取完成，共 {len(feat_df)} 条样本，已保存到 `{OUT_CSV}`")
