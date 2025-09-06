import os 
import numpy as np
import pandas as pd
import scipy.io as sio
import pywt
from scipy.signal import correlate
from scipy.stats import skew, kurtosis
from scipy.fft import fft, fftfreq

# 配置路径与参数
BASE_DIR = "./data/processed/单螺栓/bolt2_12cNm/segments"
LABELS_CSV = "./data/processed/单螺栓/labels_bolt2_12.csv"
OUT_CSV = "./data/processed/features/单螺栓/bolt2_12_features.csv"
WAVELET = 'db4'
WP_LEVEL = 3
FS = 1_000_000
RENYI_ALPHA = 3
EPS = 1e-12
channels = ['CHO1', 'CHO2', 'CHO3', 'CHO4', 'CHO5']

# ------ 特征函数 ------
def wavelet_packet_features(signal, wavelet, level, fs):
    wp = pywt.WaveletPacket(data=signal, wavelet=wavelet, mode='symmetric', maxlevel=level)
    nodes = wp.get_level(level, order='freq')
    energies, entropies, center_freqs = [], [], []
    band = fs / (2**level)
    for i, node in enumerate(nodes):
        coeff = node.data
        E = np.sum(coeff**2)
        p = np.abs(coeff)/(np.sum(np.abs(coeff))+EPS)
        H = -np.sum(p*np.log2(p+EPS))
        cf = (i+0.5)*band
        energies.append(E)
        entropies.append(H)
        center_freqs.append(cf)
    return energies, entropies, center_freqs

def tdoa_features(signals, fs):
    """
    以第1通道为reference，返回每通道到reference的TDOA（秒），长度=num_channels，第一项恒为0.0
    """
    ref = signals[:, 1]
    tdoas = [0.0]  # 第2通道
    for ch in range(1, signals.shape[1]):
        sig_ch = signals[:, ch]
        corr = correlate(sig_ch, ref, mode='full')
        lag = np.argmax(np.abs(corr)) - (len(ref)-1)
        tdoas.append(lag/fs)
    return tdoas

def time_domain_stats(signal):
    return [
        np.sqrt(np.mean(signal**2)),        # RMS
        np.max(np.abs(signal)),             # Peak
        np.ptp(signal),                     # P2P
        skew(signal),                       # Skewness
        kurtosis(signal)                    # Kurtosis
    ]

def compute_pac_energy(signal, fs):
    from scipy.signal import hilbert
    envelope = np.abs(hilbert(signal))
    return np.sum(envelope**2) / fs

def renyi_entropy(signal, alpha=RENYI_ALPHA):
    hist, _ = np.histogram(signal, bins=128, density=True)
    p = hist / np.sum(hist) + EPS
    return (1/(1 - alpha)) * np.log(np.sum(p ** alpha))

def center_frequency(signal, fs):
    N = len(signal)
    spectrum = np.abs(fft(signal))[:N // 2]
    freqs = fftfreq(N, d=1/fs)[:N // 2]
    return np.sum(freqs * spectrum) / (np.sum(spectrum) + EPS)

# 构造列名
col_names = []
for ch in channels:
    for feat in ['E','H','CF']:
        for i in range(2**WP_LEVEL):
            col_names.append(f"{ch}_{feat}{i}")
for ch in channels:
    col_names.append(f"TDOA_{ch}")
for ch in channels:
    for stat in ['RMS','Peak','P2P','Skew','Kurt']:
        col_names.append(f"{ch}_{stat}")
for ch in channels:
    col_names.append(f"{ch}_PACEnergy")
    col_names.append(f"{ch}_RenyiEntropy")
    col_names.append(f"{ch}_CenterFreq")
col_names += ['bolt_id','loosen_value']

# 加载标签并提取特征
records = []
labels_df = pd.read_csv(LABELS_CSV, dtype={'segment_file': str})
labels_df.set_index('segment_file', inplace=True)

for bolt_dir in sorted(os.listdir(BASE_DIR)):
    bolt_path = os.path.join(BASE_DIR, bolt_dir)
    if not os.path.isdir(bolt_path): continue

    for seg_file in sorted(os.listdir(bolt_path)):
        if not seg_file.endswith('.mat'): continue
        seg_path = os.path.join(bolt_path, seg_file)
        seg_name = seg_file

        m = sio.loadmat(seg_path)
        data = m['data']
        if data.ndim != 2 or data.shape[1] != len(channels): continue

        row = []
        # Wavelet packet features
        for ch_idx in range(data.shape[1]):
            E, H, CF = wavelet_packet_features(data[:, ch_idx], WAVELET, WP_LEVEL, FS)
            row += E + H + CF
        # TDOA
        row += tdoa_features(data, FS)
        # 时域统计量
        for ch_idx in range(data.shape[1]):
            row += time_domain_stats(data[:, ch_idx])
        # 其他特征
        for ch_idx in range(data.shape[1]):
            x = data[:, ch_idx]
            row.append(compute_pac_energy(x, FS))
            row.append(renyi_entropy(x))
            row.append(center_frequency(x, FS))

        if seg_name not in labels_df.index:
            continue
        bolt_id = int(labels_df.at[seg_name, 'bolt_id'])
        loosen_val = float(labels_df.at[seg_name, 'loosen_value'])
        row += [bolt_id, loosen_val]

        records.append(row)

# 构建 DataFrame 并保存
df = pd.DataFrame(records, columns=col_names)
df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
print(df.head())
