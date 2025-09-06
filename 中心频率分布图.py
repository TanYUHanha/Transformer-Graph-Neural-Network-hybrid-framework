import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 使用微软雅黑字体
plt.rcParams['axes.unicode_minus'] = False  # 处理负号显示异常
# 1.加载数据
csv_path = r"./data/processed/features/features_single.csv"
df = pd.read_csv(csv_path)

# 2. 定义扭矩映射和对应颜色映射
torque_map = {
    0.0:  "30 cNm (紧固)",
    1.0:  "0 cNm (全松动)",
    0.2:  "24 cNm",
    0.4:  "18 cNm",
    0.6:  "12 cNm",
    0.9:  "3 cNm"
}
# 提取所有可能的 loosen_value，并为它们分配离散颜色
levels = sorted(torque_map.keys())
cmap = plt.get_cmap("tab10")
color_map = {lvl: cmap(i) for i, lvl in enumerate(levels)}

# 3. 绘图：5 通道子图
fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
for idx, ch in enumerate(['CHO1','CHO2','CHO3','CHO4','CHO5']):
    ax = axes[idx]
    for lvl in levels:
        sub = df[df['loosen_value'] == lvl]
        ax.scatter(
            sub[f"{ch}_CenterFreq"], 
            sub[f"{ch}_PACEnergy"], 
            label=torque_map[lvl], 
            color=color_map[lvl], 
            alpha=0.7,
            edgecolors='w', 
            s=50
        )
    ax.set_title(f"{ch} 能量–中心频率")
    ax.set_xlabel("Center Frequency (Hz)")
    if idx == 0:
        ax.set_ylabel("PAC Energy")
    ax.grid(True, linestyle='--', alpha=0.5)

# 4. 统一图例（放在最右侧子图外）
handles, labels = axes[-1].get_legend_handles_labels()
fig.legend(handles, labels, title="Torque Levels", loc="center right", fontsize=10)
plt.suptitle("各通道 PAC-Energy vs Center Frequency（按扭矩着色）", fontsize=14)
plt.tight_layout(rect=[0, 0, 0.90, 0.95])  # 留出右侧图例空间
plt.show()