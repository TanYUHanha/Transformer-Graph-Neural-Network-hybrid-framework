import os
import glob
import pandas as pd

# 1. 配置目录
FEATURES_ROOT = "./data/processed/features/单螺栓"
OUT_CSV       = "./data/processed/features/features_Singles.csv"

# 2. 找到所有子目录下的 CSV 文件
pattern = os.path.join(FEATURES_ROOT, "**", "*.csv")
all_files = glob.glob(pattern, recursive=True)

if not all_files:
    raise RuntimeError(f"在 `{FEATURES_ROOT}` 下未找到任何 CSV 文件！")

# 3. 依次读取并追加到列表
df_list = []
for fpath in sorted(all_files):
    # 读取
    df = pd.read_csv(fpath, encoding="utf-8-sig")
    # （可选）给一列标上来源文件夹名或文件名
    # 比如提取 bolt1 / bolt2 作为一列
    bolt_id = os.path.basename(os.path.dirname(fpath))
    df["bolt_dir"] = bolt_id
    df_list.append(df)

# 4. 合并
combined = pd.concat(df_list, axis=0, ignore_index=True)

# 5. 保存
combined.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(f"✅ 共合并 {len(df_list)} 个文件，生成总特征表 {len(combined)} 行，已保存到 `{OUT_CSV}`")
