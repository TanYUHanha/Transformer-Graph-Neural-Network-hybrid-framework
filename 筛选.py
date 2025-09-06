import os
import shutil
import re

# 源目录
# src_dir = "./data/processed/case01t/segments"
src_dir = "./data/processed/多螺栓/bolt1(12cNm)3(18cNm)/segments"

# 提取 segment 文件并按编号排序
def extract_index(filename):
    match = re.search(r"segment_(\d+)\.mat", filename)
    return int(match.group(1)) if match else -1

all_segments = sorted(
    [f for f in os.listdir(src_dir) if f.endswith(".mat")],
    key=extract_index
)

# 参数
num_bolts = 4
segments_per_bolt = len(all_segments) // num_bolts
num_selected = 30

# 输出根目录
base_out_dir = "./data/processed/多螺栓/bolt1(12cNm)3(18cNm)/segments"
os.makedirs(base_out_dir, exist_ok=True)

# 拷贝每个螺栓中间5个 segment
for bolt_id in range(1, num_bolts + 1):
    start = (bolt_id - 1) * segments_per_bolt
    end = bolt_id * segments_per_bolt if bolt_id < num_bolts else len(all_segments)
    bolt_segments = all_segments[start:end]

    mid = len(bolt_segments) // 2
    half = num_selected // 2
    selected = bolt_segments[mid - half : mid + half + (num_selected % 2)]

    # 创建输出子目录
    bolt_dir = os.path.join(base_out_dir, f"bolt{bolt_id}")
    os.makedirs(bolt_dir, exist_ok=True)

    # 拷贝文件
    for fname in selected:
        shutil.copy(os.path.join(src_dir, fname), os.path.join(bolt_dir, fname))

    print(f"✅ bolt{bolt_id}: 选中 segment {selected[0]} ~ {selected[-1]} 共 {len(selected)} 个")

print("🎯 所有中间段拷贝完成。")
