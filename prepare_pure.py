import sys

def display(*items): pass

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW_DIR = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT / "data" / "raw" / "KuaiRand-Pure" / "data"
OUT_DIR = ROOT / "data" / "processed" / "pure"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("ROOT:", ROOT)
print("RAW_DIR:", RAW_DIR)

# 读取 5 张原始 CSV，打印 shape / head 确认无误
user_features_raw = pd.read_csv(RAW_DIR / "user_features_pure.csv")
video_basic_raw = pd.read_csv(RAW_DIR / "video_features_basic_pure.csv")
log_train_raw = pd.read_csv(RAW_DIR / "log_standard_4_08_to_4_21_pure.csv")
log_test_std_raw = pd.read_csv(RAW_DIR / "log_standard_4_22_to_5_08_pure.csv")
log_test_rand_raw = pd.read_csv(RAW_DIR / "log_random_4_22_to_5_08_pure.csv")

for name, df in [
    ("user_features_raw", user_features_raw),
    ("video_basic_raw", video_basic_raw),
    ("log_train_raw", log_train_raw),
    ("log_test_std_raw", log_test_std_raw),
    ("log_test_rand_raw", log_test_rand_raw),
]:
    print(f"{name:<18} shape={df.shape}")

display(log_train_raw.head(3))

# 1. 整理日志列、提取 hour、按时间排序
def clean_log(raw_df):
    df = raw_df.copy()
    df["hour"] = df["hourmin"] // 100
    df = df.drop(columns=["hourmin"])
    df = df.sort_values("time_ms").reset_index(drop=True)  # 先按时间排序，后面 DIN 序列会用到
    return df

log_train = clean_log(log_train_raw)
test_std_set = clean_log(log_test_std_raw)
test_rand_set = clean_log(log_test_rand_raw)

# 2. 按日期从前两周日志中切出 train 和 val，确保日期无重叠
train_set = log_train[log_train["date"] <= 20220417].reset_index(drop=True)
val_set = log_train[log_train["date"] > 20220417].reset_index(drop=True)

for name, d in [
    ("train_set", train_set),
    ("val_set", val_set),
    ("test_std_set", test_std_set),
    ("test_rand_set", test_rand_set),
]:
    print(f"{name:<14} 行数={len(d):>9,} | 日期={d['date'].min()}~{d['date'].max()} | CTR={d['is_click'].mean():.4f}")

# 清洗前先跑“体检三板斧”，摸清 user_features_raw 的常数列、缺失值和数值范围
# 1. 揪出常数列（全表只有 <=1 种取值，无区分度）
const_cols = [c for c in user_features_raw.columns if user_features_raw[c].nunique() <= 1]
print("常数列:", const_cols)

# 2. 揪出有空值的列
null_cnt = user_features_raw.isna().sum()
print("缺失列:\n", null_cnt[null_cnt > 0])

# 3. 看所有数值列的 最小值 / 中位数 / 最大值（排查 -124 占位符和极端长尾）
display(user_features_raw.describe().T[["min", "50%", "max"]])

from sklearn.preprocessing import StandardScaler

# 1. 复制原表、按 user_id 排好序、丢掉全为 0 的常数列
user_df = user_features_raw.sort_values("user_id").reset_index(drop=True).copy()
user_df = user_df.drop(columns=["is_lowactive_period"])

user_sparse_cols = [
    "user_active_degree", "is_live_streamer", "is_video_author",
    "follow_user_num_range", "fans_user_num_range", "friend_user_num_range", "register_days_range",
] + [f"onehot_feat{i}" for i in range(18)]

user_dense_cols = [
    "follow_user_num", "fans_user_num", "friend_user_num", "register_days",
]

# 2. 离散列编码成整数（0 留给缺失/未知，有效类别编成 1..K），后面 Step 4 可直接复用这个函数
def encode_sparse_col(s, missing_vals=("UNKNOWN", -124, "-124")):
    is_valid = s.notna() & (~s.isin(missing_vals))
    valid_vals = sorted(s[is_valid].unique(), key=str)
    mapping = {v: i + 1 for i, v in enumerate(valid_vals)}
    encoded = s.map(mapping).fillna(0).astype("int32")
    vocab_size = len(valid_vals) + 1  # 包含 0 号未知类
    return encoded, vocab_size

user_vocab_sizes = {}
for col in user_sparse_cols:
    user_df[col], user_vocab_sizes[col] = encode_sparse_col(user_df[col])

# 3. 数值列做 log1p 压平长尾 + StandardScaler 标准化（只在训练集出现过的用户上 fit，防穿越）
dense_vals = np.log1p(user_df[user_dense_cols].astype("float64"))
train_user_mask = user_df["user_id"].isin(train_set["user_id"].unique())
scaler = StandardScaler()
scaler.fit(dense_vals.loc[train_user_mask])
user_df[user_dense_cols] = scaler.transform(dense_vals).astype("float32")

# 检查处理结果
print("user_df shape:", user_df.shape, "| 剩余空值:", user_df.isna().sum().sum())
print("部分词表大小:", {k: user_vocab_sizes[k] for k in list(user_vocab_sizes)[:6]})
display(user_df.head(3))

# 1. 复制原表、按 video_id 排好序、丢掉全为 0 的常数列
video_df = video_basic_raw.sort_values("video_id").reset_index(drop=True).copy()
video_df = video_df.drop(columns=["visible_status"])

# 顺手造一个横竖屏比例特征（竖屏约 1.77，横屏约 0.56）
video_df["aspect_ratio"] = video_df["server_height"] / video_df["server_width"]

# video_duration 有 239 个空值，用训练集里出现过视频的中位数填补
train_video_mask = video_df["video_id"].isin(train_set["video_id"].unique())
duration_median = video_df.loc[train_video_mask, "video_duration"].median()
video_df["video_duration"] = video_df["video_duration"].fillna(duration_median)

# 2. 单值离散列：直接复用 Step 3 的 encode_sparse_col
video_sparse_cols = ["author_id", "video_type", "upload_dt", "upload_type", "music_id", "music_type"]
video_vocab_sizes = {}
for col in video_sparse_cols:
    video_df[col], video_vocab_sizes[col] = encode_sparse_col(video_df[col])

# 3. 数值列：log1p 压平长尾 + StandardScaler 标准化（只在训练集视频上 fit）
video_dense_cols = ["video_duration", "server_width", "server_height", "aspect_ratio"]
video_dense_vals = np.log1p(video_df[video_dense_cols].astype("float64"))
video_scaler = StandardScaler()
video_scaler.fit(video_dense_vals.loc[train_video_mask])
video_df[video_dense_cols] = video_scaler.transform(video_dense_vals).astype("float32")

# 4. 多值列 tag（如 "12,65"，最多 3 个标签）：拆成固定 3 列 tag_0 / tag_1 / tag_2，不够补 0
all_tags = set()
for val in video_df["tag"].dropna():
    for t in str(val).split(","):
        t = t.strip()
        if t != "":
            all_tags.add(t)

tag_mapping = {t: i + 1 for i, t in enumerate(sorted(all_tags))}  # 0 留给空位/缺失
video_vocab_sizes["tag"] = len(tag_mapping) + 1

max_tag_len = 3
tag_rows = []
for val in video_df["tag"]:
    ids = []
    if pd.notna(val):
        for t in str(val).split(","):
            t = t.strip()
            if t in tag_mapping:
                ids.append(tag_mapping[t])
    ids = ids[:max_tag_len]
    while len(ids) < max_tag_len:
        ids.append(0)
    tag_rows.append(ids)

video_tag_cols = ["tag_0", "tag_1", "tag_2"]
tag_arr = np.array(tag_rows, dtype="int32")
for i, col in enumerate(video_tag_cols):
    video_df[col] = tag_arr[:, i]
video_df = video_df.drop(columns=["tag"])

# 检查处理结果
print("video_df shape:", video_df.shape, "| 剩余空值:", video_df.isna().sum().sum())
print("视频离散词表大小:", video_vocab_sizes)
display(video_df.head(3))

import json
import time

# 1. 把处理好的 6 张表存成 parquet（读取比 csv 快十几倍，且不丢数据类型）
train_set.to_parquet(OUT_DIR / "train.parquet", index=False)
val_set.to_parquet(OUT_DIR / "val.parquet", index=False)
test_std_set.to_parquet(OUT_DIR / "test_std.parquet", index=False)
test_rand_set.to_parquet(OUT_DIR / "test_rand.parquet", index=False)
user_df.to_parquet(OUT_DIR / "user_features.parquet", index=False)
video_df.to_parquet(OUT_DIR / "video_basic.parquet", index=False)

# 2. 把特征列名和离散词表大小存成 json，后面建 PyTorch 模型时直接读取
feature_meta = {
    "num_users": int(len(user_df)),
    "num_videos": int(len(video_df)),
    "context_sparse_cols": ["tab", "hour"],
    "context_vocab_sizes": {"tab": 15, "hour": 24},
    "user_sparse_cols": user_sparse_cols,
    "user_dense_cols": user_dense_cols,
    "user_vocab_sizes": user_vocab_sizes,
    "video_sparse_cols": video_sparse_cols,
    "video_tag_cols": video_tag_cols,
    "video_dense_cols": video_dense_cols,
    "video_vocab_sizes": video_vocab_sizes,
}
with open(OUT_DIR / "feature_meta.json", "w", encoding="utf-8") as f:
    json.dump(feature_meta, f, indent=2, ensure_ascii=False)

# 3. 顺手体验一下 parquet 的体积和读取速度
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:<24} {p.stat().st_size / 1024**2:>6.2f} MB")

t0 = time.time()
_ = pd.read_parquet(OUT_DIR / "train.parquet")
print(f"重新读取 105 万行 train.parquet 仅用时: {time.time() - t0:.2f} 秒")
# Reconstruct the exact split from the original notebook and frozen sequence code.
import tempfile
sys.path.insert(0,str(ROOT/'snapshot/source'))
from pure_data import prepare
with tempfile.TemporaryDirectory() as tmp:
    _, seq=prepare(ROOT,Path(tmp),False)
    for a in ['train','val','test_std']:
        for k in ('x','y'):
            import hashlib
            expected=json.loads((ROOT/'expected.json').read_text())[a][k]
            assert hashlib.sha256(seq[a][k].tobytes()).hexdigest()==expected
    np.savez_compressed(ROOT/'snapshot/test_std.npz',x=seq['test_std']['x'],y=seq['test_std']['y'])
print("PASS: reconstructed all history and target arrays.")
