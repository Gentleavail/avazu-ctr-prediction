import pandas as pd
import numpy as np

np.random.seed(42)
n = 100000  # 10万条数据

print("正在生成10万条CTR模拟数据...")

# 13个连续特征，和label有相关性
dense_features = {}
for i in range(13):
    # 正样本的特征值整体更大
    dense_features[f'I{i+1}'] = np.concatenate([
        np.random.normal(0, 1, int(n*0.75)),  # 负样本
        np.random.normal(0.5 + i*0.05, 1, int(n*0.25))  # 正样本
    ])

# 26个离散特征，部分类别点击率高
sparse_features = {}
for i in range(26):
    # 每个离散特征有100个类别，其中10个类别点击率高
    high_ctr_cats = np.random.randint(0, 100, 10)
    sparse = np.random.randint(0, 100, n)
    sparse_features[f'C{i+1}'] = [f'cat_{x}' for x in sparse]

# 生成label：连续特征越大越容易点击，高点击率类别更容易点击
dense_sum = sum(dense_features[f'I{i+1}'] for i in range(13))
logit = dense_sum * 0.1 + np.random.normal(0, 0.5, n)

# 离散特征的高点击率类别加权重
for i in range(26):
    high_ctr_cats = np.random.choice(np.arange(100), 10, replace=False)
    for cat in high_ctr_cats:
        logit[sparse_features[f'C{i+1}'] == f'cat_{cat}'] += 0.3

prob = 1 / (1 + np.exp(-logit))
label = np.random.binomial(1, prob, n)

# 拼接数据
df = pd.DataFrame({'label': label})
for k, v in dense_features.items():
    df[k] = v
for k, v in sparse_features.items():
    df[k] = v

# 随机加入一些缺失值
for col in [f'I{i+1}' for i in range(13)]:
    mask = np.random.random(n) < 0.05
    df.loc[mask, col] = np.nan
for col in [f'C{i+1}' for i in range(26)]:
    mask = np.random.random(n) < 0.02
    df.loc[mask, col] = np.nan

# 打乱顺序
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# 保存
df.to_csv('data/raw/criteo_sample.txt', sep=',', index=False)
print(f"数据生成完成！共{len(df)}条，正样本比例：{df['label'].mean():.2%}")
print(f"文件保存到 data/raw/criteo_sample.txt")
