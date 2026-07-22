import urllib.request
import os

print("正在下载Criteo 10万条采样数据...")
url = "https://raw.githubusercontent.com/shenweichen/DeepCTR/master/examples/criteo_sample.txt"
save_path = "data/raw/criteo_sample.txt"

# 创建目录
os.makedirs(os.path.dirname(save_path), exist_ok=True)

# 下载文件
urllib.request.urlretrieve(url, save_path)
print(f"下载完成！文件已保存到 {save_path}")
print(f"文件大小: {os.path.getsize(save_path) / 1024 / 1024:.2f} MB")
