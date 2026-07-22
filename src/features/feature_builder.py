import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder


class FeatureBuilder:
    def __init__(self, config):
        self.config = config
        self.dense_features = config['features']['dense_features']
        self.sparse_features = config['features']['sparse_features']
        self.embedding_dim = config['features']['embedding_dim']
        self.hash_bucket_size = config['features']['hash_bucket_size']
        self.label_encoders = {}  # 保存每个离散特征的编码器
        
    def fit_transform(self, train_df):
        """在训练集上拟合特征编码器"""
        # 连续特征不需要编码，直接用
        # 离散特征：哈希编码，防止测试集出现训练集没有的类别
        for col in self.sparse_features:
            train_df[col] = train_df[col].apply(lambda x: hash(x) % self.hash_bucket_size)
            
        # 统计每个离散特征的唯一值个数，用于embedding层初始化
        self.sparse_feature_info = {}
        for col in self.sparse_features:
            self.sparse_feature_info[col] = self.hash_bucket_size
            
        return train_df
    
    def transform(self, df):
        """对测试集/验证集做特征转换"""
        for col in self.sparse_features:
            df[col] = df[col].apply(lambda x: hash(x) % self.hash_bucket_size)
        return df
    
    def get_feature_columns(self):
        """返回特征信息，用于模型初始化"""
        return {
            'dense_features': self.dense_features,
            'sparse_features': self.sparse_features,
            'sparse_feature_info': self.sparse_feature_info,
            'embedding_dim': self.embedding_dim
        }


class CTRDataset(Dataset):
    """PyTorch自定义数据集，用于DataLoader加载"""
    def __init__(self, df, dense_features, sparse_features):
        self.labels = df['label'].values.astype(np.float32)
        self.has_dense = len(dense_features) > 0
        if self.has_dense:
            self.dense_features = df[dense_features].values.astype(np.float32)
        self.sparse_features = df[sparse_features].values.astype(np.int64)
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        ret = {
            'sparse': self.sparse_features[idx],
            'label': self.labels[idx]
        }
        if self.has_dense:
            ret['dense'] = self.dense_features[idx]
        else:
            ret['dense'] = np.array([], dtype=np.float32)
        return ret
