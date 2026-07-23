import torch
import torch.nn as nn

class LR(nn.Module):
    """逻辑回归模型"""
    def __init__(self, dense_feature_num, sparse_feature_num, sparse_feature_info, embedding_dim, use_bias=True):
        super(LR, self).__init__()
        self.dense_feature_num = dense_feature_num
        self.use_bias = use_bias
        
        # 全局偏置项（对应全局CTR基准）
        if self.use_bias:
            self.global_bias = nn.Parameter(torch.zeros(1))
        
        # 连续特征的线性层（如果有连续特征）
        if dense_feature_num > 0:
            self.dense_linear = nn.Linear(dense_feature_num, 1)
        
        # 离散特征的embedding（LR的权重相当于1维embedding）
        self.sparse_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, 1) for vocab_size in sparse_feature_info.values()
        ])
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, dense_x, sparse_x):
        # 全局偏置
        if self.use_bias:
            total_out = self.global_bias
        else:
            total_out = torch.zeros((sparse_x.shape[0], 1), device=sparse_x.device)
        
        # 离散特征部分：每个特征的embedding加起来
        for i, embedding in enumerate(self.sparse_embeddings):
            total_out = total_out + embedding(sparse_x[:, i])
        
        # 连续特征部分（如果有）
        if self.dense_feature_num > 0:
            dense_out = self.dense_linear(dense_x)
            total_out = total_out + dense_out
            
        return self.sigmoid(total_out).squeeze(-1)
