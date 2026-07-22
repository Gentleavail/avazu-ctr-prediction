import torch
import torch.nn as nn


class LR(nn.Module):
    def __init__(self, dense_feature_num, sparse_feature_num, sparse_feature_info, embedding_dim):
        super(LR, self).__init__()
        self.dense_feature_num = dense_feature_num
        # 连续特征的线性层（如果有连续特征）
        if dense_feature_num > 0:
            self.dense_linear = nn.Linear(dense_feature_num, 1)
        # 离散特征的embedding（LR的权重相当于1维embedding）
        self.sparse_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, 1) for vocab_size in sparse_feature_info.values()
        ])
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, dense_x, sparse_x):
        # 离散特征部分：每个特征的embedding加起来
        sparse_out = torch.zeros((sparse_x.shape[0], 1), device=sparse_x.device)
        for i, embedding in enumerate(self.sparse_embeddings):
            sparse_out += embedding(sparse_x[:, i])
        
        # 连续特征部分（如果有）
        if self.dense_feature_num > 0:
            dense_out = self.dense_linear(dense_x)
            out = dense_out + sparse_out
        else:
            out = sparse_out
            
        return self.sigmoid(out).squeeze(-1)
