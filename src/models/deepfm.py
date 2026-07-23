import torch
import torch.nn as nn

class DeepFM(nn.Module):
    """DeepFM模型：FM一阶 + FM二阶 + DNN，共享embedding"""
    def __init__(self, dense_feature_num, sparse_feature_info, embedding_dim, hidden_units, dropout=0.2, use_bn=True, use_bias=True):
        super(DeepFM, self).__init__()
        self.dense_feature_num = dense_feature_num
        self.sparse_feature_num = len(sparse_feature_info)
        self.embedding_dim = embedding_dim
        self.use_bias = use_bias
        
        # 全局偏置项
        if self.use_bias:
            self.global_bias = nn.Parameter(torch.zeros(1))
        
        # ========== FM部分 ==========
        # 一阶部分：和LR一样
        if dense_feature_num > 0:
            self.fm_first_order_dense = nn.Linear(dense_feature_num, 1)
        self.fm_first_order_sparse = nn.ModuleList([
            nn.Embedding(vocab_size, 1) for vocab_size in sparse_feature_info.values()
        ])
        # 二阶部分：共享embedding
        self.fm_second_order_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, embedding_dim) for vocab_size in sparse_feature_info.values()
        ])
        
        # ========== Deep部分 ==========
        # DNN输入维度：连续特征 + 所有离散特征embedding拼接
        deep_input_dim = dense_feature_num + self.sparse_feature_num * embedding_dim
        layers = []
        for units in hidden_units:
            layers.append(nn.Linear(deep_input_dim, units))
            if use_bn:
                layers.append(nn.BatchNorm1d(units))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            deep_input_dim = units
        self.deep_layers = nn.Sequential(*layers)
        self.deep_output = nn.Linear(hidden_units[-1], 1)
        
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, dense_x, sparse_x):
        batch_size = sparse_x.shape[0]
        device = sparse_x.device
        
        # 全局偏置
        if self.use_bias:
            total_out = self.global_bias
        else:
            total_out = torch.zeros((batch_size, 1), device=device)
        
        # ========== FM一阶计算 ==========
        first_order_sparse = torch.zeros((batch_size, 1), device=device)
        for i, embedding in enumerate(self.fm_first_order_sparse):
            first_order_sparse = first_order_sparse + embedding(sparse_x[:, i])
        total_out = total_out + first_order_sparse
        
        if self.dense_feature_num > 0:
            first_order_dense = self.fm_first_order_dense(dense_x)
            total_out = total_out + first_order_dense
        
        # ========== FM二阶计算 ==========
        # 拿到所有离散特征的embedding
        sparse_embeds = []
        for i, embedding in enumerate(self.fm_second_order_embeddings):
            sparse_embeds.append(embedding(sparse_x[:, i]))
        sparse_embeds = torch.stack(sparse_embeds, dim=1)  # [batch, sparse_num, embed_dim]
        
        # FM二阶公式：0.5 * (sum(embed)^2 - sum(embed^2))
        sum_embed = torch.sum(sparse_embeds, dim=1)  # [batch, embed_dim]
        sum_embed_square = sum_embed * sum_embed
        square_embed = sparse_embeds * sparse_embeds
        square_sum_embed = torch.sum(square_embed, dim=1)
        fm_second_order = 0.5 * torch.sum(sum_embed_square - square_sum_embed, dim=1, keepdim=True)
        total_out = total_out + fm_second_order
        
        # ========== Deep部分计算 ==========
        # 连续特征和离散embedding拼接
        sparse_flatten = sparse_embeds.view(batch_size, -1)
        if self.dense_feature_num > 0:
            deep_input = torch.cat([dense_x, sparse_flatten], dim=1)
        else:
            deep_input = sparse_flatten
        deep_out = self.deep_layers(deep_input)
        deep_out = self.deep_output(deep_out)
        total_out = total_out + deep_out
        
        return self.sigmoid(total_out).squeeze(-1)
