import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # 解决OpenMP库冲突

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd

from src.data.data_loader import DataLoader as CTRDataLoader
from src.features.feature_builder import FeatureBuilder, CTRDataset
from src.models.lr import LR
from src.models.deepfm import DeepFM
from src.utils.metrics import evaluate


def main():
    # 1. 加载配置
    with open('config/config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    device = torch.device(config['train']['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 2. 数据处理
    data_loader = CTRDataLoader(config)
    train_path = config['data']['processed_path'] + "train.csv"
    test_path = config['data']['processed_path'] + "test.csv"
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        # 先尝试读取处理好的数据
        print("Loading processed data...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    else:
        # 没有就重新处理
        train_df, test_df = data_loader.run()
    
    # 3. 特征工程
    print("Building features...")
    feature_builder = FeatureBuilder(config)
    train_df = feature_builder.fit_transform(train_df)
    test_df = feature_builder.transform(test_df)
    feature_columns = feature_builder.get_feature_columns()
    
    # 4. 构建DataLoader
    train_dataset = CTRDataset(train_df, feature_columns['dense_features'], feature_columns['sparse_features'])
    test_dataset = CTRDataset(test_df, feature_columns['dense_features'], feature_columns['sparse_features'])
    train_loader = DataLoader(train_dataset, batch_size=config['train']['batch_size'], shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config['train']['batch_size'], shuffle=False, num_workers=0)
    
    # 5. 初始化模型
    model_name = config['model']['name']
    print(f"Initializing model: {model_name}")
    if model_name == 'lr':
        model = LR(
            dense_feature_num=len(feature_columns['dense_features']),
            sparse_feature_num=len(feature_columns['sparse_features']),
            sparse_feature_info=feature_columns['sparse_feature_info'],
            embedding_dim=feature_columns['embedding_dim']
        )
    elif model_name == 'deepfm':
        model = DeepFM(
            dense_feature_num=len(feature_columns['dense_features']),
            sparse_feature_info=feature_columns['sparse_feature_info'],
            embedding_dim=feature_columns['embedding_dim'],
            hidden_units=config['model']['hidden_units'],
            dropout=config['model']['dropout'],
            use_bn=config['model']['use_bn']
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    model = model.to(device)
    
    # 6. 优化器和损失函数
    weight_decay = float(config['train'].get('weight_decay', 0))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config['train']['learning_rate']), weight_decay=weight_decay)
    criterion = nn.BCELoss()
    
    # 7. 训练循环
    best_auc = 0
    for epoch in range(config['train']['epochs']):
        model.train()
        total_loss = 0
        for i, batch in enumerate(train_loader):
            dense_x = batch['dense'].to(device)
            sparse_x = batch['sparse'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            preds = model(dense_x, sparse_x)
            loss = criterion(preds, labels)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # 打印日志
            if (i+1) % config['train']['log_interval'] == 0:
                print(f"Epoch {epoch+1}/{config['train']['epochs']}, Step {i+1}, Loss: {total_loss/(i+1):.4f}")
        
        # 每个epoch结束后在测试集评估
        test_auc, test_logloss = evaluate(model, test_loader, device)
        print(f"Epoch {epoch+1} finished, Test AUC: {test_auc:.4f}, Test LogLoss: {test_logloss:.4f}")
        
        # 保存最好的模型
        if test_auc > best_auc:
            best_auc = test_auc
            torch.save(model.state_dict(), f"best_{model_name}.pth")
            print(f"Best model saved, AUC: {best_auc:.4f}")
    
    print(f"Training finished! Best AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
