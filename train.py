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
    # 删除旧的处理数据，重新处理
    import shutil
    if os.path.exists(config['data']['processed_path']):
        shutil.rmtree(config['data']['processed_path'])
    
    train_df, val_df, test_df = data_loader.run()
    
    # 3. 特征工程
    print("Building features...")
    feature_builder = FeatureBuilder(config)
    train_df = feature_builder.fit_transform(train_df)
    val_df = feature_builder.transform(val_df)
    test_df = feature_builder.transform(test_df)
    feature_columns = feature_builder.get_feature_columns()
    
    # 4. 构建DataLoader
    train_dataset = CTRDataset(train_df, feature_columns['dense_features'], feature_columns['sparse_features'])
    val_dataset = CTRDataset(val_df, feature_columns['dense_features'], feature_columns['sparse_features'])
    test_dataset = CTRDataset(test_df, feature_columns['dense_features'], feature_columns['sparse_features'])
    
    train_loader = DataLoader(train_dataset, batch_size=config['train']['batch_size'], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config['train']['batch_size'], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config['train']['batch_size'], shuffle=False, num_workers=0)
    
    # 5. 初始化模型
    model_name = config['model']['name']
    print(f"Initializing model: {model_name}")
    if model_name == 'lr':
        model = LR(
            dense_feature_num=len(feature_columns['dense_features']),
            sparse_feature_num=len(feature_columns['sparse_features']),
            sparse_feature_info=feature_columns['sparse_feature_info'],
            embedding_dim=feature_columns['embedding_dim'],
            use_bias=config['model'].get('use_bias', True)
        )
    elif model_name == 'deepfm':
        model = DeepFM(
            dense_feature_num=len(feature_columns['dense_features']),
            sparse_feature_info=feature_columns['sparse_feature_info'],
            embedding_dim=feature_columns['embedding_dim'],
            hidden_units=config['model']['hidden_units'],
            dropout=config['model']['dropout'],
            use_bn=config['model']['use_bn'],
            use_bias=config['model'].get('use_bias', True)
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    model = model.to(device)
    
    # 6. 优化器和损失函数
    weight_decay = float(config['train'].get('weight_decay', 0))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config['train']['learning_rate']), weight_decay=weight_decay)
    criterion = nn.BCELoss()
    
    # 7. 训练循环 + 早停
    best_auc = 0
    early_stop_patience = config['train'].get('early_stop_patience', 3)
    no_improve_epochs = 0
    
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
                print(f"Epoch {epoch+1}/{config['train']['epochs']}, Step {i+1}, Train Loss: {total_loss/(i+1):.4f}")
        
        # 每个epoch结束后在验证集评估
        val_auc, val_logloss = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1} finished, Val AUC: {val_auc:.4f}, Val LogLoss: {val_logloss:.4f}")
        
        # 早停逻辑
        if val_auc > best_auc:
            best_auc = val_auc
            no_improve_epochs = 0
            torch.save(model.state_dict(), f"best_{model_name}.pth")
            print(f"Best model saved, Val AUC: {best_auc:.4f}")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= early_stop_patience:
                print(f"Early stop at epoch {epoch+1}, no improvement for {early_stop_patience} epochs")
                break
    
    # 加载最好的模型，在测试集评估
    model.load_state_dict(torch.load(f"best_{model_name}.pth"))
    test_auc, test_logloss = evaluate(model, test_loader, device)
    print(f"\nFinal Test AUC: {test_auc:.4f}, Test LogLoss: {test_logloss:.4f}")
    print(f"Training finished! Best Val AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
