import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import yaml
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
from src.data.data_loader import DataLoader as CTRDataLoader


def main():
    # 1. 加载配置
    with open('config/config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 2. 数据处理
    data_loader = CTRDataLoader(config)
    train_df, val_df, test_df = data_loader.run()
    
    # 3. 准备特征
    sparse_features = data_loader.sparse_features
    print(f"\nUsing features: {sparse_features}")
    
    # LightGBM直接用类别特征，不需要哈希编码，指定categorical_feature即可
    for col in sparse_features:
        train_df[col] = train_df[col].astype('category')
        val_df[col] = val_df[col].astype('category')
        test_df[col] = test_df[col].astype('category')
    
    X_train = train_df[sparse_features]
    y_train = train_df['label']
    X_val = val_df[sparse_features]
    y_val = val_df['label']
    X_test = test_df[sparse_features]
    y_test = test_df['label']
    
    # 4. 训练LightGBM
    print("\nTraining LightGBM...")
    params = {
        'objective': 'binary',
        'metric': ['auc', 'binary_logloss'],
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 6,
        'min_data_in_leaf': 20,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'lambda_l2': 1e-3,
        'verbose': 1,
        'seed': 42
    }
    
    train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=sparse_features)
    val_data = lgb.Dataset(X_val, label=y_val, categorical_feature=sparse_features, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=20),
            lgb.log_evaluation(period=20)
        ]
    )
    
    # 5. 评估
    print("\nEvaluating...")
    val_pred = model.predict(X_val, num_iteration=model.best_iteration)
    test_pred = model.predict(X_test, num_iteration=model.best_iteration)
    
    val_auc = roc_auc_score(y_val, val_pred)
    test_auc = roc_auc_score(y_test, test_pred)
    test_logloss = log_loss(y_test, test_pred)
    
    print(f"\nBest iteration: {model.best_iteration}")
    print(f"Val AUC: {val_auc:.4f}")
    print(f"Final Test AUC: {test_auc:.4f}, Test LogLoss: {test_logloss:.4f}")
    
    # 6. 特征重要性
    print("\nTop 10 feature importance:")
    importance = pd.DataFrame({
        'feature': sparse_features,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    print(importance.head(10).to_string(index=False))
    
    # 保存模型
    model.save_model('best_lgb.txt')
    print("\nLightGBM model saved to best_lgb.txt")


if __name__ == "__main__":
    main()
