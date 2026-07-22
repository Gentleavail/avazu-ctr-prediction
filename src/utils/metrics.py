import numpy as np
import torch
from sklearn.metrics import roc_auc_score, log_loss


def cal_auc(y_true, y_pred):
    """计算AUC"""
    return roc_auc_score(y_true, y_pred)


def cal_logloss(y_true, y_pred):
    """计算对数损失"""
    return log_loss(y_true, y_pred)


def evaluate(model, data_loader, device):
    """模型评估函数"""
    model.eval()
    y_pred_list = []
    y_true_list = []
    
    with torch.no_grad():
        for batch in data_loader:
            dense_x = batch['dense'].to(device)
            sparse_x = batch['sparse'].to(device)
            labels = batch['label'].to(device)
            
            preds = model(dense_x, sparse_x)
            y_pred_list.extend(preds.cpu().numpy())
            y_true_list.extend(labels.cpu().numpy())
    
    auc = cal_auc(y_true_list, y_pred_list)
    logloss = cal_logloss(y_true_list, y_pred_list)
    return auc, logloss
