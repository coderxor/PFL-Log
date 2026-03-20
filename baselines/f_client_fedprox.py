import copy
import math
import torch
from train import gru_model_init, client_test, client_train_prox
import time
import os
from torch.utils.tensorboard import SummaryWriter
import logging

class ClientProx:
    def __init__(self, client_id, trainloader, testloader, args):
        """
        初始化FedProx客户端
        """
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.client_id = client_id
        self.trainloader = trainloader
        self.testloader = testloader
        self.model = gru_model_init().to(self.device)
        
        # FedProx特定参数
        self.mu = args['mu']  # proximal term系数
        self.learning_rate = args['learning_rate']
        self.global_model = None  # 用于存储全局模型
        
    def train(self, global_model=None, num_batch=10):
        """
        本地训练
        """
        if global_model is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in global_model.items()})
        
        # 使用新的client_train_prox函数
        model, avg_loss, avg_acc, avg_precision, avg_recall, avg_f1 = client_train_prox(
            model=self.model,
            num_batch=num_batch,
            trainloader=self.trainloader,
            global_model=global_model,
            mu=self.mu,
            client_id=self.client_id
        )
        
        self.model = model
        
        return {
            'client_id': self.client_id,
            'model_params': self.model.state_dict(),
            'train_loss': avg_loss,
            'train_acc': avg_acc,
            'train_samples': num_batch * self.model.task_num,  # 总样本数
            'train_precision': avg_precision,
            'train_recall': avg_recall,
            'train_f1': avg_f1
        }, self.model
    
    def test(self, model, test_num_batch=5, round_idx=0):
        """
        本地测试
        """
        model = model.to(self.device)
        
        if round_idx < 20:
            # 使用对数函数计算前10轮的更新步长，加1是为了避免log(1)=0的情况
            test_update_step = max(1, int(math.log(round_idx + 1, 2) * 2))
        elif 20 <= round_idx < 25:
            test_update_step = 2*round_idx - 10
        else:
            test_update_step = 45
        meta_acc_c, avg_precision, avg_recall, avg_f1 = client_test(
            model,
            test_num_batch,
            self.testloader if self.testloader else self.trainloader,
            self.client_id,
            test_update_step
        )
        
        return {
            'client_id': self.client_id,
            'test_acc': meta_acc_c,
            'test_precision': avg_precision,
            'test_recall': avg_recall,
            'test_f1': avg_f1
        }

