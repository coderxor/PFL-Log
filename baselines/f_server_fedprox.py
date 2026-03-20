import copy
import torch
import logging
from collections import OrderedDict

class ServerProx:
    def __init__(self, initial_model, args):
        """
        初始化FedProx服务器
        """
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.global_model = copy.deepcopy(initial_model).to(self.device)
        self.best_acc = 0
        self.round = 0
        
    def aggregate(self, client_updates):
        """
        聚合客户端更新的模型参数（FedAvg）
        """
        self.round += 1
        
        # 获取所有客户端的总样本数
        total_samples = sum(update[0]['train_samples'] for update in client_updates)
        
        # 初始化聚合模型参数
        aggregated_params = OrderedDict()
        for name, param in self.global_model.state_dict().items():
            aggregated_params[name] = torch.zeros_like(param)
            
        # 加权平均所有客户端的模型参数
        for client_dict, _ in client_updates:
            client_samples = client_dict['train_samples']
            weight = client_samples / total_samples
            
            for name, param in client_dict['model_params'].items():
                aggregated_params[name] += param.to(self.device) * weight
                
        # 更新全局模型
        self.global_model.load_state_dict(aggregated_params)
        
        return self.global_model.state_dict()
    
    def get_model(self):
        """
        获取当前全局模型
        """
        return self.global_model.state_dict() 