import copy
import torch
from collections import OrderedDict

class Server:
    def __init__(self, initial_model):
        """
        初始化联邦学习服务器
        Args:
            initial_model: 初始全局模型
        """
        self.global_model = copy.deepcopy(initial_model)
        self.best_acc = 0
        self.round = 0
        
    def aggregate(self, client_updates):
        """
        聚合客户端更新的模型参数（FedAvg算法）
        Args:
            client_updates: 客户端更新列表，每个元素包含模型参数和训练信息
        """
        self.round += 1
        
        # 提取所有客户端的模型参数
        client_models = [update['model_params'] for update in client_updates]
        
        # 计算GRU模型的平均值
        averaged_weights = OrderedDict()
        for key in client_models[0].keys():
            averaged_weights[key] = torch.stack([client_model[key] for client_model in client_models]).mean(dim=0)
        
        # 更新全局模型
        self.global_model.load_state_dict(averaged_weights)
        
        return self.global_model.state_dict()
    
    def get_model(self):
        """
        获取当前全局模型
        Returns:
            全局GRU模型参数
        """
        return self.global_model.state_dict() 