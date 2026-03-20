import copy
import torch
import math
import logging
from collections import OrderedDict

class ServerAMP:
    def __init__(self, initial_model, args):
        """
        初始化FedAMP服务器
        """
        self.global_model = copy.deepcopy(initial_model)
        self.best_acc = 0
        self.round = 0
        
        # FedAMP特定参数
        self.alphaK = args['alphaK']
        self.sigma = args['sigma']
        self.uploaded_models = []
        self.uploaded_ids = []
        
    def e(self, x):
        """
        计算相似度函数
        """
        return math.exp(-x/self.sigma)/self.sigma
        
    def aggregate(self, client_updates):
        """
        聚合客户端更新的模型参数（FedAMP算法）
        """
        self.round += 1
        
        # 保存本轮上传的模型和ID
        self.uploaded_models = [update[1].to('cuda:0') for update in client_updates]  # 确保所有模型都在GPU上
        self.uploaded_ids = [update[0]['client_id'] for update in client_updates]
        
        # 计算每个客户端的个性化聚合模型
        personalized_models = {}
        
        for client_update, client_model in client_updates:
            client_id = client_update['client_id']
            client_model = client_model.to('cuda:0')  # 确保客户端模型在GPU上
            
            # 初始化个性化模型
            mu = copy.deepcopy(self.global_model).to('cuda:0')  # 确保mu在GPU上
            for param in mu.parameters():
                param.data.zero_()
            
            # 计算相似度系数
            num_clients = len(self.uploaded_models)
            coef = torch.zeros(num_clients).to('cuda:0')  # 确保系数张量在GPU上
            
            # 计算与其他客户端模型的相似度
            for j, other_model in enumerate(self.uploaded_models):
                if client_id != self.uploaded_ids[j]:
                    weights_i = torch.cat([p.data.view(-1) for p in client_model.parameters()], dim=0)
                    weights_j = torch.cat([p.data.view(-1) for p in other_model.parameters()], dim=0)
                    sub = (weights_i - weights_j).view(-1)
                    sub = torch.dot(sub, sub)
                    coef[j] = self.alphaK * self.e(sub)
                else:
                    coef[j] = 0
                    
            coef_self = 1 - torch.sum(coef)
            
            # 计算个性化聚合模型
            for j, other_model in enumerate(self.uploaded_models):
                for param, param_j in zip(mu.parameters(), other_model.parameters()):
                    param.data += coef[j] * param_j.data  # 直接使用.data避免梯度计算
                    
            personalized_models[client_id] = (mu, coef_self) 
            
        return personalized_models
    
    def get_model(self):
        """
        获取当前全局模型
        """
        return self.global_model.state_dict()  