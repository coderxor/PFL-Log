import copy
import torch
import logging
from collections import OrderedDict

class Server:
    def __init__(self, initial_model):
        """
        初始化联邦学习服务器
        Args:
            initial_model: 初始全局模型
        """
        self.global_model = copy.deepcopy(initial_model)
        self.global_gan = None  # 将在第一次聚合时初始化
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
        client_gans = [update['gan_params'] for update in client_updates]
        
        # 计算GRU模型的平均值
        averaged_weights = OrderedDict()
        for key in client_models[0].keys():
            averaged_weights[key] = torch.stack([client_model[key] for client_model in client_models]).mean(dim=0)
        
        # 计算GAN生成器的平均值
        averaged_gan_weights = OrderedDict()
        for key in client_gans[0].keys():
            # 确保数据类型是浮点型
            stacked_params = torch.stack([
                gan[key].float() if isinstance(gan[key], torch.Tensor) 
                else torch.tensor(gan[key], dtype=torch.float32) 
                for gan in client_gans
            ])
            averaged_gan_weights[key] = stacked_params.mean(dim=0)
        
        # 更新全局模型
        self.global_model.load_state_dict(averaged_weights)
        self.global_gan = averaged_gan_weights
        
        # 记录训练信息
        avg_train_loss = sum(update['train_loss'] for update in client_updates) / len(client_updates)
        avg_train_acc = sum(update['train_acc'] for update in client_updates) / len(client_updates)
        
        logging.info(f'Round {self.round}:')
        logging.info(f'Average Training Loss: {avg_train_loss:.4f}')
        logging.info(f'Average Training Accuracy: {avg_train_acc:.4f}')
        
        return self.global_model.state_dict(), self.global_gan
    
    def get_model(self):
        """
        获取当前全局模型
        Returns:
            全局GRU模型参数和GAN生成器参数
        """
        return self.global_model.state_dict(), self.global_gan 