import collections
import copy
import math
import torch
from train import gru_model_init, client_train, client_test, gan_model_init

class Client:
    def __init__(self, client_id, trainloader, testloader):
        """
        初始化个性化联邦学习客户端
        Args:
            client_id: 客户端ID
            trainloader: 训练数据加载器
            testloader: 测试数据加载器
        """
        self.client_id = client_id
        self.trainloader = trainloader
        self.testloader = testloader
        self.model = gru_model_init()
        self.gan_model = gan_model_init()
        
    def _find_closest_model(self, global_models):
        """
        找到最接近当前本地模型的全局模型
        Args:
            global_models: 全局模型列表
        Returns:
            最接近的模型索引
        """
        device = next(self.model.parameters()).device  # 获取模型当前所在的设备
        local_params = torch.cat([p.flatten() for p in self.model.state_dict().values()]).to(device)
        
        min_distance = float('inf')
        closest_idx = 0
        
        for idx, global_model in enumerate(global_models):
            global_params = torch.cat([p.flatten() for p in global_model.values()]).to(device)
            distance = torch.norm(local_params - global_params)
            
            if distance < min_distance:
                min_distance = distance
                closest_idx = idx
                
        return closest_idx
    
    def train(self, global_models=None, global_gans=None, num_batch=10):
        """
        本地训练
        Args:
            global_models: 全局GRU模型参数列表
            global_gans: 全局GAN生成器参数列表
            num_batch: 训练批次
        Returns:
            更新后的模型参数和训练指标，以及模型本身
        """
        if global_models is not None and global_gans is not None:
            # 找到最接近的全局模型
            closest_idx = self._find_closest_model(global_models)
            self.model.load_state_dict(collections.OrderedDict(global_models[closest_idx]))
            # 只有当GAN参数不为空时才加载
            if global_gans[closest_idx]:
                self.gan_model.generator.load_state_dict(global_gans[closest_idx])
            
        self.gan_model.train_gan(100)
        # 本地训练
        self.model, avg_loss, avg_acc, avg_precision, avg_recall, avg_f1 = client_train(
            self.model,
            num_batch,
            self.trainloader,
            self.client_id,
            self.gan_model.generator
        )
        
        return {
            'client_id': self.client_id,
            'model_params': copy.deepcopy(self.model.state_dict()),
            'gan_params': copy.deepcopy(self.gan_model.generator.state_dict()),
            'train_loss': avg_loss,
            'train_acc': avg_acc,
            'train_precision': avg_precision,
            'train_recall': avg_recall,
            'train_f1': avg_f1
        }, self.model
    
    def test(self, test_model, test_num_batch=5, round_idx=0):
        """
        本地测试
        Args:
            global_models: 全局GRU模型参数列表
            global_gans: 全局GAN生成器参数列表
            test_num_batch: 测试批次
        Returns:
            测试指标
        """
        if round_idx < 5:
            test_update_step = 1
        elif round_idx < 10:
            test_update_step = 5
        else:
            test_update_step = 2*round_idx - 10
        meta_acc_c, avg_precision, avg_recall, avg_f1 = client_test(
            test_model,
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
