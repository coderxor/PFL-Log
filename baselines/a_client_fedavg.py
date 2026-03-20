import copy
import math
import torch
from train2 import gru_model_init, client_train, client_test, gan_model_init

class Client:
    def __init__(self, client_id, trainloader, testloader):
        """
        初始化联邦学习客户端
        Args:
            client_id: 客户端ID
            trainloader: 训练数据加载器
            testloader: 测试数据加载器
        """
        self.client_id = client_id
        self.trainloader = trainloader
        self.testloader = testloader
        self.model = gru_model_init()  # 初始化GRU模型
        self.gan_model = gan_model_init()  # 初始化GAN生成器
        
    def train(self, global_model=None, global_gan=None, num_batch=5):
        """
        本地训练
        Args:
            global_model: 全局GRU模型参数
            global_gan: 全局GAN生成器参数
            num_batch: 训练批次
        Returns:
            更新后的模型参数和训练指标
        """
        if global_model is not None:
            self.model.load_state_dict(global_model)
        
        if global_gan is not None:
            self.gan_model.generator.load_state_dict(global_gan)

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
        },self.model
    
    def test(self, model, test_num_batch=1, round_idx=0):
        """
        本地测试
        Args:
            global_model: 全局GRU模型参数
            global_gan: 全局GAN生成器参数
            test_num_batch: 测试批次
        Returns:
            测试指标
        """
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