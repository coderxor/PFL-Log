import copy
import math
import torch
from train import gru_model_init, client_train_noGAN, client_test

class ClientAMP:
    def __init__(self, client_id, trainloader, testloader, args):
        """
        初始化FedAMP客户端
        """
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.client_id = client_id
        self.trainloader = trainloader
        self.testloader = testloader
        self.model = gru_model_init().to(self.device)  # 将模型移到正确设备
        self.client_u = copy.deepcopy(self.model)  # 用于存储上一轮的模型
        
        # FedAMP特定参数
        self.alphaK = args['alphaK']
        self.lamda = args['lamda']
        
    def train(self, global_model=None, num_batch=10):
        """
        本地训练
        """
        if global_model is not None:
            # 确保模型状态字典在正确的设备上
            self.model.load_state_dict({k: v.to(self.device) for k, v in global_model.items()})

        # 本地训练
        self.model, avg_loss, avg_acc, avg_precision, avg_recall, avg_f1 = client_train_noGAN(
            self.model,
            num_batch,
            self.trainloader,
            self.client_id
        )
        
        return {
            'client_id': self.client_id,
            'model_params': copy.deepcopy(self.model.state_dict()),
            'train_loss': avg_loss,
            'train_acc': avg_acc,
            'train_precision': avg_precision,
            'train_recall': avg_recall,
            'train_f1': avg_f1
        }, self.model

    def update_local_model(self, mu, coef_self):
        """
        更新本地模型参数
        """
        # 确保所有模型都在正确的设备上
        mu = mu.to(self.device)
        coef_self = coef_self.to(self.device)
        
        # 更新client_u（上一轮的模型）
        for new_param, old_param, self_param in zip(
            mu.parameters(), 
            self.client_u.parameters(), 
            self.model.parameters()
        ):
            old_param.data = (new_param.data + coef_self * self_param.data).clone()
    
    def test(self, model, test_num_batch=5, round_idx=0):
        """
        本地测试
        """
        # 确保模型在正确的设备上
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