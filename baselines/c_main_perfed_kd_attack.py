import logging
import os
from datetime import datetime
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from c_client_perfed_kd import Client
from c_server_perfed_kd import Server
from train2 import gru_model_init, gan_model_init, client_train_noGAN, client_train, client_train_shadow
from sample2 import TaskSampler
import torch.nn as nn
import torch.nn.functional as F
import collections
def setup_logging():
    """设置日志配置"""
    log_dir = os.path.join('customer', 'logs', 'attack')
    os.makedirs(log_dir, exist_ok=True)
    
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'membership_inference_attack_{current_time}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logging.info('Starting Membership Inference Attack Experiment')
    logging.info(f'Log file saved at: {log_file}')

class AttackModel(nn.Module):
    """成员推理攻击模型"""
    def __init__(self, input_size):
        super(AttackModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 256)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(128, 2)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

class MembershipInferenceAttack:
    def __init__(self, target_model, shadow_models_num=1):
        self.target_model = target_model
        self.shadow_models_num = shadow_models_num
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.attack_model = None
        
    def extract_features(self, model, data, labels):
        """提取攻击特征"""
        model.eval()
        with torch.no_grad():
            # 确保数据维度正确
            if len(data.shape) == 3:
                data = data.unsqueeze(0)
            if len(labels.shape) == 0:
                labels = labels.unsqueeze(0)
                
            # 获取模型输出
            logits = model.forward_kd(data, labels, data, labels)
            probs = F.softmax(logits, dim=1)
            
            features = []
            # 1. 预测概率
            features.append(probs)
            # 2. 预测概率的熵
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
            features.append(entropy.unsqueeze(1))
            # 3. 最高预测概率
            max_prob, _ = torch.max(probs, dim=1)
            features.append(max_prob.unsqueeze(1))
            # 4. 预测概率的方差
            var_prob = torch.var(probs, dim=1)
            features.append(var_prob.unsqueeze(1))
            
            return torch.cat(features, dim=1)
    
    def train_shadow_models(self, trainloader, client_id):
        """训练影子模型并保存"""
        shadow_models = []
        shadow_model_dir = os.path.join('customer', 'shadow_models')
        os.makedirs(shadow_model_dir, exist_ok=True)
        
        # 检查是否存在已保存的影子模型
        saved_models = [f for f in os.listdir(shadow_model_dir) if f.startswith('shadow_model_') and f.endswith('.pth')]
        
        if len(saved_models) >= self.shadow_models_num:
            # 如果存在足够的已保存模型，直接加载
            logging.info("Loading existing shadow models...")
            for i in range(self.shadow_models_num):
                shadow_model = gru_model_init().to(self.device)
                model_path = os.path.join(shadow_model_dir, f'shadow_model_{i}.pth')
                shadow_model.load_state_dict(torch.load(model_path))
                shadow_models.append(shadow_model)
                logging.info(f"Loaded shadow model {i+1}/{self.shadow_models_num}")
        else:
            # 训练新的影子模型
            logging.info(f"Training {self.shadow_models_num} shadow models...")
            for i in range(self.shadow_models_num):
                shadow_model = gru_model_init().to(self.device)
                shadow_gan = gan_model_init().generator.to(self.device)
                
                # 训练影子模型
                shadow_model, _, _, _, _, _ = client_train_noGAN(
                    shadow_model,
                    num_batch=30,
                    trainloader=trainloader,

                    id=client_id,
                    generator=shadow_gan
                )
                
                # 保存模型
                model_path = os.path.join(shadow_model_dir, f'shadow_model_{i}.pth')
                torch.save(shadow_model.state_dict(), model_path)
                
                shadow_models.append(shadow_model)
                logging.info(f"Shadow model {i+1}/{self.shadow_models_num} trained and saved")
        
        return shadow_models
    
    def prepare_attack_data(self, shadow_models, trainloader, client_id):
        """准备攻击数据"""
        attack_features = []
        attack_labels = []
        
        for shadow_model in shadow_models:
            # 获取成员数据
            x_spt, y_spt, x_qry, y_qry = trainloader.batch_task_sample(10, client_id)
            x_spt = torch.as_tensor(x_spt).to(self.device)
            y_spt = torch.as_tensor(y_spt).to(self.device)
            
            # 调整数据维度
            x_spt_reshaped = x_spt.reshape(-1, x_spt.shape[2], x_spt.shape[3])
            y_spt_reshaped = y_spt.reshape(-1)
            
            # 提取成员数据特征
            member_features = self.extract_features(shadow_model, x_spt_reshaped, y_spt_reshaped)
            attack_features.append(member_features)
            attack_labels.extend([1] * len(member_features))
            
            # 调整非成员数据维度
            x_qry = torch.as_tensor(x_qry).to(self.device)
            y_qry = torch.as_tensor(y_qry).to(self.device)
            x_qry_reshaped = x_qry.reshape(-1, x_qry.shape[2], x_qry.shape[3])
            y_qry_reshaped = y_qry.reshape(-1)
            
            # 提取非成员数据特征
            non_member_features = self.extract_features(shadow_model, x_qry_reshaped, y_qry_reshaped)
            attack_features.append(non_member_features)
            attack_labels.extend([0] * len(non_member_features))
        
        return torch.cat(attack_features), torch.tensor(attack_labels).to(self.device)
    
    def train_attack_model(self, attack_features, attack_labels):
        """训练攻击模型"""
        input_size = attack_features.shape[1]
        self.attack_model = AttackModel(input_size).to(self.device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.attack_model.parameters(), lr=0.01)
        
        # 训练攻击模型
        self.attack_model.train()
        num_epochs = 50
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            outputs = self.attack_model(attack_features)
            loss = criterion(outputs, attack_labels)
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                accuracy = (torch.argmax(outputs, dim=1) == attack_labels).float().mean()
                logging.info(f'Attack Model - Epoch [{epoch+1}/{num_epochs}], '
                           f'Loss: {loss.item():.4f}, Accuracy: {accuracy.item():.4f}')
    
    def evaluate_attack(self, target_data, target_labels, true_membership):
        """评估攻击效果"""
        self.attack_model.eval()
        with torch.no_grad():
            # 调整数据维度
            target_data_reshaped = target_data.reshape(-1, target_data.shape[2], target_data.shape[3])
            target_labels_reshaped = target_labels.reshape(-1)
            
            # 确保真实成员标签维度匹配
            true_membership = true_membership.repeat(target_data.shape[1])
            
            features = self.extract_features(self.target_model, target_data_reshaped, target_labels_reshaped)
            outputs = self.attack_model(features)
            predictions = torch.argmax(outputs, dim=1)
            probs = F.softmax(outputs, dim=1)[:, 1]
            
            # 计算评估指标
            accuracy = (predictions == true_membership).float().mean()
            
            
            return {
                'accuracy': accuracy.item()
            }

def main():
    # 设置日志
    setup_logging()
    
    # 初始化参数
    num_clients = 6
    num_rounds = 1
    participation_rate = 1
    trainloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=0)
    testloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=2)
    
    # 记录实验配置
    logging.info('Experiment Configuration:')
    logging.info(f'Number of Clients: {num_clients}')
    logging.info(f'Number of Rounds: {num_rounds}')
    logging.info(f'Client Participation Rate: {participation_rate}')
    
    # 初始化目标模型和服务器
    target_model = gru_model_init()
    server = Server(target_model, num_clusters=3)
    

    logging.info("Training target model...")
    clients = []
    for i in range(num_clients):
        client = Client(client_id=i, trainloader=trainloader, testloader=testloader)
        clients.append(client)
    
    # 联邦学习训练过程
    for round_idx in range(num_rounds):
        logging.info(f'Round {round_idx + 1}/{num_rounds}')
        
        # 选择参与客户端
        num_participating = max(1, int(num_clients * participation_rate))
        participating_clients = np.random.choice(clients, num_participating, replace=False)
        
        # 客户端本地训练
        client_updates = []
        for client in participating_clients:
            global_models, global_gans = server.get_models()
            update, _ = client.train(global_models, global_gans, num_batch=5)
            client_updates.append(update)
        
        # 服务器聚合
        global_models, global_gans = server.aggregate(client_updates)
    
    # 开始成员推理攻击实验
    logging.info("Starting membership inference attack...")

    # gan_model = gan_model_init()
    # gan_model.train_gan(500)
    # 为不同的隐私保护方法进行攻击实验
    methods = {
        # 'baseline': lambda: client_train_noGAN(target_model, 20, trainloader, 0),
        'gan_only': lambda: client_train(target_model, 10, trainloader, 0, gan_model.generator)
        # 'gan_kd': lambda: client_train(target_model, 5, trainloader, 0, gan_model_init().generator)
    }
    
    results = {}
    for method_name, train_fn in methods.items():
        logging.info(f"\nTesting {method_name}...")
        
        # 尝试加载已有模型
        model, loaded = load_model(method_name)
        
        # 如果没有找到已保存的模型，则训练新模型
        if not loaded:
            logging.info(f"Training new target model for {method_name}...")
            model, _, _, _, _, _ = train_fn()
            # 保存新训练的模型
            save_model(model, method_name)
        # model = gru_model_init()
        # model.load_state_dict(collections.OrderedDict(global_models[0]))
        # 初始化攻击器
        attacker = MembershipInferenceAttack(model)
        
        # 训练影子模型
        shadow_models = attacker.train_shadow_models(trainloader, 0)
        
        # 准备攻击数据
        attack_features, attack_labels = attacker.prepare_attack_data(shadow_models, trainloader, 0)
        
        # 训练攻击模型
        attacker.train_attack_model(attack_features, attack_labels)
        
        # 评估攻击效果
        num_evaluations = 10
        member_accuracies = []
        non_member_accuracies = []
        
        for _ in range(num_evaluations):
            # 每次获取新的数据样本
            x_spt, y_spt, x_qry, y_qry = trainloader.batch_task_sample(10, 0)
            x_spt = torch.as_tensor(x_spt).to(attacker.device)
            y_spt = torch.as_tensor(y_spt).to(attacker.device)
            x_qry = torch.as_tensor(x_qry).to(attacker.device)
            y_qry = torch.as_tensor(y_qry).to(attacker.device)

            # 评估成员数据
            member_result = attacker.evaluate_attack(
                x_spt, y_spt, 
                torch.ones(x_spt.shape[0]).to(attacker.device)
            )
            member_accuracies.append(member_result['accuracy'])  # 假设返回的是字典，包含accuracy键

            # 评估非成员数据
            non_member_result = attacker.evaluate_attack(
                x_qry, y_qry,
                torch.zeros(x_qry.shape[0]).to(attacker.device)
            )
            non_member_accuracies.append(non_member_result['accuracy'])
        
        # 转换为张量并计算统计值
        member_accuracies = torch.tensor(member_accuracies)
        non_member_accuracies = torch.tensor(non_member_accuracies)
        
        # 计算平均值和标准差
        avg_member_acc = torch.mean(member_accuracies)
        std_member_acc = torch.std(member_accuracies)
        avg_non_member_acc = torch.mean(non_member_accuracies)
        std_non_member_acc = torch.std(non_member_accuracies)
        
        logging.info(f"\n{method_name} 评估结果:")
        logging.info(f"成员数据准确率: {avg_member_acc:.4f} ± {std_member_acc:.4f}")
        logging.info(f"非成员数据准确率: {avg_non_member_acc:.4f} ± {std_non_member_acc:.4f}")

    
    logging.info("\nAttack experiment completed.")


def save_model(model, method_name):
    """保存模型"""
    model_dir = os.path.join('customer', 'target_models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f'target_model_{method_name}.pth')
    torch.save(model.state_dict(), model_path)
    logging.info(f"Saved target model for {method_name} at {model_path}")
    return model_path

def load_model(method_name):
    """加载模型"""
    model_dir = os.path.join('customer', 'target_models')
    model_path = os.path.join(model_dir, f'target_model_{method_name}.pth')
    if os.path.exists(model_path):
        model = gru_model_init()
        model.load_state_dict(torch.load(model_path))
        model = model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        logging.info(f"Loaded target model for {method_name} from {model_path}")
        return model, True
    return None, False

if __name__ == '__main__':
    main()