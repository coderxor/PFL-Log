import torch
import torch.nn as nn
import torch.nn.functional as F
from sample2 import TaskSampler
from train2 import gru_model_init, client_train, client_train_noGAN, client_train_kd, client_test_kd, gan_model_init

class MembershipInferenceAttack:  
    def __init__(self, target_model, shadow_models_num=5, attack_batch_size=32):
        self.target_model = target_model
        self.shadow_models_num = shadow_models_num
        self.attack_batch_size = attack_batch_size
        self.attack_model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def prepare_shadow_data(self, trainloader, client_id):
        """准备影子模型的训练数据"""
        x_spt, y_spt, x_qry, y_qry = trainloader.batch_task_sample(self.shadow_models_num, client_id)
        return (torch.as_tensor(x_spt).to(self.device), 
                torch.as_tensor(y_spt).to(self.device),
                torch.as_tensor(x_qry).to(self.device), 
                torch.as_tensor(y_qry).to(self.device))
                
    def train_shadow_models(self, trainloader, client_id):
        """训练影子模型"""
        shadow_models = []
        for i in range(self.shadow_models_num):
            # 初始化影子模型
            shadow_model = gru_model_init().to(self.device)
            
            # 使用与目标模型相同的训练过程
            shadow_model, _, _, _, _, _ = client_train_noGAN(
                shadow_model, 
                num_batch=5,
                trainloader=trainloader,
                id=client_id,
                generator=gan_model_init().generator
            )
            shadow_models.append(shadow_model)
        return shadow_models
        
    def generate_attack_features(self, model, data, labels):
        """生成攻击特征"""
        model.eval()
        with torch.no_grad():
            # 获取模型的预测概率分布
            logits = model.forward_kd(data, labels, data, labels)
            probs = F.softmax(logits, dim=1)
            
            # 提取攻击特征
            features = []
            # 1. 预测概率
            features.append(probs)
            # 2. 预测概率的熵
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
            features.append(entropy.unsqueeze(1))
            # 3. 最大预测概率
            max_prob, _ = torch.max(probs, dim=1)
            features.append(max_prob.unsqueeze(1))
            # 4. 预测概率的方差
            var_prob = torch.var(probs, dim=1)
            features.append(var_prob.unsqueeze(1))
            
            return torch.cat(features, dim=1)
            
    def prepare_attack_data(self, shadow_models, trainloader, client_id):
        """准备攻击模型的训练数据"""
        attack_features = []
        attack_labels = []
        
        for shadow_model in shadow_models:
            # 获取成员数据
            x_member, y_member, _, _ = self.prepare_shadow_data(trainloader, client_id)
            member_features = self.generate_attack_features(shadow_model, x_member, y_member)
            attack_features.append(member_features)
            attack_labels.extend([1] * len(member_features))  # 1表示是成员
            
            # 获取非成员数据
            _, _, x_non_member, y_non_member = self.prepare_shadow_data(trainloader, client_id)
            non_member_features = self.generate_attack_features(shadow_model, x_non_member, y_non_member)
            attack_features.append(non_member_features)
            attack_labels.extend([0] * len(non_member_features))  # 0表示非成员
            
        return torch.cat(attack_features), torch.tensor(attack_labels).to(self.device)
        
    def train_attack_model(self, attack_features, attack_labels):
        """训练攻击模型"""
        input_size = attack_features.shape[1]
        self.attack_model = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        ).to(self.device)
        
        optimizer = torch.optim.Adam(self.attack_model.parameters())
        criterion = nn.CrossEntropyLoss()
        
        # 训练攻击模型
        self.attack_model.train()
        for epoch in range(50):
            optimizer.zero_grad()
            outputs = self.attack_model(attack_features)
            loss = criterion(outputs, attack_labels)
            loss.backward()
            optimizer.step()
            
    def evaluate_attack(self, target_data, target_labels):
        """评估攻击效果"""
        self.attack_model.eval()
        with torch.no_grad():
            features = self.generate_attack_features(self.target_model, target_data, target_labels)
            outputs = self.attack_model(features)
            predictions = torch.argmax(outputs, dim=1)
            
            # 计算评估指标
            accuracy = (predictions == target_labels).float().mean()
            tp = ((predictions == 1) & (target_labels == 1)).sum().float()
            fp = ((predictions == 1) & (target_labels == 0)).sum().float()
            fn = ((predictions == 0) & (target_labels == 1)).sum().float()
            tn = ((predictions == 0) & (target_labels == 0)).sum().float()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            return {
                'accuracy': accuracy.item(),
                'precision': precision.item(),
                'recall': recall.item(),
                'f1': f1.item()
            }


def run_membership_inference_attack(target_model, trainloader, testloader, client_id):
    """运行成员推理攻击实验"""
    # 初始化攻击器
    attacker = MembershipInferenceAttack(target_model)
    
    # 1. 训练影子模型
    print("Training shadow models...")
    shadow_models = attacker.train_shadow_models(trainloader, client_id)
    
    # 2. 准备攻击数据
    print("Preparing attack data...")
    attack_features, attack_labels = attacker.prepare_attack_data(shadow_models, trainloader, client_id)
    
    # 3. 训练攻击模型
    print("Training attack model...")
    attacker.train_attack_model(attack_features, attack_labels)
    
    # 4. 评估攻击效果
    print("Evaluating attack...")
    # 准备目标模型的成员和非成员数据
    x_member, y_member, x_non_member, y_non_member = attacker.prepare_shadow_data(testloader, client_id)
    
    # 评估成员数据
    member_results = attacker.evaluate_attack(x_member, torch.ones(len(x_member)).to(attacker.device))
    # 评估非成员数据
    non_member_results = attacker.evaluate_attack(x_non_member, torch.zeros(len(x_non_member)).to(attacker.device))
    
    return {
        'member_results': member_results,
        'non_member_results': non_member_results
    }

trainloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=0)
testloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=2)

def compare_privacy_methods():
    """比较不同隐私保护方法的效果"""
    methods = {
        'baseline': {
            'model': gru_model_init(),
            'train_fn': client_train_noGAN  # 不使用GAN的基准方法
        },
        'gan_only': {
            'model': gru_model_init(),
            'train_fn': client_train  # 只使用GAN的方法
        },
        'gan_kd': {
            'model': gru_model_init(),
            'train_fn': client_train  # 使用GAN和知识蒸馏的完整方法
        }
    }
    
    results = {}
    for method_name, method in methods.items():
        # 训练模型
        model = method['model']
        model, _, _, _, _, _ = method['train_fn'](model, num_batch=5, trainloader=trainloader, id=0)
        
        # 进行成员推理攻击
        attack_results = run_membership_inference_attack(model, trainloader, testloader, 0)
        results[method_name] = attack_results
        
    return results