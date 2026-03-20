import copy
import torch
import logging
import numpy as np
from collections import OrderedDict
import torch.nn.functional as F
from torch import nn
from sample import TaskSampler
from train2 import gan_model_init, gru_model_init, knowledge_distillation_train

class Server:
    def __init__(self, initial_model, num_clusters=3, distillation_epochs=10, temperature=2.0):
        """
        初始化个性化联邦学习服务器
        Args:
            initial_model: 初始全局模型
            num_clusters: 聚类数量
            distillation_epochs: 知识蒸馏的训练轮数
            temperature: 知识蒸馏的温度参数
        """
        self.num_clusters = num_clusters
        self.global_models = [copy.deepcopy(initial_model) for _ in range(num_clusters)]
        self.global_gans = [{} for _ in range(num_clusters)]
        self.round = 0
        self.distillation_epochs = distillation_epochs
        self.temperature = temperature
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def _flatten_params(self, state_dict):
        """将模型参数展平为一维向量"""
        return torch.cat([p.flatten() for p in state_dict.values()])
    
    def _knowledge_distillation_loss(self, student_logits, teacher_logits, temperature):
        """
        计算知识蒸馏损失
        """
        soft_targets = F.softmax(teacher_logits / temperature, dim=1)
        student_log_softmax = F.log_softmax(student_logits / temperature, dim=1)
        kd_loss = -(soft_targets * student_log_softmax).sum(dim=1).mean()
        return kd_loss * (temperature ** 2)
    
    def _distill_models(self, teacher_models):
        """
        通过知识蒸馏将多个教师模型的知识蒸馏到一个新的学生模型中
        Args:
            teacher_models: 教师模型列表
            synthetic_data: 合成数据加载器
        Returns:
            student_model: 蒸馏后的学生模型
        """
        # 初始化数据加载器
        trainloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=0)
        # 创建新的学生模型
        student_model = gru_model_init().to(self.device)
        
        # 创建GAN生成器（用于生成合成数据）
        generator = gan_model_init().generator.to(self.device)
        
        logging.info(f"Starting knowledge distillation with {len(teacher_models)} teacher models")
        
        try:
            # 使用knowledge_distillation_train函数进行蒸馏
            trained_student, avg_loss = knowledge_distillation_train(
                teacher_models=teacher_models,
                student_model=student_model,
                trainloader=trainloader,  # 直接使用传入的synthetic_data作为trainloader
                generator=generator,
                temperature=self.temperature,
                epochs=self.distillation_epochs
            )
            
            logging.info(f"Knowledge distillation completed with average loss: {avg_loss:.4f}")
            return trained_student
            
        except Exception as e:
            logging.error(f"Error during knowledge distillation: {str(e)}")
            # 如果蒸馏失败，返回未训练的学生模型
            return student_model
    
    
    def _average_gans(self, cluster_gans):
        """
        直接平均GAN参数
        Args:
            cluster_gans: 簇内的GAN参数列表
        Returns:
            averaged_gan_weights: 平均后的GAN参数
        """
        if not cluster_gans:
            return {}
        
        # 计算GAN参数的平均值
        averaged_gan_weights = {}
        for key in cluster_gans[0].keys():
            try:
                # 确保数据类型是浮点型
                stacked_params = torch.stack([
                    gan[key].float() if isinstance(gan[key], torch.Tensor) 
                    else torch.tensor(gan[key], dtype=torch.float32) 
                    for gan in cluster_gans
                ])
                averaged_gan_weights[key] = stacked_params.mean(dim=0)
            except Exception as e:
                logging.error(f"Error averaging GAN parameters for key {key}: {str(e)}")
                continue
            
        return averaged_gan_weights

    def aggregate(self, client_updates):
        """
        使用知识蒸馏聚合客户端更新的模型参数，GAN采用直接平均
        """
        self.round += 1
        
        # 提取所有客户端的模型参数并展平
        client_models = [update['model_params'] for update in client_updates]
        client_gans = [update['gan_params'] for update in client_updates]
        
        # 聚类
        flattened_params = [self._flatten_params(model).cpu() for model in client_models]
        features = torch.stack(flattened_params).numpy()
        X = torch.tensor(features)
        kmeans = KMeans(self.num_clusters)
        cluster_labels, _ = kmeans(X)
        
        
        # 对每个簇进行知识蒸馏和GAN平均
        for cluster_idx in range(self.num_clusters):
            # 获取当前簇的模型和GAN
            cluster_models = [model for model, label in zip(client_models, cluster_labels) 
                            if label == cluster_idx]
            cluster_gans = [gan for gan, label in zip(client_gans, cluster_labels) 
                          if label == cluster_idx]
            
            if not cluster_models:  # 如果簇为空，跳过
                continue
            
            # 将状态字典转换为模型实例
            teacher_models = []
            for model_state in cluster_models:
                model = gru_model_init().to(self.device)
                try:
                    model.load_state_dict(model_state)
                    teacher_models.append(model)
                except Exception as e:
                    logging.error(f"Error loading model state dict: {str(e)}")
                    continue
            
            # 通过知识蒸馏获得新的模型
            distilled_model = self._distill_models(teacher_models)
            self.global_models[cluster_idx] = distilled_model
            
            # GAN直接平均
            averaged_gan = self._average_gans(cluster_gans)
            self.global_gans[cluster_idx] = averaged_gan
        
        logging.info(f'Round {self.round}: Completed clustering, knowledge distillation and GAN averaging')
        return [model.state_dict() for model in self.global_models], self.global_gans
    
    
    def get_models(self):
        """获取所有全局模型"""
        return [model.state_dict() for model in self.global_models], self.global_gans


class KMeans(torch.nn.Module):
    def __init__(self, num_clusters, max_iter=100):
        super(KMeans, self).__init__()
        self.num_clusters = num_clusters
        self.max_iter = max_iter

    def forward(self, X):
        # Initialize cluster centers randomly
        centroids = X[torch.randperm(X.size(0))[:self.num_clusters]]

        for _ in range(self.max_iter):
            # Calculate the distances between each point and the centroids
            dist = torch.cdist(X, centroids)

            # Assign each point to the nearest centroid
            labels = dist.argmin(dim=1)

            # Recalculate the centroids based on the mean of the points assigned to each centroid
            new_centroids = torch.stack([X[labels == i].mean(dim=0) for i in range(self.num_clusters)])

            # If centroids do not change, break early
            if torch.allclose(centroids, new_centroids):
                break
            centroids = new_centroids

        return labels, centroids 
    
# 生成模拟数据
def generate_noisy_data(n_samples=5, n_features=100, noise_level=0.01):
    """
    生成模拟的模型参数数据
    Args:
        n_samples: 样本数量（客户端数量）
        n_features: 特征数量（参数维度）
        noise_level: 噪声水平
    """
    # 基础参数向量
    base_params = np.random.uniform(-0.05, 0.05, n_features)
    
    # 为每个样本添加小噪声
    client_updates = []
    for _ in range(n_samples):
        noise = np.random.normal(0, noise_level, n_features)
        sample = base_params + noise
        client_updates.append(sample)
    
    return torch.tensor(np.array(client_updates))