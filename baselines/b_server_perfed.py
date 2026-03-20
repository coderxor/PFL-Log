import copy
import torch
import logging
import numpy as np
from collections import OrderedDict
import torch.nn.functional as F
from torch import nn
from sample import TaskSampler
from train import gan_model_init
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns
import pickle
import os

class Server:
    def __init__(self, initial_model, num_clusters=3, distillation_epochs=10):
        """
        初始化个性化联邦学习服务器
        Args:
            initial_model: 初始全局模型
            num_clusters: 聚类数量
        """
        self.num_clusters = num_clusters
        self.global_models = [copy.deepcopy(initial_model) for _ in range(num_clusters)]
        self.global_gans = [{} for _ in range(num_clusters)]
        self.round = 0
        
    def _flatten_params(self, state_dict):
        """将模型参数展平为一维向量"""
        return torch.cat([p.flatten() for p in state_dict.values()])
    
    def aggregate(self, client_updates):
        """
        聚类并聚合客户端更新的模型参数
        Args:
            client_updates: 客户端更新列表
        """
        self.round += 1
        
        # 提取所有客户端的模型参数并展平
        client_models = [update['model_params'] for update in client_updates]
        client_gans = [update['gan_params'] for update in client_updates]
        
        # 将模型参数展平为特征向量用于聚类，并转移到CPU
        flattened_params = [self._flatten_params(model).cpu() for model in client_models]
        features = torch.stack(flattened_params).numpy()
        X = torch.tensor(features)
        kmeans = KMeans(self.num_clusters)
        cluster_labels,_ = kmeans(X)
        
        # 创建保存目录
        save_dir = 'customer/clustering_data'
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存数据
        data = {
            'client_models': client_models,
            'cluster_labels': cluster_labels
        }
        
        with open(os.path.join(save_dir, 'round_clustering_data.pkl'), 'wb') as f:
            pickle.dump(data, f)
        
        logging.info("Saved clustering data for round")
        
        # 对每个簇进行参数平均
        for cluster_idx in range(self.num_clusters):
            # 获取当前簇的模型和GAN参数
            cluster_models = [model for model, label in zip(client_models, cluster_labels) 
                            if label == cluster_idx]
            cluster_gans = [gan for gan, label in zip(client_gans, cluster_labels) 
                          if label == cluster_idx]
            
            if not cluster_models:  # 如果簇为空，跳过
                continue
                
            # 计算模型参数的平均值
            averaged_weights = OrderedDict()
            for key in cluster_models[0].keys():
                averaged_weights[key] = torch.stack([model[key] for model in cluster_models]).mean(dim=0)
            
            # 更新该簇的全局模型
            self.global_models[cluster_idx].load_state_dict(averaged_weights)
            
            # 计算GAN参数的平均值
            averaged_gan_weights = OrderedDict()
            for key in cluster_gans[0].keys():
                # 确保数据类型是浮点型
                stacked_params = torch.stack([
                    gan[key].float() if isinstance(gan[key], torch.Tensor) 
                    else torch.tensor(gan[key], dtype=torch.float32) 
                    for gan in cluster_gans
                ])
                averaged_gan_weights[key] = stacked_params.mean(dim=0)
            
            self.global_gans[cluster_idx] = averaged_gan_weights
        
        logging.info(f'Round {self.round}: Completed clustering and averaging')
        return [model.state_dict() for model in self.global_models], self.global_gans
    
    def get_models(self):
        """
        获取所有全局模型
        Returns:
            所有全局GRU模型参数和GAN生成器参数
        """
        return [model.state_dict() for model in self.global_models], self.global_gans
    
    def visualize_clustering(self, client_models, cluster_labels, save_path='customer/figures/clustering.pdf'):
        """
        可视化聚类结果，每个客户端模型的参数作为散点
        Args:
            client_models: 客户端模型参数列表(state_dict格式)
            cluster_labels: 聚类标签
            save_path: 图像保存路径
        """
        # 将每个模型的参数展平为一个向量
        param_vectors = []
        for model_state_dict in client_models:
            params = []
            for param in model_state_dict.values():
                params.extend(param.cpu().numpy().flatten())
            param_vectors.append(params)
        
        # 转换为numpy数组
        param_vectors = np.array(param_vectors)
        
        # 使用PCA降维到2维
        pca = PCA(n_components=2)
        reduced_points = pca.fit_transform(param_vectors)
        
        # 设置绘图样式
        plt.style.use('seaborn')
        plt.figure(figsize=(8, 6))
        
        # 设置颜色方案
        colors = sns.color_palette("husl", n_colors=self.num_clusters)
        
        # 绘制每个簇的点
        for i in range(self.num_clusters):
            # 获取当前簇的点
            cluster_points = reduced_points[cluster_labels == i]
            
            # 绘制散点
            plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                       c=[colors[i]], label=f'Cluster {i+1}',
                       alpha=0.7, s=100)
        
        # 计算并绘制聚类中心
        cluster_centers = []
        for i in range(self.num_clusters):
            cluster_points = reduced_points[cluster_labels == i]
            if len(cluster_points) > 0:
                center = cluster_points.mean(axis=0)
                cluster_centers.append(center)
        
        if cluster_centers:
            cluster_centers = np.array(cluster_centers)
            plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1],
                       c='black', marker='*', s=200,
                       label='Centroids', linewidth=1.5)
        
        # 添加标题和标签
        plt.title('Model Parameter Distribution', fontsize=12, pad=10)
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=10)
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', fontsize=10)
        
        # 添加图例
        plt.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图像
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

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