import logging
import random
import numpy as np
import pandas as pd
from numpy.random import dirichlet

LABEL = 'ComponentLabel'
dataSet_win10_non_para = 'Cleaned_merge_v2.csv'
dataSet_win10_para = 'merged_win10_para.csv'
dataSet_win5_para = 'Cleaned_merge_win5_para_useful.csv'
dataSet_win15_para = 'Cleaned_merge_win15_para_useful.csv'

def simulate_client_distribution(num_clients=20, alpha=1.0, min_samples=300, max_samples=1000):
    """
    模拟不同客户端的样本分布
    Args:
        num_clients: 客户端数量
        alpha: 狄利克雷分布的集中度参数
        min_samples: 每个客户端的最小样本数
        max_samples: 每个客户端的最大样本数
    Returns:
        dict: 每个客户端的类别分布
    """
    # 所有可能的类别
    all_labels = ['KERNEL_error', 'KERNEL_normal', 'LINKCARD_error', 'LINKCARD_normal', 
                 'MMCS_normal', 'MONITOR_normal', 'HARDWARE_normal', 'DISCOVERY_normal', 
                 'FATAL_normal', 'APP_normal', 'APP_error']
    
    client_distributions = {}
    
    for client_id in range(num_clients):
        # 随机生成该客户端的总样本数
        total_samples = np.random.randint(min_samples, max_samples + 1)
        
        # 为每个客户端生成狄利克雷分布
        proportions = dirichlet([alpha] * len(all_labels))
        # 将比例转换为实际样本数
        samples = (proportions * total_samples).astype(int)
        # 确保总和等于total_samples
        samples[-1] += total_samples - samples.sum()
        
        # 存储该客户端的分布
        client_distributions[client_id] = dict(zip(all_labels, samples))
    
    return client_distributions

class TaskSampler:
    def __init__(self, n_way=5, k_shot_spt=1, k_shot_qry=1, type=0, alpha=2.0):
        data = dataSet_win10_para
        logging.info('Processing CSV file:{}'.format(data))
        # 读取数据
        df = pd.read_csv(data)
    
        self.n_way = n_way
        self.k_shot_spt = k_shot_spt
        self.k_shot_qry = k_shot_qry
        self.type = type
        self.alpha = alpha
        
        # 泛化A组
        self.test_list_unique = ['KERNEL_error', 'KERNEL_normal', 'LINKCARD_error', 'LINKCARD_normal', 'MMCS_normal', 'MONITOR_normal']
        self.train_list_unique = ['HARDWARE_normal', 'DISCOVERY_normal', 'FATAL_normal', 'APP_normal', 'APP_error']
        
        # 使用模拟数据
        self.client_distributions = simulate_client_distribution(num_clients=30, alpha=alpha)

        # 根据type选择数据集
        if self.type == 0:
            self.df = df[df[LABEL].isin(self.train_list_unique)]
            logging.info('begin sample --- train_df')
        else:
            self.df = df[df[LABEL].isin(self.test_list_unique)]
            logging.info('begin sample --- test_df')

    def get_client_distribution(self, client_id):
        """获取指定客户端的类别分布"""
        return self.client_distributions[client_id]

    def task_sample(self, client_id):
        def sample_data(unique_list, client_distribution):
            qry_set = []
            spt_set = []
            
            # 获取正常标签列表和异常标签列表
            normal_labels = [label for label in unique_list if label.endswith('_normal')]
            error_labels = [label for label in unique_list if label.endswith('_error')]
            
            # 从客户端的分布中获取对应类别的样本数
            normal_samples = {label: client_distribution[label] for label in normal_labels}
            error_samples = {label: client_distribution[label] for label in error_labels}
            
            # 根据样本数选择标签
            total_normal = sum(normal_samples.values())
            total_error = sum(error_samples.values())
            
            # 计算选择概率
            normal_probs = [count/total_normal for count in normal_samples.values()]
            error_probs = [count/total_error for count in error_samples.values()]
            
            # 选择标签
            sampled_normal = np.random.choice(list(normal_samples.keys()), p=normal_probs)
            sampled_error = np.random.choice(list(error_samples.keys()), p=error_probs)
            sampled_labels = [sampled_normal, sampled_error]

            # 从实际数据中采样
            for label in sampled_labels:
                class_data = self.df[self.df[LABEL] == label]
                # 采样k个索引
                spt_samples = class_data.sample(self.k_shot_spt, replace=False).index.tolist()
                remaining_data = class_data.drop(spt_samples)
                qry_samples = remaining_data.sample(self.k_shot_qry, replace=False).index.tolist()
                spt_set.extend(spt_samples)
                qry_set.extend(qry_samples)

            return self.df.loc[spt_set], self.df.loc[qry_set], sampled_labels

        if self.type == 0:
            spt_set, qry_set, sampled_labels = sample_data(self.train_list_unique, self.get_client_distribution(client_id))
        else:
            spt_set, qry_set, sampled_labels = sample_data(self.test_list_unique, self.get_client_distribution(client_id))

        def extract_data_labels(dataset):
            x = dataset['LogSequenceRepresentation'].apply(eval)
            y_component_label = dataset[LABEL].tolist()
            return x, y_component_label

        spt_x, spt_y = extract_data_labels(spt_set)
        spt_x = [list(seq) for seq in spt_x]
        spt_y = np.concatenate((np.zeros(int(self.k_shot_spt)), np.ones(int(self.k_shot_spt)))).tolist()
        spt_y = [int(x) for x in spt_y]

        qry_x, qry_y = extract_data_labels(qry_set)
        qry_x = [list(seq) for seq in qry_x]
        qry_y = np.concatenate((np.zeros(int(self.k_shot_qry)), np.ones(int(self.k_shot_qry)))).tolist()
        qry_y = [int(x) for x in qry_y]
        
        return spt_x, spt_y, qry_x, qry_y

    def batch_task_sample(self, task_num, client_id):
        x_spt = []
        y_spt = []
        x_qry = []
        y_qry = []
        for _ in range(task_num):
            spt_x, spt_y, qry_x, qry_y = self.task_sample(client_id)
            x_spt.append(spt_x)
            y_spt.append(spt_y)
            x_qry.append(qry_x)
            y_qry.append(qry_y)

        return x_spt, y_spt, x_qry, y_qry