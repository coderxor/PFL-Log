import logging
import random

import numpy as np
import pandas as pd

LABEL = 'ComponentLabel'
dataSet_win10_non_para = 'Cleaned_merge_v2.csv'
dataSet_win10_para = 'merged_win10_para.csv'
dataSet_win5_para = 'Cleaned_merge_win5_para_useful.csv'
dataSet_win15_para = 'Cleaned_merge_win15_para_useful.csv'


class TaskSampler:
    def __init__(self, n_way=5, k_shot_spt=1, k_shot_qry=1, type=0, client_id=None):
        data = dataSet_win10_para
        logging.info('Processing CSV file:{}'.format(data))
        # 读取数据
        df = pd.read_csv(data)

        self.n_way = n_way
        self.k_shot_spt = k_shot_spt
        self.k_shot_qry = k_shot_qry
        self.type = type
        
        # 所有可能的训练标签
        all_normal_labels = ['KERNEL_normal', 'LINKCARD_normal', 'MMCS_normal', 'MONITOR_normal']
        all_error_labels = ['KERNEL_error', 'LINKCARD_error']
        
        # 为每个客户端随机选择标签
        # if client_id is not None:
        #     random.seed(client_id)  # 确保每个客户端的选择是固定的
            
        #     # 确保至少选择一个错误标签和一个正常标签
        #     selected_error = random.sample(all_error_labels, 1)
        #     selected_normal = random.sample(all_normal_labels, 2)  # 选择2个正常标签
            
        #     # 从剩余的所有标签中随机选择1个
        #     remaining_labels = list(set(all_normal_labels + all_error_labels) - set(selected_error) - set(selected_normal))
        #     selected_remaining = random.sample(remaining_labels, 1)
            
        #     # 合并所有选择的标签
        #     self.train_list_unique = selected_error + selected_normal + selected_remaining
        #     logging.info(f'Client {client_id} using training labels: {self.train_list_unique}')
        # else:
        #     
        self.train_list_unique = all_normal_labels + all_error_labels

        self.test_list_unique = ['HARDWARE_normal', 'DISCOVERY_normal', 'FATAL_normal', 'APP_normal', 'APP_error']
        logging.info('self.test_list_unique:{}'.format(self.test_list_unique))
        
        self.train_df = df[df[LABEL].isin(self.train_list_unique)]
        self.test_df = df[df[LABEL].isin(self.test_list_unique)]

        if self.type == 0:
            logging.info('begin sample --- train_df')
        elif self.type == 1:
            logging.info('begin sample --- val_df')
        else:
            logging.info('begin sample --- test_df')

    def task_sample(self):
        def sample_data(dataset, unique_list):
            qry_set = []
            spt_set = []
            # 获取正常标签列表
            normal_labels = [label for label in unique_list if label.endswith('_normal')]
            # 获取异常标签列表
            error_labels = [label for label in unique_list if label.endswith('_error')]
            # 随机采样一个正常标签和异常标签
            sampled_labels = [random.choice(normal_labels), random.choice(error_labels)]

            for label in sampled_labels:
                class_data = dataset[dataset[LABEL] == label]
                # 采样k个索引
                # Sample support set indices
                spt_samples = class_data.sample(self.k_shot_spt, replace=False).index.tolist()

                # Remove support set samples from the data
                remaining_data = class_data.drop(spt_samples)

                # Sample query set indices from the remaining data
                qry_samples = remaining_data.sample(self.k_shot_qry, replace=False).index.tolist()
                spt_set.extend(spt_samples)
                qry_set.extend(qry_samples)

            return dataset.loc[spt_set], dataset.loc[qry_set], sampled_labels

        if self.type == 0:
            spt_set, qry_set, sampled_labels = sample_data(self.train_df, self.train_list_unique)
        else:
            spt_set, qry_set, sampled_labels = sample_data(self.test_df, self.test_list_unique)

        def extract_data_labels(dataset):
            x = dataset['LogSequenceRepresentation'].apply(eval)
            y_component_label = dataset[LABEL].tolist()

            return x, y_component_label

        spt_x, spt_y = extract_data_labels(spt_set)
        spt_x = [list(seq) for seq in spt_x]
        # 将标签列表转换为索引列表
        spt_y = np.concatenate((np.zeros(int(self.k_shot_spt)), np.ones(int(self.k_shot_spt)))).tolist()
        spt_y = [int(x) for x in spt_y]

        qry_x, qry_y = extract_data_labels(qry_set)
        qry_x = [list(seq) for seq in qry_x]
        qry_y = np.concatenate((np.zeros(int(self.k_shot_qry)), np.ones(int(self.k_shot_qry)))).tolist()
        qry_y = [int(x) for x in qry_y]
        return spt_x, spt_y, qry_x, qry_y

    def batch_task_sample(self, task_num):
        x_spt = []
        y_spt = []
        x_qry = []
        y_qry = []
        for _ in range(task_num):
            spt_x, spt_y, qry_x, qry_y = self.task_sample()
            x_spt.append(spt_x)
            y_spt.append(spt_y)
            x_qry.append(qry_x)
            y_qry.append(qry_y)

        return x_spt, y_spt, x_qry, y_qry