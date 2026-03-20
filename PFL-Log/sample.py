import csv
import logging
import os
import random
import time
from collections import Counter

import numpy as np
import pandas as pd

LABEL = 'ComponentLabel'
dataSet_win10_non_para = 'Cleaned_merge_v2.csv'
dataSet_win10_para = 'merged_win10_para.csv'
dataSet_win5_para = 'Cleaned_merge_win5_para_useful.csv'
dataSet_win15_para = 'Cleaned_merge_win15_para_useful.csv'


class TaskSampler:
    def __init__(self, n_way=5, k_shot_spt=1, k_shot_qry=1, type=0):

        data = dataSet_win10_non_para
        logging.info('Processing CSV file:{}'.format(data))
        # 读取数据
        df = pd.read_csv(data)

        self.n_way = n_way
        self.k_shot_spt = k_shot_spt
        self.k_shot_qry = k_shot_qry
        self.type = type
        # 泛化D组
        # self.train_list_unique = ['KERNEL_error', 'KERNEL_normal', 'MONITOR_normal', 'FATAL_normal', 'APP_normal', 'APP_error']
        # self.test_list_unique = ['HARDWARE_normal', 'LINKCARD_error','LINKCARD_normal', 'MMCS_normal', 'DISCOVERY_normal']
        # 泛化C组
        # self.test_list_unique = ['KERNEL_error', 'KERNEL_normal', 'MONITOR_normal' ,'FATAL_normal', 'APP_normal', 'APP_error']
        # self.train_list_unique = ['HARDWARE_normal', 'LINKCARD_error','LINKCARD_normal', 'MMCS_normal', 'DISCOVERY_normal']
        # 泛化B组
        self.train_list_unique= ['KERNEL_error', 'KERNEL_normal', 'LINKCARD_error', 'LINKCARD_normal', 'MMCS_normal', 'MONITOR_normal']
        self.test_list_unique = ['HARDWARE_normal', 'DISCOVERY_normal', 'FATAL_normal', 'APP_normal', 'APP_error']
        # 泛化A组
        # self.test_list_unique = ['KERNEL_error', 'KERNEL_normal', 'LINKCARD_error', 'LINKCARD_normal', 'MMCS_normal', 'MONITOR_normal']
        # self.train_list_unique = ['HARDWARE_normal', 'DISCOVERY_normal', 'FATAL_normal', 'APP_normal', 'APP_error']
        print(self.test_list_unique)
        logging.info('self.test_list_unique:{}'.format(self.test_list_unique))
        self.train_df = df[df[LABEL].isin(self.train_list_unique)]
        print(len(self.train_df))
        self.test_df = df[df[LABEL].isin(self.test_list_unique)]
        print(len(self.test_df))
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


label_list = []


def embedding():
    # 指定目录路径
    directory = 'E:\logparser-main\pre\classResult_BGL\BGL\meta\embedding'

    # 遍历目录中的文件
    for filename in os.listdir(directory):
        if filename.endswith(".csv"):
            file_path = os.path.join(directory, filename)
            file_extension = os.path.splitext(filename)[0]
            show(file_path)
            # process_data_set(file_path, 10, file_extension)
    print(list(set(label_list)))


def show(csv_file):
    field_name = 'ComponentLabel'

    result = count_categories(csv_file, field_name)
    m = 0
    for category, count in result.items():
        m += 1
        print(f'{category}: {count}')
        label_list.append(category)


def count_categories(csv_file, field_name):
    category_counter = Counter()

    with open(csv_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            category = row[field_name]
            category_counter[category] += 1

    return category_counter


def merge_csv(directory, output_file):
    # 创建一个空的DataFrame来存储所有CSV文件的内容
    merged_df = pd.DataFrame()

    # 遍历目录中的文件
    for filename in os.listdir(directory):
        if filename.endswith(".csv"):
            file_path = os.path.join(directory, filename)
            # 读取CSV文件并将其添加到merged_df中
            df = pd.read_csv(file_path)
            merged_df = pd.concat([merged_df, df], ignore_index=True)

    # 将合并后的DataFrame保存为一个新的CSV文件
    merged_df.to_csv(output_file, index=False)


# 指定目录路径
directory = 'E:\\logparser-main\\pre\\classResult_BGL\\BGL\\meta\\embedding'
# 指定输出文件路径
output_file = 'merged.csv'

# embedding()
# merge_csv(directory, output_file)
