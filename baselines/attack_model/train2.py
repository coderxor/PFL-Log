import argparse
import collections
import copy
import datetime
import logging
import os
import sys
import time
import gan
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch import optim
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F

from gru_net import GRUNet, ImitationNet
from memory import MemoryModule

sys.path.append('../..')
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
pd.set_option('display.max_columns', 1000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1000)
# os.environ["CUDA_VISIBLE_DEVICE"] = '1/'


current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
data = '{}'.format(current_time)

def get_args():
    parser = argparse.ArgumentParser(description='Meta-Learning Args')

    parser.add_argument('--update_lr', type=float, default=0.01)
    parser.add_argument('--meta_lr', type=float, default=0.0001)
    parser.add_argument('--task_num', type=int, default=6)
    parser.add_argument('--update_step', type=int, default=2)
    parser.add_argument('--update_step_test', type=int, default=5)

    parser.add_argument('--input_size', type=int, default=256)
    parser.add_argument('--hidden_size', type=int, default=512)
    parser.add_argument('--output_size', type=int, default=2)
    parser.add_argument('--num_layers', type=int, default=1)

    parser.add_argument('--n_way', type=int, default=2)
    parser.add_argument('--k_shot_spt', type=int, default=10)
    parser.add_argument('--k_shot_qry', type=int, default=10)

    parser.add_argument('--memory_size', type=int, default=4)
    parser.add_argument('--sequence_size', type=int, default=10)
    parser.add_argument('--feature_size', type=int, default=256)
    parser.add_argument('--memory_read_num', type=int, default=2)

    parser.add_argument('--attenuation_factor', type=float, default=0.99)
    parser.add_argument('--imitation_rate_beta', type=float, default=0.7)

    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--l2_regularization', type=float, default=0.001)
    args = parser.parse_args()
    return args


last_loss = 10
last_acc = 0
last_acc_ad = 0


class Meta(nn.Module):
    def __init__(self, args):

        super(Meta, self).__init__()

        self.update_lr = args.update_lr
        self.meta_lr = args.meta_lr
        self.task_num = args.task_num
        self.update_step = args.update_step
        self.input_size = args.input_size
        self.hidden_size = args.hidden_size
        self.num_layers = args.num_layers
        self.output_size = args.output_size
        self.n_way = args.n_way
        self.k_shot_spt = args.k_shot_spt
        self.k_shot_qry = args.k_shot_qry
        self.attenuation_factor = args.attenuation_factor
        self.memory_size = args.memory_size
        self.sequence_size = args.sequence_size
        self.feature_size = args.feature_size
        self.memory_read_num = args.memory_read_num
        self.imitation_rate_beta = args.imitation_rate_beta
        self.l2_regularization = args.l2_regularization
        self.weight_decay = args.weight_decay

        self.net = GRUNet(self.input_size, self.hidden_size, self.num_layers, self.output_size)
        self.memory_module = MemoryModule(self.memory_size, self.k_shot_spt * self.n_way, self.sequence_size,
                                          self.feature_size)
        self.imitation_module = ImitationNet(self.input_size, self.hidden_size, 1, self.output_size)

        self.meta_op = optim.AdamW(self.net.parameters(), lr=self.meta_lr, weight_decay=self.weight_decay)
        self.memory_op = optim.AdamW(self.imitation_module.parameters(), lr=self.meta_lr,
                                     weight_decay=self.weight_decay)

    def calculate_metrics(self, y_true, y_pred):
        """计算Precision, Recall, F1"""
        
        # 将真实标签和预测标签转换为 NumPy 数组或列表
        y_true = y_true.cpu().numpy()
        y_pred = y_pred.cpu().numpy()
        
        # 计算 TP, FP, TN, FN
        TP = sum((y_true == 1) & (y_pred == 1))  # 真正例
        FP = sum((y_true == 0) & (y_pred == 1))  # 假正例
        TN = sum((y_true == 0) & (y_pred == 0))  # 真负例
        FN = sum((y_true == 1) & (y_pred == 0))  # 假负例

        # 计算 Precision 和 Recall
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0  # 防止除以零
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0  # 防止除以零
        
        # 计算 F1 分数
        if (precision + recall) > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0
        
        # 确保返回的是浮点数
        return float(precision), float(recall), float(f1)



    def forward(self, x_spt, y1_spt, x_qry, y1_qry, batch):
        torch.autograd.set_detect_anomaly(True)
        meta_loss = []
        meta_acc = []
        memory_loss_c = []
        f1_task_c = 0
        loss_fn = nn.CrossEntropyLoss()

        global_copy = copy.deepcopy(self.net).cuda()
        global_weights = collections.OrderedDict(global_copy.named_parameters())

        global_copy_imitation = copy.deepcopy(self.imitation_module).cuda()
        global_weights_imitation = collections.OrderedDict(global_copy_imitation.named_parameters())

        self.net = self.net.cuda()
        self.memory_module = self.memory_module.cuda()
        self.imitation_module = self.imitation_module.cuda()
        global last_loss
        global last_acc
        global last_acc_ad
        meta_precision = []
        meta_recall = []
        meta_f1 = []
        for i in range(self.task_num):

            fast_weights_copy = collections.OrderedDict(self.net.named_parameters())
            fast_weights_copy_imitation = collections.OrderedDict(self.imitation_module.named_parameters())

            # inner
            self.memory_module.update_memory(x_spt[i], y1_spt[i], self.memory_read_num)
            for j in range(self.update_step):

                support_logics_c = self.net.functional_forward(x_spt[i], fast_weights_copy)
                # spt in
                l2_regularization = torch.tensor(0.).cuda()
                for param in self.net.parameters():
                    l2_regularization += torch.norm(param, p=2).pow(2)

                support_loss_c = loss_fn(support_logics_c, y1_spt[i]) + self.l2_regularization * l2_regularization / 2
                grads = torch.autograd.grad(support_loss_c,
                                            collections.OrderedDict(self.net.named_parameters()).values())
                # inner update
                fast_weights_copy = collections.OrderedDict(
                    (name, (param.data - self.update_lr * grad.data).requires_grad_(True))
                    for ((name, param), grad) in
                    zip(collections.OrderedDict(self.net.named_parameters()).items(), grads)
                )

            # 记忆模块：读spt
            read_memory = self.memory_module.read_most_similar(x_qry[i], self.memory_read_num)

            for r in range(self.memory_read_num):
                task_r_x = read_memory[r][0]
                task_r_y1 = read_memory[r][1]
                support_logics_c_im = self.imitation_module.functional_forward(task_r_x, fast_weights_copy)

                l2_regularization = torch.tensor(0.).cuda()
                for param in self.imitation_module.parameters():
                    l2_regularization += torch.norm(param, p=2).pow(2)

                support_loss_c_im = loss_fn(support_logics_c_im,
                                            task_r_y1) + self.l2_regularization * l2_regularization / 2
                grads_im = torch.autograd.grad(support_loss_c_im, collections.OrderedDict(
                    self.imitation_module.named_parameters()).values())
                # inner update
                fast_weights_copy_imitation = collections.OrderedDict(
                    (name, (param.data - self.update_lr * grad.data).requires_grad_(True))
                    for ((name, param), grad) in
                    zip(collections.OrderedDict(self.imitation_module.named_parameters()).items(), grads_im)
                )

            # qry
            query_logics = self.net.functional_forward(x_qry[i], fast_weights_copy)
            # imitation qry
            memory_logics = self.imitation_module.functional_forward(x_qry[i], fast_weights_copy_imitation)

            # 调和预测值
            query_and_memory_logics = self.imitation_rate_beta * query_logics.cuda() + \
                                      (1 - self.imitation_rate_beta) * memory_logics.cuda()

            query_predicted = torch.argmax(query_and_memory_logics, dim=1)
            y1 = y1_qry[i]
            query_acc = torch.eq(query_predicted, y1).sum() / len(y1)

            query_loss = loss_fn(query_and_memory_logics, y1)
            memory_loss = loss_fn(memory_logics, y1)

            meta_acc.append(query_acc.data.cpu().numpy())

            meta_loss.append(query_loss)
            memory_loss_c.append(memory_loss)

            f1_task_c += f1_score(y1.cpu(), query_predicted.cpu(), average='weighted')

            # 计算指标
            precision, recall, f1 = self.calculate_metrics(y1, query_predicted)
            meta_precision.append(precision)
            meta_recall.append(recall)
            meta_f1.append(f1)

        # global
        meta_loss = torch.stack(meta_loss).mean()
        meta_loss.requires_grad_(True)
        self.net.reset(global_weights)
        self.meta_op.zero_grad()
        meta_loss.backward(retain_graph=True)
        self.meta_op.step()

        # imitation
        memory_losses = torch.stack(memory_loss_c).mean()
        memory_losses.requires_grad_(True)
        self.imitation_module.reset(global_weights_imitation)
        self.memory_op.zero_grad()
        memory_losses.backward()
        self.memory_op.step()

        meta_acc = np.mean(meta_acc)
        meta_f1_c = f1_task_c / self.task_num
        meta_precision = np.mean(meta_precision)
        meta_recall = np.mean(meta_recall)
        meta_f1 = np.mean(meta_f1)

        return meta_loss, meta_acc, meta_precision, meta_recall, meta_f1, memory_losses


    def test(self, x_spt, y1_spt, x_qry, y1_qry, test_update_step):
        torch.autograd.set_detect_anomaly(True)
        meta_acc = []
        f1_task_c = 0
        loss_fn = nn.CrossEntropyLoss()

        self.net = self.net.cuda()
        global_copy = copy.deepcopy(self.net).cuda()
        global_weights = collections.OrderedDict(global_copy.named_parameters())
        global_copy_imitation = copy.deepcopy(self.imitation_module).cuda()
        global_weights_imitation = collections.OrderedDict(global_copy_imitation.named_parameters())
        self.memory_module = self.memory_module.cuda()
        self.imitation_module = self.imitation_module.cuda()
        global last_loss
        global last_acc
        global last_acc_ad
        meta_precision = []
        meta_recall = []
        meta_f1 = []
        for i in range(30):

            fast_weights_copy = collections.OrderedDict(self.net.named_parameters())
            fast_weights_copy_imitation = collections.OrderedDict(self.imitation_module.named_parameters())

            self.memory_module.update_memory(x_spt[i], y1_spt[i], self.memory_read_num)
            # inner
            for j in range(test_update_step):

                support_logics_c = self.net.functional_forward(x_spt[i], fast_weights_copy)

                l2_regularization = torch.tensor(0.).cuda()
                for param in self.net.parameters():
                    l2_regularization += torch.norm(param, p=2).pow(2)

                support_loss_c = loss_fn(support_logics_c, y1_spt[i]) + self.l2_regularization * l2_regularization / 2
                grads = torch.autograd.grad(support_loss_c,
                                            collections.OrderedDict(self.net.named_parameters()).values())
                # inner update
                fast_weights_copy = collections.OrderedDict(
                    (name, (param.data - self.update_lr * grad.data).requires_grad_(True))
                    for ((name, param), grad) in
                    zip(collections.OrderedDict(self.net.named_parameters()).items(), grads)
                )

            # 记忆模块：读spt
            read_memory = self.memory_module.read_most_similar(x_qry[i], self.memory_read_num)

            for r in range(self.memory_read_num):
                task_r_x = read_memory[r][0]
                task_r_y1 = read_memory[r][1]
                support_logics_c_im = self.imitation_module.functional_forward(task_r_x, fast_weights_copy)

                l2_regularization = torch.tensor(0.).cuda()
                for param in self.imitation_module.parameters():
                    l2_regularization += torch.norm(param, p=2).pow(2)

                support_loss_c_im = loss_fn(support_logics_c_im, task_r_y1) + 0.001 * l2_regularization / 2
                grads_im = torch.autograd.grad(support_loss_c_im, collections.OrderedDict(
                    self.imitation_module.named_parameters()).values())
                # inner update
                fast_weights_copy_imitation = collections.OrderedDict(
                    (name, (param.data - self.update_lr * grad.data).requires_grad_(True))
                    for ((name, param), grad) in
                    zip(collections.OrderedDict(self.imitation_module.named_parameters()).items(), grads_im)
                )

            # qry
            query_logics = self.net.functional_forward(x_qry[i], fast_weights_copy)
            # imitation qry
            memory_logics = self.imitation_module.functional_forward(x_qry[i], fast_weights_copy_imitation)

            # 调和预测值
            query_and_memory_logics = self.imitation_rate_beta * query_logics.cuda() + (
                        1 - self.imitation_rate_beta) * memory_logics.cuda()

            query_predicted = torch.argmax(query_and_memory_logics, dim=1)
            y1 = y1_qry[i]
            query_acc = torch.eq(query_predicted, y1).sum() / len(y1)
            meta_acc.append(query_acc.data.cpu().numpy())
            f1_task_c += f1_score(y1.cpu(), query_predicted.cpu(), average='weighted')

            # 计算指标
            precision, recall, f1 = self.calculate_metrics(y1, query_predicted)
            meta_precision.append(precision)
            meta_recall.append(recall)
            meta_f1.append(f1)

        self.net.reset(global_weights)
        self.imitation_module.reset(global_weights_imitation)
        meta_acc = np.mean(meta_acc)
        meta_f1_c = f1_task_c / self.task_num
        meta_precision = np.mean(meta_precision)
        meta_recall = np.mean(meta_recall)
        meta_f1 = np.mean(meta_f1)

        return meta_acc, meta_precision, meta_recall, meta_f1
    
    def simple_test(self, x_spt, y1_spt, x_qry, y1_qry, test_update_step):
        torch.autograd.set_detect_anomaly(True)
        meta_acc = []
        f1_task_c = 0
        loss_fn = nn.CrossEntropyLoss()

        self.net = self.net.cuda()
        global_copy = copy.deepcopy(self.net).cuda()
        global_weights = collections.OrderedDict(global_copy.named_parameters())
        global_copy_imitation = copy.deepcopy(self.imitation_module).cuda()
        global_weights_imitation = collections.OrderedDict(global_copy_imitation.named_parameters())
        self.memory_module = self.memory_module.cuda()
        self.imitation_module = self.imitation_module.cuda()
        global last_loss
        global last_acc
        global last_acc_ad
        meta_precision = []
        meta_recall = []
        meta_f1 = []
        for i in range(20):

            fast_weights_copy = collections.OrderedDict(self.net.named_parameters())

            # inner
            for j in range(test_update_step):

                support_logics_c = self.net.functional_forward(x_spt[i], fast_weights_copy)

                l2_regularization = torch.tensor(0.).cuda()
                for param in self.net.parameters():
                    l2_regularization += torch.norm(param, p=2).pow(2)

                support_loss_c = loss_fn(support_logics_c, y1_spt[i]) + self.l2_regularization * l2_regularization / 2
                grads = torch.autograd.grad(support_loss_c,
                                            collections.OrderedDict(self.net.named_parameters()).values())
                # inner update
                fast_weights_copy = collections.OrderedDict(
                    (name, (param.data - self.update_lr * grad.data).requires_grad_(True))
                    for ((name, param), grad) in
                    zip(collections.OrderedDict(self.net.named_parameters()).items(), grads)
                )


            # qry
            query_logics = self.net.functional_forward(x_qry[i], fast_weights_copy)


            # 调和预测值
            query_and_memory_logics = query_logics.cuda()

            query_predicted = torch.argmax(query_and_memory_logics, dim=1)
            y1 = y1_qry[i]
            query_acc = torch.eq(query_predicted, y1).sum() / len(y1)
            meta_acc.append(query_acc.data.cpu().numpy())
            f1_task_c += f1_score(y1.cpu(), query_predicted.cpu(), average='weighted')

            # 计算指标
            precision, recall, f1 = self.calculate_metrics(y1, query_predicted)
            meta_precision.append(precision)
            meta_recall.append(recall)
            meta_f1.append(f1)

        self.net.reset(global_weights)
        meta_acc = np.mean(meta_acc)
        meta_precision = np.mean(meta_precision)
        meta_recall = np.mean(meta_recall)
        meta_f1 = np.mean(meta_f1)

        return meta_acc, meta_precision, meta_recall, meta_f1
    
    def forward_kd(self, x_spt, y1_spt, x_qry, y1_qry):
        """知识蒸馏的前向传播"""
        torch.autograd.set_detect_anomaly(True)
        self.net = self.net.cuda()
        
        # 确保网络处于训练模式
        self.net.train()
        
        # 获取一个批次的输出
        fast_weights_copy = collections.OrderedDict(self.net.named_parameters())
        query_logics = self.net.functional_forward(x_qry[0], fast_weights_copy)
        
        return query_logics

    

def initialize_metrics_lists():
    """
    初始化用于保存损失值和评估指标的列表。
    """
    return [], [], [], [], [], [], [], [], [], []


losses, accuracies_c, accuracies_ad, f1_scores_c, f1_scores_ad, \
accuracies_c_test, accuracies_ad_test, f1_scores_c_test, \
f1_scores_ad_test, memory_losses_list = initialize_metrics_lists()


def client_train(model, num_batch, trainloader, id=1, generator=None):
    # 创建 TensorBoard writer
    # 确保模型处于训练模式
    model.train()
    model.net.train()
    model.imitation_module.train()
    current_time = time.strftime("%Y%m%d-%H%M", time.localtime())
    log_dir = os.path.join('./tensorboard', f'client_{id}_{current_time}')
    writer = SummaryWriter(log_dir=log_dir)
    total_loss = 0
    total_acc = 0
    total_precision = 0
    total_recall = 0
    total_f1 = 0
    
    for i in range(num_batch):
        # 训练集
        model.memory_module.x_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way, model.sequence_size,
             model.feature_size), device='cuda')
        model.memory_module.y_memory = torch.zeros((model.memory_size, model.k_shot_spt * model.n_way),
                                                   dtype=torch.int64,
                                                   device='cuda')
        
        # 获取真实数据，传入client_id
        x_spt_real, y_spt, x_qry, y_qry = trainloader.batch_task_sample(model.task_num, id)
        x_spt_real = torch.as_tensor(x_spt_real).cuda()
        
        # 如果有生成器，生成假数据
        if generator is not None:
            # 获取真实数据的维度
            batch_size = x_spt_real.shape[0]  # 通常是6
            seq_len = x_spt_real.shape[1]     # 通常是20
            time_steps = x_spt_real.shape[2]  # 通常是10
            feature_dim = x_spt_real.shape[3] # 通常是256
            
            # 生成与真实数据等量的假数据
            z = torch.randn(batch_size * seq_len * 2 // 5, 100).cuda()  # 80%比例
            x_spt_fake = generator(z)
            x_spt_fake = x_spt_fake.view(batch_size, seq_len * 2 // 5, time_steps, feature_dim)
            
            # 将真实数据和假数据按1:4比例合并   !!!!!!!!!!!!!!!!   2:3?
            x_spt = torch.cat([x_spt_real[:, :seq_len * 3// 5], x_spt_fake], dim=1)
        else:
            x_spt = x_spt_real
        
        # 转换为CUDA张量
        y_spt = torch.as_tensor(y_spt).cuda()
        x_qry = torch.as_tensor(x_qry).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()

        meta_loss, meta_acc_c, meta_precision, meta_recall, meta_f1, memory_loss = model.forward(
            x_spt, y_spt, x_qry, y_qry, i)
        
        # 记录训练指标到 TensorBoard
        writer.add_scalar('Train/Loss', meta_loss.item(), i)
        writer.add_scalar('Train/Accuracy', meta_acc_c * 100, i)
        writer.add_scalar('Train/Precision', meta_precision * 100, i)
        writer.add_scalar('Train/Recall', meta_recall * 100, i)
        writer.add_scalar('Train/F1_Score', meta_f1 * 100, i)
        writer.add_scalar('Train/Memory_Loss', memory_loss.item(), i)
        
        logging.info(
            'Train Batch [{}/{}], Loss: {:.4f}, Acc: {:.2f}%, P: {:.2f}%, R: {:.2f}%, F1: {:.2f}%'.format(
                i + 1, num_batch, meta_loss, meta_acc_c * 100, 
                meta_precision * 100, meta_recall * 100, meta_f1 * 100)
        )
        
        total_loss += meta_loss.item()
        total_acc += meta_acc_c
        total_precision += meta_precision
        total_recall += meta_recall
        total_f1 += meta_f1
    
    # 计算平均值
    avg_loss = total_loss / num_batch
    avg_acc = total_acc / num_batch
    avg_precision = total_precision / num_batch
    avg_recall = total_recall / num_batch
    avg_f1 = total_f1 / num_batch
    
    # 在训练结束后关闭 writer
    writer.close()
    return model, avg_loss, avg_acc, avg_precision, avg_recall, avg_f1


def client_test(model, test_num_batch, testloader, id=1, test_update_step=5):
    # 创建 TensorBoard writer
    current_time = time.strftime("%Y%m%d-%H%M", time.localtime())
    log_dir = os.path.join('./tensorboard', f'client_{id}_test_{current_time}')
    writer = SummaryWriter(log_dir=log_dir)

    total_precision = 0
    total_recall = 0
    total_f1 = 0

    for i in range(test_num_batch):
        # 测试
        # 记忆模块记忆清零
        model.memory_module.x_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way, model.sequence_size,
             model.feature_size), device='cuda')
        model.memory_module.y_memory = torch.zeros((model.memory_size, model.k_shot_spt * model.n_way),
                                                    dtype=torch.int64,
                                                    device='cuda')
        # 传入client_id
        x_spt, y_spt, x_qry, y_qry = testloader.batch_task_sample(20, id)

        x_spt = torch.as_tensor(x_spt).cuda()
        y_spt = torch.as_tensor(y_spt).cuda()
        x_qry = torch.as_tensor(x_qry).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()

        meta_acc, meta_precision, meta_recall, meta_f1 = model.simple_test(x_spt, y_spt, x_qry, y_qry, test_update_step)
        
        # 记录测试指标到 TensorBoard
        writer.add_scalar('Test/Precision', meta_precision * 100, i)
        writer.add_scalar('Test/Recall', meta_recall * 100, i)
        writer.add_scalar('Test/F1_Score', meta_f1 * 100, i)

        
        logging.info(
            'Test Batch [{}/{}], Acc: {:.2f}%, P: {:.2f}%, R: {:.2f}%, F1: {:.2f}%'.format(
                i + 1, test_num_batch, meta_acc * 100,
                meta_precision * 100, meta_recall * 100, meta_f1 * 100)
        )
        
        total_precision += meta_precision
        total_recall += meta_recall
        total_f1 += meta_f1
    
    # 计算平均值
    avg_precision = total_precision / test_num_batch
    avg_recall = total_recall / test_num_batch
    avg_f1 = total_f1 / test_num_batch
    
    # 在测试结束后关闭 writer
    writer.close()
    return meta_acc, avg_precision, avg_recall, avg_f1

def client_test_kd(model, test_num_batch, testloader, id=1, test_update_step=5):
    # 创建 TensorBoard writer
    current_time = time.strftime("%Y%m%d-%H%M", time.localtime())
    log_dir = os.path.join('./tensorboard', f'client_{id}_test_{current_time}')
    writer = SummaryWriter(log_dir=log_dir)

    total_precision = 0
    total_recall = 0
    total_f1 = 0

    for i in range(test_num_batch):
        # 测试
        # 记忆模块记忆清零
        model.memory_module.x_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way, model.sequence_size,
             model.feature_size), device='cuda')
        model.memory_module.y_memory = torch.zeros((model.memory_size, model.k_shot_spt * model.n_way),
                                                    dtype=torch.int64,
                                                    device='cuda')
        x_spt, y_spt, x_qry, y_qry = testloader.batch_task_sample(30,id)

        x_spt = torch.as_tensor(x_spt).cuda()
        y_spt = torch.as_tensor(y_spt).cuda()
        x_qry = torch.as_tensor(x_qry).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()
            # 获取真实数据的维度
        # x_spt_real = x_spt
        # batch_size = x_spt_real.shape[0]  # 通常是6
        # seq_len = x_spt_real.shape[1]     # 通常是20
        # time_steps = x_spt_real.shape[2]  # 通常是10
        # feature_dim = x_spt_real.shape[3] # 通常是256
        
        # # 生成与真实数据等量的假数据
        # z = torch.randn(batch_size * seq_len * 1 // 5, 100).cuda()  # 80%比例
        # gan = gan_model_init()
        # x_spt_fake = gan.generator(z)
        # x_spt_fake = x_spt_fake.view(batch_size, seq_len * 1 // 5, time_steps, feature_dim)


        # # 将真实数据和假数据按1:4比例合并   
        # x_spt = torch.cat([x_spt_real[:, :seq_len* 4 // 5], x_spt_fake], dim=1)

        meta_acc, meta_precision, meta_recall, meta_f1 = model.test(x_spt, y_spt, x_qry, y_qry, test_update_step)
        
        # 记录测试指标到 TensorBoard
        writer.add_scalar('Test/Precision', meta_precision * 100, i)
        writer.add_scalar('Test/Recall', meta_recall * 100, i)
        writer.add_scalar('Test/F1_Score', meta_f1 * 100, i)

        
        logging.info(
            'Test Batch [{}/{}], Acc: {:.2f}%, P: {:.2f}%, R: {:.2f}%, F1: {:.2f}%'.format(
                i + 1, test_num_batch, meta_acc * 100,
                meta_precision * 100, meta_recall * 100, meta_f1 * 100)
        )
        
        total_precision += meta_precision
        total_recall += meta_recall
        total_f1 += meta_f1
    
    # 计算平均值
    avg_precision = total_precision / test_num_batch
    avg_recall = total_recall / test_num_batch
    avg_f1 = total_f1 / test_num_batch
    
    # 在测试结束后关闭 writer
    writer.close()
    return meta_acc, avg_precision, avg_recall, avg_f1

def gru_model_init():
    args = get_args()
    model = Meta(args)
    logging.info('Training with the following parameters:{}'.format(args))
    return model

def gan_model_init():
    client_gan = gan.GAN()
    return client_gan

def knowledge_distillation_train(teacher_models, student_model, trainloader, generator, temperature=5.0, epochs=10):
    """
    知识蒸馏训练
    Args:
        teacher_models: 教师模型列表
        student_model: 学生模型
        trainloader: 训练数据加载器
        generator: GAN生成器
        temperature: 知识蒸馏温度参数，默认2.0
        epochs: 知识蒸馏训练轮数，默认10轮
    """
    optimizer = torch.optim.Adam(student_model.parameters())
    total_loss = 0
    criterion = nn.KLDivLoss(reduction='batchmean')
    
    # 确保教师模型处于评估模式
    for teacher in teacher_models:
        teacher.eval()
    
    # 确保学生模型处于训练模式
    student_model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0
        
        # 获取训练数据
        x_spt, y_spt, x_qry, y_qry = trainloader.batch_task_sample(10,0)  # 每次只取一个批次
        
        # 将数据移动到GPU
        x_spt = torch.as_tensor(x_spt).cuda()
        y_spt = torch.as_tensor(y_spt).cuda()
        x_qry = torch.as_tensor(x_qry).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()
        
        # 获取教师模型的输出
        teacher_outputs = []
        with torch.no_grad():
            for teacher in teacher_models:
                teacher.eval()  # 确保教师模型在评估模式
                teacher_logits = teacher.forward_kd(x_spt, y_spt, x_qry, y_qry)
                teacher_soft = F.softmax(teacher_logits / temperature, dim=1)
                teacher_outputs.append(teacher_soft.detach())
        
        # 计算教师模型的平均软标签
        avg_soft_labels = torch.mean(torch.stack(teacher_outputs), dim=0)
        
        # 获取学生模型的输出
        student_model.train()  # 确保学生模型在训练模式
        student_logits = student_model.forward_kd(x_spt, y_spt, x_qry, y_qry)
        student_soft = F.log_softmax(student_logits / temperature, dim=1)
        
        # 计算知识蒸馏损失
        distillation_loss = criterion(student_soft, avg_soft_labels.detach()) * (temperature ** 2)
        
        # 反向传播和优化
        optimizer.zero_grad()
        distillation_loss.backward()
        optimizer.step()
        
        epoch_loss = distillation_loss.item()
        total_loss += epoch_loss
        
        if (epoch + 1) % 10 == 0:
            logging.info(f'Distillation Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}')
    
    avg_loss = total_loss / epochs
    return student_model, avg_loss

def client_train_noGAN(model, num_batch, trainloader, id=1, generator=None):
    # 创建 TensorBoard writer
    current_time = time.strftime("%Y%m%d-%H%M", time.localtime())
    log_dir = os.path.join('./tensorboard', f'client_{id}_{current_time}')
    writer = SummaryWriter(log_dir=log_dir)
    total_loss = 0
    total_acc = 0
    total_precision = 0
    total_recall = 0
    total_f1 = 0
    for i in range(num_batch):
        # 训练集
        model.memory_module.x_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way, model.sequence_size,
             model.feature_size), device='cuda')
        model.memory_module.y_memory = torch.zeros((model.memory_size, model.k_shot_spt * model.n_way),
                                                   dtype=torch.int64,
                                                   device='cuda')
        # 训练集
        x_spt, y_spt, x_qry, y_qry = trainloader.batch_task_sample(model.task_num, id)

        x_spt = torch.as_tensor(x_spt).cuda()
        y_spt = torch.as_tensor(y_spt).cuda()
        x_qry = torch.as_tensor(x_qry).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()

        x_spt_real = x_spt
        batch_size = x_spt_real.shape[0]  # 通常是6
        seq_len = x_spt_real.shape[1]     # 通常是20
        time_steps = x_spt_real.shape[2]  # 通常是10
        feature_dim = x_spt_real.shape[3] # 通常是256
        
        # 生成与真实数据等量的假数据
        z = torch.randn(batch_size * seq_len * 2 // 5, 100).cuda()  # 60%比例
        gan = gan_model_init()
        x_spt_fake = gan.generator(z)
        x_spt_fake = x_spt_fake.view(batch_size, seq_len * 2 // 5, time_steps, feature_dim)

        # 将真实数据和假数据按1:4比例合并
        x_spt = torch.cat([x_spt_real[:, :seq_len* 3 // 5], x_spt_fake], dim=1)

        meta_loss, meta_acc_c, meta_precision, meta_recall, meta_f1, memory_loss = model.forward(x_spt, y_spt, x_qry, y_qry, i)
        
        # 记录训练指标到 TensorBoard
        writer.add_scalar('Train/Loss', meta_loss.item(), i)
        writer.add_scalar('Train/Accuracy', meta_acc_c * 100, i)
        writer.add_scalar('Train/Precision', meta_precision * 100, i)
        writer.add_scalar('Train/Recall', meta_recall * 100, i)
        writer.add_scalar('Train/F1_Score', meta_f1 * 100, i)
        writer.add_scalar('Train/Memory_Loss', memory_loss.item(), i)
        
        logging.info(
            'Train Batch [{}/{}], Loss: {:.4f}, Acc: {:.2f}%, P: {:.2f}%, R: {:.2f}%, F1: {:.2f}%'.format(
                i + 1, num_batch, meta_loss, meta_acc_c * 100, 
                meta_precision * 100, meta_recall * 100, meta_f1 * 100)
        )
        
        total_loss += meta_loss.item()
        total_acc += meta_acc_c
        total_precision += meta_precision
        total_recall += meta_recall
        total_f1 += meta_f1
    
    # 计算平均损失和准确率
    avg_loss = total_loss / num_batch
    avg_acc = total_acc / num_batch
    
    # 计算平均值
    avg_precision = total_precision / num_batch
    avg_recall = total_recall / num_batch
    avg_f1 = total_f1 / num_batch
    
    # 在训练结束后关闭 writer
    writer.close()
    return model, avg_loss, avg_acc, avg_precision, avg_recall, avg_f1


def client_train_shadow(model, num_batch, trainloader, id=1, generator=None):
    # 创建 TensorBoard writer
    current_time = time.strftime("%Y%m%d-%H%M", time.localtime())
    log_dir = os.path.join('./tensorboard', f'client_{id}_{current_time}')
    writer = SummaryWriter(log_dir=log_dir)
    total_loss = 0
    total_acc = 0
    total_precision = 0
    total_recall = 0
    total_f1 = 0
    
    for i in range(num_batch):
        # 训练集
        model.memory_module.x_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way, model.sequence_size,
             model.feature_size), device='cuda')
        model.memory_module.y_memory = torch.zeros((model.memory_size, model.k_shot_spt * model.n_way),
                                                   dtype=torch.int64,
                                                   device='cuda')
        # 训练集
        x_spt, y_spt, _, y_qry = trainloader.batch_task_sample(model.task_num, id)

        x_spt = torch.as_tensor(x_spt).cuda()
        y_spt = torch.as_tensor(y_spt).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()

        # 获取数据维度
        batch_size = x_spt.shape[0]  # 通常是6
        seq_len = x_spt.shape[1]     # 通常是20
        time_steps = x_spt.shape[2]  # 通常是10
        feature_dim = x_spt.shape[3] # 通常是256

        # 为x_qry生成完全随机的噪声数据
        x_qry = torch.randn(batch_size, seq_len, time_steps, feature_dim).cuda()
        # 可以适当调整噪声的均值和标准差，使其更接近真实数据的分布
        
        # 处理支持集数据
        x_spt_real = x_spt
        # 生成与真实数据等量的假数据
        z = torch.randn(batch_size * seq_len * 2 // 5, 100).cuda()  # 80%比例
        gan = gan_model_init()
        x_spt_fake = gan.generator(z)
        x_spt_fake = x_spt_fake.view(batch_size, seq_len * 2 // 5, time_steps, feature_dim)

        # 将真实数据和假数据按1:4比例合并
        x_spt = torch.cat([x_spt_real[:, :seq_len* 3 // 5], x_spt_fake], dim=1)

        meta_loss, meta_acc_c, meta_precision, meta_recall, meta_f1, memory_loss = model.forward(
            x_spt, y_spt, x_qry, y_qry, i)
        
        # 记录训练指标到 TensorBoard
        writer.add_scalar('Train/Loss', meta_loss.item(), i)
        writer.add_scalar('Train/Accuracy', meta_acc_c * 100, i)
        writer.add_scalar('Train/Precision', meta_precision * 100, i)
        writer.add_scalar('Train/Recall', meta_recall * 100, i)
        writer.add_scalar('Train/F1_Score', meta_f1 * 100, i)
        writer.add_scalar('Train/Memory_Loss', memory_loss.item(), i)
        
        logging.info(
            'Train Batch [{}/{}], Loss: {:.4f}, Acc: {:.2f}%, P: {:.2f}%, R: {:.2f}%, F1: {:.2f}%'.format(
                i + 1, num_batch, meta_loss, meta_acc_c * 100, 
                meta_precision * 100, meta_recall * 100, meta_f1 * 100)
        )
        
        total_loss += meta_loss.item()
        total_acc += meta_acc_c
        total_precision += meta_precision
        total_recall += meta_recall
        total_f1 += meta_f1
    
    # 计算平均值
    avg_loss = total_loss / num_batch
    avg_acc = total_acc / num_batch
    avg_precision = total_precision / num_batch
    avg_recall = total_recall / num_batch
    avg_f1 = total_f1 / num_batch
    
    # 在训练结束后关闭 writer
    writer.close()
    return model, avg_loss, avg_acc, avg_precision, avg_recall, avg_f1


def client_train_prox(model, num_batch, trainloader, global_model=None, mu=0.01, client_id=1):
    """
    FedProx的客户端训练函数
    Args:
        model: 本地模型
        num_batch: 训练批次数
        trainloader: 训练数据加载器
        global_model: 全局模型参数
        mu: proximal term系数
        client_id: 客户端ID
    """
    # 创建 TensorBoard writer
    current_time = time.strftime("%Y%m%d-%H%M", time.localtime())
    log_dir = os.path.join('./tensorboard', f'client_{client_id}_{current_time}')
    writer = SummaryWriter(log_dir=log_dir)
    
    total_loss = 0
    total_acc = 0
    total_precision = 0
    total_recall = 0
    total_f1 = 0
    
    # 如果提供了全局模型，创建一个副本用于计算proximal term
    if global_model is not None:
        global_model_copy = copy.deepcopy(model)
        global_model_copy.load_state_dict(global_model)
        global_model_copy = global_model_copy.cuda()

    for i in range(num_batch):
        # 重置记忆模块
        model.memory_module.x_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way, model.sequence_size,
             model.feature_size), device='cuda')
        model.memory_module.y_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way),
            dtype=torch.int64, device='cuda')

        # 获取训练数据
        x_spt, y_spt, x_qry, y_qry = trainloader.batch_task_sample(model.task_num, client_id)

        # 转移数据到GPU
        x_spt = torch.as_tensor(x_spt).cuda()
        y_spt = torch.as_tensor(y_spt).cuda()
        x_qry = torch.as_tensor(x_qry).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()
        x_spt_real = x_spt
        batch_size = x_spt_real.shape[0]  # 通常是6
        seq_len = x_spt_real.shape[1]     # 通常是20
        time_steps = x_spt_real.shape[2]  # 通常是10
        feature_dim = x_spt_real.shape[3] # 通常是256
        
        # 生成与真实数据等量的假数据
        z = torch.randn(batch_size * seq_len * 1 // 5, 100).cuda()  # 80%比例
        gan = gan_model_init()
        x_spt_fake = gan.generator(z)
        x_spt_fake = x_spt_fake.view(batch_size, seq_len * 1 // 5, time_steps, feature_dim)

        # 将真实数据和假数据按1:4比例合并
        x_spt = torch.cat([x_spt_real[:, :seq_len* 4 // 5], x_spt_fake], dim=1)
        # 前向传播和计算损失
        meta_loss, meta_acc_c, meta_precision, meta_recall, meta_f1, memory_loss = model.forward(
            x_spt, y_spt, x_qry, y_qry, i)

        # 添加FedProx的proximal term
        if global_model is not None:
            proximal_term = 0.0
            for w, w_t in zip(model.parameters(), global_model_copy.parameters()):
                proximal_term += (w - w_t).norm(2)
            meta_loss += (mu / 2) * proximal_term

        # 记录训练指标到 TensorBoard
        writer.add_scalar('Train/Loss', meta_loss.item(), i)
        writer.add_scalar('Train/Accuracy', meta_acc_c * 100, i)
        writer.add_scalar('Train/Precision', meta_precision * 100, i)
        writer.add_scalar('Train/Recall', meta_recall * 100, i)
        writer.add_scalar('Train/F1_Score', meta_f1 * 100, i)
        writer.add_scalar('Train/Memory_Loss', memory_loss.item(), i)
        
        if global_model is not None:
            writer.add_scalar('Train/Proximal_Term', proximal_term.item(), i)

        logging.info(
            'Train Batch [{}/{}], Loss: {:.4f}, Acc: {:.2f}%, P: {:.2f}%, R: {:.2f}%, F1: {:.2f}%'.format(
                i + 1, num_batch, meta_loss, meta_acc_c * 100,
                meta_precision * 100, meta_recall * 100, meta_f1 * 100)
        )

        total_loss += meta_loss.item()
        total_acc += meta_acc_c
        total_precision += meta_precision
        total_recall += meta_recall
        total_f1 += meta_f1

    # 计算平均值
    avg_loss = total_loss / num_batch
    avg_acc = total_acc / num_batch
    avg_precision = total_precision / num_batch
    avg_recall = total_recall / num_batch
    avg_f1 = total_f1 / num_batch

    # 关闭 TensorBoard writer
    writer.close()

    return model, avg_loss, avg_acc, avg_precision, avg_recall, avg_f1 

def client_train_fedper(model, num_batch, trainloader, client_id=1):
    """
    FedPer的客户端训练函数
    Args:
        model: 本地模型
        num_batch: 训练批次数
        trainloader: 训练数据加载器
        client_id: 客户端ID
    """
    # 创建 TensorBoard writer
    current_time = time.strftime("%Y%m%d-%H%M", time.localtime())
    log_dir = os.path.join('./tensorboard', f'client_{client_id}_{current_time}')
    writer = SummaryWriter(log_dir=log_dir)
    
    total_loss = 0
    total_acc = 0
    total_precision = 0
    total_recall = 0
    total_f1 = 0

    for i in range(num_batch):
        # 重置记忆模块
        model.memory_module.x_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way, model.sequence_size,
             model.feature_size), device='cuda')
        model.memory_module.y_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way),
            dtype=torch.int64, device='cuda')

        # 获取训练数据
        x_spt, y_spt, x_qry, y_qry = trainloader.batch_task_sample(model.task_num, client_id)

        # 转移数据到GPU
        x_spt = torch.as_tensor(x_spt).cuda()
        y_spt = torch.as_tensor(y_spt).cuda()
        x_qry = torch.as_tensor(x_qry).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()
        x_spt_real = x_spt
        batch_size = x_spt_real.shape[0]  # 通常是6
        seq_len = x_spt_real.shape[1]     # 通常是20
        time_steps = x_spt_real.shape[2]  # 通常是10
        feature_dim = x_spt_real.shape[3] # 通常是256
        
        # 生成与真实数据等量的假数据
        z = torch.randn(batch_size * seq_len * 1 // 5, 100).cuda()  # 80%比例
        gan = gan_model_init()
        x_spt_fake = gan.generator(z)
        x_spt_fake = x_spt_fake.view(batch_size, seq_len * 1 // 5, time_steps, feature_dim)

        # 将真实数据和假数据按1:4比例合并
        x_spt = torch.cat([x_spt_real[:, :seq_len* 4 // 5], x_spt_fake], dim=1)
        # 前向传播和计算损失
        meta_loss, meta_acc_c, meta_precision, meta_recall, meta_f1, memory_loss = model.forward(
            x_spt, y_spt, x_qry, y_qry, i)

        # 记录训练指标到 TensorBoard
        writer.add_scalar('Train/Loss', meta_loss.item(), i)
        writer.add_scalar('Train/Accuracy', meta_acc_c * 100, i)
        writer.add_scalar('Train/Precision', meta_precision * 100, i)
        writer.add_scalar('Train/Recall', meta_recall * 100, i)
        writer.add_scalar('Train/F1_Score', meta_f1 * 100, i)
        writer.add_scalar('Train/Memory_Loss', memory_loss.item(), i)

        logging.info(
            'Train Batch [{}/{}], Loss: {:.4f}, Acc: {:.2f}%, P: {:.2f}%, R: {:.2f}%, F1: {:.2f}%'.format(
                i + 1, num_batch, meta_loss, meta_acc_c * 100,
                meta_precision * 100, meta_recall * 100, meta_f1 * 100)
        )

        total_loss += meta_loss.item()
        total_acc += meta_acc_c
        total_precision += meta_precision
        total_recall += meta_recall
        total_f1 += meta_f1

    # 计算平均值
    avg_loss = total_loss / num_batch
    avg_acc = total_acc / num_batch
    avg_precision = total_precision / num_batch
    avg_recall = total_recall / num_batch
    avg_f1 = total_f1 / num_batch

    # 关闭 TensorBoard writer
    writer.close()

    return model, avg_loss, avg_acc, avg_precision, avg_recall, avg_f1 