# -*- coding: utf-8 -*-
import argparse
import collections
import copy
import datetime
import logging
import os
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from sklearn.metrics import f1_score, roc_curve, auc
from torch import optim

from memory_pro import MemoryModule
from model_latest import GRUNet, ImitationNet
from sample import TaskSampler
import sys

sys.path.append('..')
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
pd.set_option('display.max_columns', 1000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1000)
# os.environ["CUDA_VISIBLE_DEVICE"] = '1/'


current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
data = '{}'.format(current_time)
logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
                    level=logging.INFO,
                    filename='result_7/log/im_{}.log'.format(data),
                    filemode='a')
model_name = 'result_7/model_para/im_{}.pt'.format(data)
# 图片
filename = 'result_7/photo/plot_im_{}.png'.format(current_time)


def get_args():
    parser = argparse.ArgumentParser(description='Meta-Learning Args')

    parser.add_argument('--update_lr', type=float, default=0.01)
    parser.add_argument('--meta_lr', type=float, default=0.0001)
    parser.add_argument('--task_num', type=int, default=6)
    parser.add_argument('--update_step', type=int, default=2)
    parser.add_argument('--update_step_test', type=int, default=45)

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
    parser.add_argument('--memory_read_num', type=int, default=1)

    parser.add_argument('--attenuation_factor', type=float, default=0.99)
    parser.add_argument('--imitation_rate_beta', type=float, default=0.7)

    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--l2_regularization', type=float, default=0.001)
    args = parser.parse_args()
    return args


last_loss = 10
last_acc = 0
last_acc_ad = 0

TP_totall = 0
FP_totall = 0
TN_totall = 0
FN_totall = 0


class Meta(nn.Module):
    def __init__(self, args):

        super(Meta, self).__init__()

        self.update_lr = args.update_lr
        self.meta_lr = args.meta_lr
        self.task_num = args.task_num
        self.update_step = args.update_step
        self.update_step_test = args.update_step_test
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
        self.memory_module = MemoryModule(self.memory_size, self.k_shot_spt*self.n_way, self.sequence_size,
                                          self.feature_size)
        self.imitation_module = ImitationNet(self.input_size, self.hidden_size, 1, self.output_size)

        self.meta_op = optim.AdamW(self.net.parameters(), lr=self.meta_lr, weight_decay=self.weight_decay)
        self.memory_op = optim.AdamW(self.imitation_module.parameters(), lr=self.meta_lr,
                                     weight_decay=self.weight_decay)

    def forward(self, x_spt, y_spt, x_qry, y_qry, batch):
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
        for i in range(self.task_num):

            fast_weights_copy = collections.OrderedDict(self.net.named_parameters())
            fast_weights_copy_imitation = collections.OrderedDict(self.imitation_module.named_parameters())

            # inner
            self.memory_module.update_memory(x_spt[i], y_spt[i], self.memory_read_num)

            for j in range(self.update_step):

                support_logics_c = self.net.functional_forward(x_spt[i], fast_weights_copy)
                # spt in
                l2_regularization = torch.tensor(0.).cuda()
                for param in self.net.parameters():
                    l2_regularization += torch.norm(param, p=2).pow(2)

                support_loss_c = loss_fn(support_logics_c, y_spt[i]) + self.l2_regularization * l2_regularization / 2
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
                task_r_y = read_memory[r][1]
                support_logics_c_im = self.imitation_module.functional_forward(task_r_x, fast_weights_copy)

                l2_regularization = torch.tensor(0.).cuda()
                for param in self.imitation_module.parameters():
                    l2_regularization += torch.norm(param, p=2).pow(2)

                support_loss_c_im = loss_fn(support_logics_c_im,
                                            task_r_y) + self.l2_regularization * l2_regularization / 2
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
            y = y_qry[i]
            query_acc = torch.eq(query_predicted, y).sum() / len(y)

            query_loss = loss_fn(query_and_memory_logics, y)
            memory_loss = loss_fn(memory_logics, y)

            meta_acc.append(query_acc.data.cpu().numpy())

            meta_loss.append(query_loss)
            memory_loss_c.append(memory_loss)

            f1_task_c += f1_score(y.cpu(), query_predicted.cpu(), average='weighted')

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

        return meta_loss, meta_acc, meta_f1_c, memory_losses

    def test(self, x_spt, y_spt, x_qry, y_qry):
        torch.autograd.set_detect_anomaly(True)
        P_acc = []
        R_acc = []
        F1_acc = []
        FNR_ = []
        FPR_ = []
        TNR_ = []
        TPR_ = []
        loss_fn = nn.CrossEntropyLoss()

        self.net = self.net.cuda()
        global_copy = copy.deepcopy(self.net).cuda()
        global_weights = collections.OrderedDict(global_copy.named_parameters())
        global_copy_imitation = copy.deepcopy(self.imitation_module).cuda()
        global_weights_imitation = collections.OrderedDict(global_copy_imitation.named_parameters())
        self.memory_module = self.memory_module.cuda()
        self.imitation_module = self.imitation_module.cuda()
        global last_loss, TP_totall, TN_totall, FP_totall, FN_totall
        global last_acc
        global last_acc_ad
        # 创建一个图表用于存储所有ROC曲线
        plt.figure(figsize=(8, 6))

        # 存储所有测试的fpr和tpr值
        all_fprs = []
        all_tprs = []
        all_aucs = []

        for i in range(10):

            fast_weights_copy = collections.OrderedDict(self.net.named_parameters())
            fast_weights_copy_imitation = collections.OrderedDict(self.imitation_module.named_parameters())

            self.memory_module.update_memory(x_spt[i], y_spt[i], self.memory_read_num)
            # inner
            for j in range(self.update_step_test):

                support_logics_c = self.net.functional_forward(x_spt[i], fast_weights_copy)

                l2_regularization = torch.tensor(0.).cuda()
                for param in self.net.parameters():
                    l2_regularization += torch.norm(param, p=2).pow(2)

                support_loss_c = loss_fn(support_logics_c, y_spt[i]) + self.l2_regularization * l2_regularization / 2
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
                task_r_y = read_memory[r][1]
                support_logics_c_im = self.imitation_module.functional_forward(task_r_x, fast_weights_copy)

                l2_regularization = torch.tensor(0.).cuda()
                for param in self.imitation_module.parameters():
                    l2_regularization += torch.norm(param, p=2).pow(2)

                support_loss_c_im = loss_fn(support_logics_c_im,
                                            task_r_y) + self.l2_regularization * l2_regularization / 2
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
            y = y_qry[i]
            # 计算FP, TP, FN, TN
            TP = ((query_predicted == 1) & (y == 1)).sum().item()
            TN = ((query_predicted == 0) & (y == 0)).sum().item()
            FP = ((query_predicted == 1) & (y == 0)).sum().item()
            FN = ((query_predicted == 0) & (y == 1)).sum().item()

            TP_totall = TP_totall + TP
            TN_totall = TN_totall + TN
            FP_totall = FP_totall + FP
            FN_totall = FN_totall + FN
            # 计算P, R, F1
            P = 100 * TP / (TP + FP) if (TP + FP) > 0 else 0
            R = 100 * TP / (TP + FN) if (TP + FN) > 0 else 0
            F1 = 2 * P * R / (P + R) if (P + R) > 0 else 0
            FPR = FP / (FP + TN)
            FNR = FN / (TP + FN)
            TNR = TN / (TN + FP)
            TPR = TP / (TP + FN)
            
            P_acc.append(P)
            R_acc.append(R)
            F1_acc.append(F1)

            FPR_.append(FPR)
            FNR_.append(FNR)
            TNR_.append(TNR)
            TPR_.append(TPR)

            probabilities = torch.softmax(query_and_memory_logics, dim=1)[:, 1].cpu().detach().numpy()
            y_true = y.cpu().numpy()
            # print(probabilities)
            # print(y_true)
            fpr, tpr, thresholds = roc_curve(y_true, probabilities)
            roc_auc = auc(fpr, tpr)

            # 存储当前测试的结果
            all_fprs.append(fpr)
            all_tprs.append(tpr)
            all_aucs.append(roc_auc)

        # # 计算平均ROC曲线
        # # 首先，创建一个统一的x轴（FPR值）
        # mean_fpr = np.linspace(0, 1, 100)
        # # 对每个FPR值，计算对应的平均TPR值
        # tprs = []
        # for fpr, tpr in zip(all_fprs, all_tprs):
        #     tprs.append(np.interp(mean_fpr, fpr, tpr))
        #
        # mean_tpr = np.mean(tprs, axis=0)
        # mean_auc = np.mean(all_aucs)
        # std_auc = np.std(all_aucs)
        #
        # # 绘制平均ROC曲线
        # plt.plot(mean_fpr, mean_tpr, color='darkorange', lw=2,
        #          label=f'平均 ROC (AUC = {mean_auc:.2f} ± {std_auc:.2f})')
        #
        # # 添加对角线
        # plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
        #
        # # 设置图表属性
        # plt.xlim([0.0, 1.0])
        # plt.ylim([0.0, 1.05])
        # plt.xlabel('假阳性率 (FPR)')
        # plt.ylabel('真阳性率 (TPR)')
        # plt.title('接收者操作特征曲线 (ROC)')
        # plt.legend(loc="lower right")
        #
        # # 添加置信区间（可选）
        # tprs_upper = np.percentile(tprs, 97.5, axis=0)
        # tprs_lower = np.percentile(tprs, 2.5, axis=0)
        # plt.fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey', alpha=0.2,
        #                  label=f'95% 置信区间')
        #
        # plt.grid(True, alpha=0.3)
        # plt.show()

        self.net.reset(global_weights)
        self.imitation_module.reset(global_weights_imitation)

        return np.mean(P_acc), np.mean(R_acc), np.mean(F1_acc), np.mean(FPR_), np.mean(FNR_), np.mean(TNR_), np.mean(TPR_)


def initialize_metrics_lists():
    """
    初始化用于保存损失值和评估指标的列表。
    """
    return [], [], [], [], [], [], [], [], [], [], [], [], [], [], []


losses, accuracies_c, accuracies_ad, f1_scores_c, f1_scores_ad, \
p_test, accuracies_ad_test, f1_test, \
f1_scores_ad_test, memory_losses_list, r_test, fnr_test, fpr_test, tnr_test, tpr_test = initialize_metrics_lists()


def meta_learning(num_batch, test_num_batch):
    args = get_args()
    model = Meta(args)
    logging.info('Training with the following parameters:{}'.format(args))
    fig, axes = plt.subplots(1, 4, figsize=(35, 4))
    trainTaskSample = TaskSampler(n_way=model.n_way, k_shot_spt=model.k_shot_spt, k_shot_qry=model.k_shot_qry,
                                  type=0)
    # 训练
    logging.info('begin training ---')
    last_loss = 5
    last_acc = 0
    last_f1 = 0
    for i in range(num_batch):
        model.memory_module.x_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way, model.sequence_size,
             model.feature_size), device='cuda')
        model.memory_module.y_memory = torch.zeros((model.memory_size, model.k_shot_spt * model.n_way),
                                                    dtype=torch.int64,
                                                    device='cuda')
        start_time = time.time()
        # 训练集
        x_spt, y_spt, x_qry, y_qry = \
            trainTaskSample.batch_task_sample(model.task_num)

        x_spt = torch.as_tensor(x_spt).cuda()
        y_spt = torch.as_tensor(y_spt).cuda()
        x_qry = torch.as_tensor(x_qry).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()

        meta_loss, meta_acc_c, meta_f1_c, memory_loss = \
            model.forward(x_spt, y_spt, x_qry, y_qry, i)

        losses.append(meta_loss.tolist())
        memory_losses_list.append(memory_loss.tolist())
        accuracies_c.append(meta_acc_c)

        f1_scores_c.append(meta_f1_c)

        end_time = time.time()
        epoch_time = end_time - start_time
        if i == 0:
            logging.info(':{}'.format(epoch_time * num_batch / 3600))

        logging.info(
            'Train Batch [{}/{}], Loss: {:.4f}, Accuracy: {:.2f}%,  F1 Score: {:.4f}, Memory_loss: {:.4f}'.format(
                i + 1, num_batch, meta_loss,
                meta_acc_c * 100, meta_f1_c, memory_loss)
        )
        print(
            'Train Batch [{}/{}], Loss: {:.4f}, Accuracy: {:.2f}%,  F1 Score: {:.4f}, Memory_loss: {:.4f}'.format(
                i + 1, num_batch, meta_loss,
                meta_acc_c * 100, meta_f1_c, memory_loss)
        )
        # if meta_loss <= last_loss and meta_acc_c > last_acc:
        #     torch.save(model.net.state_dict(), model_name)
        #     last_acc = meta_acc_c
        #     last_loss = meta_loss
        if meta_f1_c >= (last_f1 - 0.02):
            torch.save(model.net.state_dict(), model_name)
            last_f1 = meta_f1_c
    # 测试
    # torch.save(model.state_dict(), model_name)


    for i in range(test_num_batch):
        # model.k_shot_spt = model.k_shot_spt+1
        # model.k_shot_qry = model.k_shot_qry+1
        testSampler = TaskSampler(n_way=model.n_way, k_shot_spt=model.k_shot_spt, k_shot_qry=model.k_shot_qry,
                                  type=2)

        model.update_step_test = model.update_step_test + 2
        model.net.load_state_dict(torch.load(model_name))
        # 记忆模块记忆清零
        model.memory_module.x_memory = torch.zeros(
            (model.memory_size, model.k_shot_spt * model.n_way, model.sequence_size,
             model.feature_size), device='cuda')
        model.memory_module.y_memory = torch.zeros((model.memory_size, model.k_shot_spt * model.n_way),
                                                    dtype=torch.int64,
                                                    device='cuda')
        x_spt, y_spt, x_qry, y_qry = testSampler.batch_task_sample(10)
        x_spt = torch.as_tensor(x_spt).cuda()
        y_spt = torch.as_tensor(y_spt).cuda()
        x_qry = torch.as_tensor(x_qry).cuda()
        y_qry = torch.as_tensor(y_qry).cuda()
        P, R, F1, FPR, FNR, TNR, TPR = model.test(x_spt, y_spt, x_qry, y_qry)
        p_test.append(P)
        r_test.append(R)
        f1_test.append(F1)
        fnr_test.append(FNR)
        fpr_test.append(FPR)
        tnr_test.append(TNR)
        tpr_test.append(TPR)
        logging.info(
            'Test Batch [{}/{}], P: {:.2f}%, R: {:.2f}%, FNR: {:.2f}%, FPR: {:.2f}%, TNR: {:.2f}%, TPR: {:.2f}%, '
            'F1: {:.2f}%'.format(i + 1, test_num_batch,
                                                                             P, R, FNR*100, FPR*100, TNR*100, TPR*100, F1)
        )
        print(
            'Test Batch [{}/{}], P: {:.2f}%, R: {:.2f}%, FNR: {:.2f}%, FPR: {:.2f}%, TNR: {:.2f}%, TPR: {:.2f}%, '
            'F1: {:.2f}%'.format(i + 1, test_num_batch,
                                                                             P, R, FNR*100, FPR*100, TNR*100, TPR*100, F1)
        )
    print(TP_totall,FP_totall,TN_totall,FN_totall)

    # 绘制训练损失、准确率和F1分数图表
    axes[0].plot(losses, label='Batch Loss')
    axes[0].set_xlabel('Batch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    y_limits = (0, 1)
    axes[1].plot(accuracies_c, label='Accuracy')
    axes[1].set_xlabel('Batch')
    axes[1].set_ylabel('Accuracy_c')
    axes[1].legend()
    axes[1].set_ylim(y_limits)

    axes[2].plot(f1_scores_c, label='F1 Score')
    axes[2].set_xlabel('Batch')
    axes[2].set_ylabel('F1 Score_c')
    axes[2].legend()
    axes[2].set_ylim(y_limits)

    axes[3].plot(memory_losses_list, label='Memory_loss')
    axes[3].set_xlabel('Batch')
    axes[3].set_ylabel('Memory_loss')
    axes[3].legend()

    # 绘制测试损失、准确率和F1分数图表
    # axes[4].plot(f1_test, label='F1 Score')
    # axes[4].set_xlabel('Batch')
    # axes[4].set_ylabel('F1 Score')
    # axes[4].legend()
    # axes[4].set_ylim(y_limits)
    #
    # axes[5].plot(p_test, label='P')
    # axes[5].set_xlabel('Batch')
    # axes[5].set_ylabel('P')
    # axes[5].legend()
    # axes[5].set_ylim(y_limits)
    #
    # axes[6].plot(r_test, label='R')
    # axes[6].set_xlabel('Batch')
    # axes[6].set_ylabel('R')
    # axes[6].legend()
    # axes[6].set_ylim(y_limits)
    # axes[10].plot(accuracies_c_val, label='Accuracy_c_val')
    # axes[10].set_xlabel('Batch')
    # axes[10].set_ylabel('Accuracy_c_val')
    # axes[10].legend()
    # axes[10].set_ylim(y_limits)
    #
    # axes[11].plot(accuracies_ad_val, label='Accuracy_ad_val')
    # axes[11].set_xlabel('Batch')
    # axes[11].set_ylabel('Accuracy_ad_val')
    # axes[11].legend()
    # axes[11].set_ylim(y_limits)

    plt.tight_layout()

    # 生成当前时间的字符串表示

    # 保存图表为带有当前时间的文件名
    # plt.savefig(filename)
    # plt.show()
