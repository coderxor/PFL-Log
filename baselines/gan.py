import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt
from torch.utils.tensorboard import SummaryWriter


class Generator(nn.Module):
    def __init__(self, latent_dim, data_shape):
        super(Generator, self).__init__()
        self.data_shape = data_shape
        self.model = nn.Sequential(
            # 1. 第一层
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.BatchNorm1d(256, 0.8),

            # 2. 第二层
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.BatchNorm1d(512, 0.8),

            # 3. 第三层
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.BatchNorm1d(1024, 0.8),

            # 4. 第四层
            nn.Linear(1024, int(np.prod(data_shape))),
            nn.Tanh()
        )

    def forward(self, z):
        out = self.model(z)
        out = out.view(out.shape[0], *self.data_shape)
        return out


class Discriminator(nn.Module):
    def __init__(self, data_shape):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(int(np.prod(data_shape)), 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, data):
        validity = self.model(data)
        return validity


class GAN():
    def __init__(self):
        self.n_way = 2
        self.k_shot = 10
        self.data_rows = 10
        self.data_cols = 256
        self.channels = 1
        self.data_shape = (self.channels, self.data_rows, self.data_cols)
        self.latent_dim = 100

        self.generator = Generator(self.latent_dim, self.data_shape).cuda()
        self.discriminator = Discriminator(self.data_shape).cuda()

        self.optimizer_G = optim.Adam(self.generator.parameters(), lr=0.001, betas=(0.5, 0.999))
        self.optimizer_D = optim.Adam(self.discriminator.parameters(), lr=0.002, betas=(0.5, 0.999))

        self.adversarial_loss = nn.BCELoss()

        self.task_num = 60
        self.g_losses = []
        self.d_losses = []
        current_time = time.strftime("%Y%m%d-%H%M", time.localtime())
        log_dir = os.path.join('./tensorboard', current_time)
        self.writer = SummaryWriter(log_dir=log_dir, comment="GAN")
        self.writer.add_scalar('learning_rate_G', 0.001, 0)
        self.writer.add_scalar('learning_rate_D', 0.002, 0)

    def train_gan(self, epochs):
        data = np.load('./gan_train_data/preloaded_samples_3000.npz')
        data_length = len(data)  # 假设 data 是一个 numpy 数组或类似对象
        for epoch in range(epochs):
            # x_spt, _, _, _ = trainTaskSample.batch_task_sample(task_num=self.task_num)
            # x_spt = torch.as_tensor(x_spt).cuda()
            current_batch = epoch % (data_length - 1)
            x_spt = torch.as_tensor(data[f'arr_{current_batch}']).cuda()
            # 预先生成目标标签
            valid = torch.ones((self.n_way * self.k_shot * self.task_num, 1), dtype=torch.float,
                               requires_grad=False).cuda()
            fake = torch.zeros((self.n_way * self.k_shot * self.task_num, 1), dtype=torch.float,
                               requires_grad=False).cuda()

            # 每个 epoch 的批次数据和噪声
            spt_batch = x_spt.view(self.task_num * self.n_way * self.k_shot, *self.data_shape[1:])
            z = torch.randn(self.task_num * self.n_way * self.k_shot, self.latent_dim).cuda()

            # 生成假数据
            gen_data = self.generator(z)
            # print(gen_data.size())
            # 训练生成器
            self.optimizer_G.zero_grad()
            g_loss = self.adversarial_loss(self.discriminator(gen_data), valid)
            g_loss.backward()
            self.optimizer_G.step()

            # 训练判别器
            self.optimizer_D.zero_grad()
            real_loss = self.adversarial_loss(self.discriminator(spt_batch), valid)
            fake_loss = self.adversarial_loss(self.discriminator(gen_data.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            self.optimizer_D.step()

            # 记录损失并写入 TensorBoard
            self.g_losses.append(g_loss.item())
            self.d_losses.append(d_loss.item())
            self.writer.add_scalar('Generator Loss', g_loss.item(), epoch)
            self.writer.add_scalar('Discriminator Loss', d_loss.item(), epoch)

            if epoch + 1 % 999 == 0:
                # 打印每个 epoch 的损失
                print(
                    f'Epoch [{epoch + 1}/{epochs}] | Generator Loss: {g_loss.item():.4f} | Discriminator Loss: {d_loss.item():.4f}')

            # 关闭 TensorBoard
            self.writer.close()

        # 绘制损失曲线
        # plt.figure(figsize=(10, 5))
        # plt.plot(self.g_losses, label='Generator Loss')
        # plt.plot(self.d_losses, label='Discriminator Loss')
        # plt.xlabel('Iterations')
        # plt.ylabel('Loss')
        # plt.legend()
        # plt.show()

# test
# trainTaskSample = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=0)

# gan = GAN()
# gan.train(epochs=6000)
