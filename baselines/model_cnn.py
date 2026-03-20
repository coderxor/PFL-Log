import torch
import torch.nn as nn

class CNNNet(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(CNNNet, self).__init__()
        self.num_classes = num_classes

        # 定义卷积层
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1),  # 卷积层1
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 池化层1

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  # 卷积层2
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 池化层2
        )

        # 计算线性层的输入大小
        self._to_linear = None
        self.convs(torch.randn(1, input_channels, 10, 256))  # 假设输入大小为10x256

        # 定义全连接层
        self.fc_layers = nn.Sequential(
            nn.Linear(self._to_linear, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )

    def convs(self, x):
        x = self.conv_layers(x)
        if self._to_linear is None:
            self._to_linear = x.view(x.size(0), -1).shape[1]
        return x

    def forward(self, x):
        x = self.convs(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

    def functional_forward(self, x, fast_weights_copy):
        for param, (name, fast_weight) in zip(self.parameters(), fast_weights_copy.items()):
            param.data = fast_weight.data
        x = x.unsqueeze(1)
        x = self.convs(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

    def reset(self, params):
        if params:
            for param, fast_weight in zip(self.parameters(), params):
                param.data = params[fast_weight].clone()