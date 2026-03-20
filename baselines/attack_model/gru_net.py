import torch.nn as nn


class GRUNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(GRUNet, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        # GRU层
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        # 私有化的全连接层
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, output_size),
            nn.Tanh(),
            nn.Dropout(p=0.3)
        )

    def forward(self, x):
        # GRU前向传播
        out, h = self.gru(x)

        # 全连接层前向传播
        output_c = self.fc(h.squeeze())

        return output_c

    def functional_forward(self, x, fast_weights_copy):

        for param, (name, fast_weight) in zip(self.parameters(), fast_weights_copy.items()):
            param.data = fast_weight.data

        self.gru.flatten_parameters()

        output, h = self.gru(x)

        # 全连接层
        output = self.fc(h.squeeze())

        return output

    def reset(self, params):
        if params:
            for param, fast_weight in zip(self.parameters(), params):
                param.data = params[fast_weight].clone()


class ImitationNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(ImitationNet, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        # GRU层
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)

        # 全连接层
        # 非线性激活函数
        self.reLu = nn.ReLU()
        self.fc = nn.Sequential(
            nn.Linear(self.hidden_size, self.output_size),
            nn.ReLU()
        )

    def forward(self, x):
        # GRU前向传播

        output, h = self.gru(x.float())

        # 全连接层
        output_c = self.fc(h.squeeze())

        return output_c

    def functional_forward(self, x, fast_weights_copy):

        for param, (name, fast_weight) in zip(self.parameters(), fast_weights_copy.items()):
            param.data = fast_weight.data

        self.gru.flatten_parameters()

        output, h = self.gru(x)

        # 全连接层
        output_c = self.fc(h.squeeze())

        return output_c

    def reset(self, params):
        if params:
            for param, fast_weight in zip(self.parameters(), params):
                param.data = params[fast_weight].clone()


def get_model():
    return GRUNet()
