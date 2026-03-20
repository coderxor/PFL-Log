import torch
import torch.nn as nn


class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMNet, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        # 将单向LSTM层换成双向LSTM层
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        # 私有化的全连接层，输入尺寸需要加倍，因为是双向LSTM
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, output_size),
            nn.Tanh(),
            nn.Dropout(p=0.3)
        )

    def forward(self, x):
        # LSTM前向传播
        out, (h, c) = self.lstm(x)

        # 拼接双向LSTM的最后一层隐状态
        h_cat = torch.cat((h[-2], h[-1]), dim=1)

        # 全连接层前向传播
        output_c = self.fc(h_cat)

        return output_c

    def functional_forward(self, x, fast_weights_copy):

        for param, (name, fast_weight) in zip(self.parameters(), fast_weights_copy.items()):
            param.data = fast_weight.data

        self.lstm.flatten_parameters()

        output, (h, c) = self.lstm(x)

        # 拼接双向LSTM的最后一层隐状态
        h_cat = torch.cat((h[-2], h[-1]), dim=1)

        # 全连接层
        output = self.fc(h_cat)

        return output

    def reset(self, params):
        if params:
            for param, fast_weight in zip(self.parameters(), params):
                param.data = params[fast_weight].clone()
