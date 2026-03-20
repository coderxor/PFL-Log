import torch

import collections


class MetaSGD:
    def __init__(self, model):
        super(MetaSGD, self).__init__()
        self.model = model
        self.alpha = [v for _, v in model.named_parameters()]

    def update_weights(self, loss, weights):
        self.alpha = [v.cuda() for _, v in self.model.named_parameters()]

        grads = torch.autograd.grad(loss, [w.cuda() for w in weights.values()])

        meta_weights = []
        for i, ((name, param), alpha, grad) in enumerate(zip(weights.items(), self.alpha, grads)):
            meta_weights.append((name, param.cuda() - torch.mul(alpha, grad)))

        meta_weights = collections.OrderedDict(meta_weights)

        return meta_weights
