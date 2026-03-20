# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


def cosine_similarity(x1, x2):
    dot_product = torch.dot(x1.flatten(), x2.flatten())
    norm_x = torch.norm(x1)
    norm_y = torch.norm(x2)
    if norm_x == 0 or norm_y == 0:
        similarity = 0
    else:
        similarity = dot_product / (norm_x * norm_y)
    return similarity


class MemoryModule(nn.Module):
    def __init__(self, memory_size, para, sequence_size, feature_size):
        super(MemoryModule, self).__init__()
        self.x_memory = torch.zeros((memory_size, para, sequence_size, feature_size), device='cuda')
        self.y1_memory = torch.zeros((memory_size, para), dtype=torch.int64, device='cuda')
        self.memory_size_min = 0
        self.memory_size_max = memory_size

    def update_memory(self, x, y1, N):
        total_similarities = self.get_total_similarities(x)
        most_similar_indices = torch.argsort(total_similarities, descending=True)[:N]

        if self.memory_size_min < self.memory_size_max:
            self.x_memory[self.memory_size_min] = x
            self.y1_memory[self.memory_size_min] = y1
            self.memory_size_min += 1
        else:
            self.x_memory[most_similar_indices[0]] = x
            self.y1_memory[most_similar_indices[0]] = y1

    def read_most_similar(self, x, N):
        total_similarities = self.get_total_similarities(x)
        most_similar_indices = torch.argsort(total_similarities, descending=True)[:N]
        return [(self.x_memory[idx], self.y1_memory[idx]) for idx in most_similar_indices]

    def get_total_similarities(self, x):
        x_similarities = torch.tensor([cosine_similarity(x, m) for m in self.x_memory])
        return x_similarities