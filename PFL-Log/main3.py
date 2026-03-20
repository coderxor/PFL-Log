# -*- coding: utf-8 -*-
import sys

sys.path.append('..')
from maml_gpu_pro import meta_learning


def main():
    num_epochs = 40
    test_num_epochs = 4
    meta_learning(num_epochs, test_num_epochs)


if __name__ == '__main__':
    main()
