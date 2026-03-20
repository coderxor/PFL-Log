# -*- coding: utf-8 -*-
import sys

sys.path.append('..')
from maml_bi_lstm import meta_learning


def main():
    num_epochs = 1000
    test_num_epochs = 2
    meta_learning(num_epochs, test_num_epochs)


if __name__ == '__main__':
    main()
