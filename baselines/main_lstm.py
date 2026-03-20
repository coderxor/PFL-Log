# -*- coding: utf-8 -*-
import sys

sys.path.append('..')
from maml_lstm import meta_learning


def main():
    num_epochs = 50
    test_num_epochs = 4
    meta_learning(num_epochs, test_num_epochs)


if __name__ == '__main__':
    main()
