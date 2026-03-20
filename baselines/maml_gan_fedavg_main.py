# -*- coding: utf-8 -*-
import sys

sys.path.append('..')
from maml_xr_gan_fedavg import meta_learning
import gan

def main():
    num_epochs = 20
    test_num_epochs = 10
    gan_batch_num = 3000

    client_gan = gan.GAN()
    client_gan.train(gan_batch_num)

    meta_learning(num_epochs, test_num_epochs, client_gan.generator)


if __name__ == '__main__':
    main()
