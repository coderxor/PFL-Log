import numpy as np
#from pre.classResult_BGL.BGL.meta.train.sample import TaskSampler
from sample import TaskSampler
epochs = 3000  # 假设需要保存采样的数据
all_samples = []
trainTaskSample = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=0)

for i in range(epochs):
    x_spt, _, _, _ = trainTaskSample.batch_task_sample(task_num=60)
    x_spt = np.array(x_spt, dtype=np.float32)
    all_samples.append(x_spt)
    print(i)
np.savez('./gan_train_data/preloaded_samples_3000.npz', *all_samples)
