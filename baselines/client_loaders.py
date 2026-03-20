import pickle
from sample2 import TaskSampler

def save_client_loaders(num_clients):
    for i in range(num_clients):
        # 为每个客户端创建独特的数据加载器
        trainloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=0, client_id=i, alpha=0.5)
        testloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=2, client_id=i, alpha=0.5)
        
        # 保存trainloader和testloader
        with open(f'client_{i}_trainloader.pkl', 'wb') as f:
            pickle.dump(trainloader, f)
        with open(f'client_{i}_testloader.pkl', 'wb') as f:
            pickle.dump(testloader, f)

if __name__ == "__main__":
    save_client_loaders(20)