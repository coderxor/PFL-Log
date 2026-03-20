import logging
import os
import torch
from datetime import datetime
from b_client_perfed import Client
from b_server_perfed import Server
from train import gru_model_init
from sample import TaskSampler

def setup_logging():
    """
    设置日志配置
    """
    log_dir = os.path.join('customer', 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'no_kd_personalized_federated_training_{current_time}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logging.info('Starting Personalized Federated Learning Training')
    logging.info(f'Log file saved at: {log_file}')

def calculate_round_metrics(client_updates, test_results):
    """
    计算一轮中所有客户端的平均性能指标
    """
    # 训练指标平均值
    avg_train_loss = sum(update['train_loss'] for update in client_updates) / len(client_updates)
    avg_train_acc = sum(update['train_acc'] for update in client_updates) / len(client_updates)
    avg_train_precision = sum(update['train_precision'] for update in client_updates) / len(client_updates)
    avg_train_recall = sum(update['train_recall'] for update in client_updates) / len(client_updates)
    avg_train_f1 = sum(update['train_f1'] for update in client_updates) / len(client_updates)
    
    # 测试指标平均值
    avg_test_acc = sum(result['test_acc'] for result in test_results) / len(test_results)
    avg_test_precision = sum(result['test_precision'] for result in test_results) / len(test_results)
    avg_test_recall = sum(result['test_recall'] for result in test_results) / len(test_results)
    avg_test_f1 = sum(result['test_f1'] for result in test_results) / len(test_results)
    
    return {
        'train': {
            'loss': avg_train_loss,
            'accuracy': avg_train_acc,
            'precision': avg_train_precision,
            'recall': avg_train_recall,
            'f1': avg_train_f1
        },
        'test': {
            'accuracy': avg_test_acc,
            'precision': avg_test_precision,
            'recall': avg_test_recall,
            'f1': avg_test_f1
        }
    }

def main():
    # 设置日志
    setup_logging()
    
    # 初始化参数
    num_clients = 6
    num_rounds = 5
    num_batch = 10
    test_num_batch = 1
    num_clusters = 3 # 聚类数量
    
    # 初始化服务器
    trainloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=0)
    testloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=2)
    initial_model = gru_model_init()
    server = Server(initial_model, num_clusters=num_clusters)
    
    # 记录训练配置
    logging.info(f'Training Configuration:')
    logging.info(f'Number of Clients: {num_clients}')
    logging.info(f'Number of Rounds: {num_rounds}')
    logging.info(f'Batches per Round: {num_batch}')
    logging.info(f'Test Batches: {test_num_batch}')
    logging.info(f'Number of Clusters: {num_clusters}')
    
    # 初始化客户端
    clients = []
    for i in range(num_clients):
        # 为每个客户端创建独特的数据加载器
        trainloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=0, client_id=i)
        testloader = TaskSampler(n_way=2, k_shot_spt=10, k_shot_qry=10, type=2, client_id=i)
        client = Client(client_id=i, trainloader=trainloader, testloader=testloader)
        clients.append(client)
        logging.info(f'Initialized Client {i}')
    
    # 开始个性化联邦学习过程
    for round_idx in range(num_rounds):
        logging.info(f'='*50)
        logging.info(f'Starting Round {round_idx + 1}/{num_rounds}')
        
        # 客户端本地训练
        client_updates = []
        test_results = []
        for client in clients:
            logging.info(f'-'*30)
            logging.info(f'Client {client.client_id} Starting Training')
            
            # 获取全局模型
            global_models, global_gans = server.get_models()
            
            # 本地训练
            update, model = client.train(global_models, global_gans, num_batch)
            logging.info(f'Client {client.client_id} Training Results:')
            logging.info(f'Loss: {update["train_loss"]:.4f}')
            logging.info(f'Accuracy: {update["train_acc"]:.2f}')
            logging.info(f'Precision: {update["train_precision"]:.2f}')
            logging.info(f'Recall: {update["train_recall"]:.2f}')
            logging.info(f'F1 Score: {update["train_f1"]:.2f}')
            client_updates.append(update)
            
            # 本地测试
            test_result = client.test(model, test_num_batch, round_idx)
            logging.info(f'Client {client.client_id} Test Results:')
            logging.info(f'Accuracy: {test_result["test_acc"]:.2f}')
            logging.info(f'Precision: {test_result["test_precision"]:.2f}')
            logging.info(f'Recall: {test_result["test_recall"]:.2f}')
            logging.info(f'F1 Score: {test_result["test_f1"]:.2f}')
            test_results.append(test_result)
        
        # 计算并记录本轮平均性能
        round_metrics = calculate_round_metrics(client_updates, test_results)
        
        logging.info(f'\nRound {round_idx + 1} Average Performance:')
        logging.info('Training Metrics:')
        logging.info(f'Average Loss: {round_metrics["train"]["loss"]:.4f}')
        logging.info(f'Average Accuracy: {round_metrics["train"]["accuracy"]:.2f}')
        logging.info(f'Average Precision: {round_metrics["train"]["precision"]:.2f}')
        logging.info(f'Average Recall: {round_metrics["train"]["recall"]:.2f}')
        logging.info(f'Average F1 Score: {round_metrics["train"]["f1"]:.2f}')
        
        logging.info('Testing Metrics:')
        logging.info(f'Average Accuracy: {round_metrics["test"]["accuracy"]:.2f}')
        logging.info(f'Average Precision: {round_metrics["test"]["precision"]:.2f}')
        logging.info(f'Average Recall: {round_metrics["test"]["recall"]:.2f}')
        logging.info(f'Average F1 Score: {round_metrics["test"]["f1"]:.2f}')
        
        # 服务器聚类和知识蒸馏
        global_models, global_gans = server.aggregate(client_updates)
        logging.info(f'Round {round_idx + 1} Completed')
        logging.info(f'='*50)

if __name__ == '__main__':
    main() 