import time
import random
import torch
import numpy as np
from clients.clientFedAA import clientFedAA
from servers.serverbase import Server
import torch.nn.functional as F


class FedAVG(Server):
    """
    Standard Federated Averaging (FedAVG) algorithm
    - Random client selection
    - Uniform weight aggregation
    - No adversary-aware mechanism
    """
    def __init__(self, args, times):
        super().__init__(args, times)
        self.set_clients(clientFedAA)
        self.all_clients_id = self.get_all_clients_id()
        self.ad_clients = [self.all_clients_id[i] for i in np.random.choice(len(self.all_clients_id), round(
            len(self.all_clients_id) * self.ad_ratio), replace=False)]
        self.benign_clients = list(filter(lambda i: i not in self.ad_clients, self.all_clients_id))
        print("Finished creating server and clients (FedAVG).")

        self.Budget = []

    def train(self):
        for i in range(self.global_rounds):
            s_t = time.time()
            print(f"\n-------------Round number: {i}-------------")
            print("\nEvaluate global model")

            # Random client selection
            random_indices = torch.tensor(random.sample(range(0, self.num_clients), self.num_sel_clients))
            self.selected_clients = [self.clients[i] for i in random_indices]

            # Randomly select clients for aggregation
            agg_indices = random.sample(range(len(self.selected_clients)), min(self.aggre_num, len(self.selected_clients)))
            self.aggre_clients = [self.selected_clients[i] for i in agg_indices]

            # Track selected clients for aggregation
            for client in self.aggre_clients:
                self.client_selection_count[client.id] += 1

            # Uniform weights aggregation
            uniform_weights = np.ones(len(self.aggre_clients)) / len(self.aggre_clients)
            self.receive_models_uniform(uniform_weights, self.aggre_clients)
            self.aggregate_parameters()
            self.send_models()

            # Before training evaluation
            self.evaluate(self.benign_clients, round_num=i, eval_stage='before_training')
            reward = self.test_server(i)
            print('Global Test Accuracy {:.4f}'.format(reward))

            # Client training phase
            train_time_begin = time.time()
            for client in self.clients:
                client.train()
                if client.id in self.ad_clients:
                    if self.attack == 'same_value':
                        new_value = 1 * np.random.normal(0, 100, 1).item()
                        for param in client.model.parameters():
                            param.data.fill_(new_value)

                    elif self.attack == 'sign_flip':
                        magnitude = abs(np.random.normal(0, 10, 1).item())
                        for param in client.model.parameters():
                            param.data.mul_(magnitude)

                    elif self.attack == 'gaussian':
                        mean = 0
                        std = 100.
                        for param in client.model.parameters():
                            param.data = torch.randn(param.data.size()) * std + mean
                            client.model.to(self.device)

            train_time = time.time()
            print('train time {:.4f}'.format(train_time - train_time_begin))

            # After training evaluation
            print("\nEvaluate local model")
            self.evaluate(self.benign_clients, round_num=i, eval_stage='after_training')

            # Save global results
            global_test_acc = self.test_server(i)
            global_result_line = f"{i},{global_test_acc:.4f},{reward:.4f},{train_time - train_time_begin:.4f}\n"
            with open(self.global_results_file, 'a') as f:
                f.write(global_result_line)

            # Update client-level data with AFTER training metrics
            self.update_client_level_data(i)

            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))

        self.save_results()
        self.save_global_model()

    def receive_models_uniform(self, weights, aggre_clients):
        """
        Receive models with uniform weights (standard FedAVG)
        """
        self.uploaded_ids = []
        self.uploaded_weights = weights
        self.uploaded_models = []
        tot_samples = 0

        for client in aggre_clients:
            tot_samples += client.train_samples
            self.uploaded_ids.append(client.id)
            self.uploaded_models.append(client.model)
