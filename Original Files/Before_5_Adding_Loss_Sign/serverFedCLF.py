import time
import random
import torch
import numpy as np
import os
import glob
from clients.clientFedAA import clientFedAA
from servers.serverbase import Server
from DDPG import DDPG, environment
import torch.nn.functional as F


class FedCLF(Server):
    """
    Loss-based Client Selection with Clustering (FedCLF)
    
    Difference from FedAA:
    - Step 1: Select 10 clients with SIMILAR loss values (instead of random)
    - Step 2: Calculate parameter distances among these 10 clients (same as FedAA)
    - Step 3: Use DDPG agent to select top 5 clients (same as FedAA)
    
    Key insight: Only the client selection method (step 1) differs from FedAA.
    Everything else (distance calculation, DDPG ranking, aggregation) is identical.
    """
    
    def __init__(self, args, times):
        super().__init__(args, times)

        self.set_clients(clientFedAA)  # create clients
        self.agent = DDPG.DDPG(args)
        self.env = environment.FedEnv(args, times)
        self.episodes = args.episodes
        self.batch_size = args.batch_size
        print("Finished creating server and clients (FedCLF).")

        self.Budget = []
        self.aggre_clients = [[] for _ in range(args.aggre_num)]
        self.all_clients_id = self.get_all_clients_id()
        self.ad_clients = [self.all_clients_id[i] for i in np.random.choice(len(self.all_clients_id), round(
            len(self.all_clients_id) * self.ad_ratio), replace=False)]
        self.benign_clients = list(filter(lambda i: i not in self.ad_clients, self.all_clients_id))
        self.aggre_num = args.aggre_num
        self.current_round = 0

    def get_client_losses_from_file(self):
        """
        Extract client loss values from client_level_data_*.txt file
        
        Returns: dict {client_id: loss_value}
        
        Timing:
        - Round 0: No file exists, return equal losses for all clients
        - Round n>0: Read from client_level_data_*.txt created in previous round
        """
        if self.current_round == 0:
            # Initialize all clients with equal loss
            return {i: 1.0 for i in range(self.num_clients)}
        
        # Find the client_level_data_*.txt file in Results directory
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Results')
        
        # Find latest client_level_data file
        client_data_files = glob.glob(os.path.join(results_dir, 'client_level_data_*.txt'))
        
        if not client_data_files:
            # Fallback to equal losses if no file found
            print("Warning: No client_level_data file found. Using equal losses.")
            return {i: 1.0 for i in range(self.num_clients)}
        
        # Get the most recent file
        latest_file = max(client_data_files, key=os.path.getctime)
        
        client_losses = {}
        try:
            with open(latest_file, 'r') as f:
                # Skip header
                next(f)
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) >= 2:
                        try:
                            client_id = int(parts[0])
                            loss = float(parts[1])
                            client_losses[client_id] = loss
                        except ValueError:
                            continue
        except Exception as e:
            print(f"Error reading client_level_data file: {e}")
            return {i: 1.0 for i in range(self.num_clients)}
        
        # Ensure all clients are present
        for i in range(self.num_clients):
            if i not in client_losses:
                client_losses[i] = 1.0
        
        return client_losses

    def select_clients_by_loss_similarity(self, client_losses, num_select=10):
        """
        Select num_select clients with similar loss values using bucketing strategy.
        
        Strategy:
        - Divide losses into 3 buckets: low, medium, high
        - Select clients from each bucket to ensure diversity within similarity
        
        Input:
        - client_losses: dict {client_id: loss_value}
        - num_select: 10
        
        Output: list of selected client IDs (length = num_select)
        """
        if len(client_losses) < num_select:
            # If fewer clients than needed, select all
            return list(client_losses.keys())
        
        # Get sorted losses
        sorted_clients = sorted(client_losses.items(), key=lambda x: x[1])
        client_ids = [c[0] for c in sorted_clients]
        losses = [c[1] for c in sorted_clients]
        
        # Calculate loss range
        min_loss = min(losses)
        max_loss = max(losses)
        loss_range = max_loss - min_loss if max_loss > min_loss else 1.0
        
        # Divide into 3 buckets: low, medium, high
        # Low: bottom 33%, Medium: middle 33%, High: top 33%
        bucket_size = len(client_ids) // 3
        
        low_bucket = client_ids[:bucket_size]  # Lowest loss clients
        medium_bucket = client_ids[bucket_size:2*bucket_size]  # Medium loss clients
        high_bucket = client_ids[2*bucket_size:]  # Highest loss clients
        
        # Select clients from each bucket to reach num_select
        # Prioritize selection: more from similar loss range (center)
        selected = []
        
        # Strategy: Select roughly equal from each bucket
        select_per_bucket = num_select // 3
        remainder = num_select % 3
        
        # Prioritize medium bucket (most similar within themselves)
        selected.extend(random.sample(medium_bucket, min(select_per_bucket + remainder, len(medium_bucket))))
        selected.extend(random.sample(low_bucket, min(select_per_bucket, len(low_bucket))))
        selected.extend(random.sample(high_bucket, min(select_per_bucket, len(high_bucket))))
        
        # If we still don't have enough, add more from any bucket
        if len(selected) < num_select:
            all_buckets = low_bucket + medium_bucket + high_bucket
            remaining = [c for c in all_buckets if c not in selected]
            selected.extend(random.sample(remaining, min(num_select - len(selected), len(remaining))))
        
        return selected[:num_select]

    def get_state(self):
        """
        Modified from FedAA: Only change in client selection (loss-based instead of random)
        
        Step 1: Select 10 clients with SIMILAR loss values
        Step 2-4: IDENTICAL to FedAA (distance calculation and DDPG ranking)
        """
        # ===== MODIFIED: Loss-based client selection instead of random =====
        client_losses = self.get_client_losses_from_file()
        similar_loss_indices = self.select_clients_by_loss_similarity(client_losses, num_select=self.num_sel_clients)
        self.selected_clients = [self.clients[i] for i in similar_loss_indices]
        # ===================================================================
        
        # ===== IDENTICAL TO FedAA FROM HERE: Calculate distances =====
        all_client_param = [[] for _ in range(len(self.selected_clients))]

        for num, client in enumerate(self.selected_clients):
            for param in client.model.parameters():
                if param.data is not None:
                    all_client_param[num].append(param.data.detach().view(-1))

        all_client_param_temp = torch.stack([torch.cat(inner_list) for inner_list in all_client_param])

        state_temp = torch.zeros(len(self.selected_clients), len(self.selected_clients))
        for i in range(len(all_client_param_temp)):
            for j in range(len(all_client_param_temp)):
                state_temp[i][j] = torch.norm(all_client_param_temp[i] - all_client_param_temp[j])
        state_temp_sum = torch.sum(state_temp, dim=1)

        _, indices = torch.topk(state_temp_sum, k=self.aggre_num, largest=False)
        state = state_temp_sum[indices]
        state /= state.max()
        self.aggre_clients = [self.selected_clients[i] for i in indices]

        return state, self.aggre_clients

    def train(self):
        """
        Training loop - IDENTICAL to FedAA except for get_state() which uses loss-based selection
        """
        for episode in range(self.episodes+1):
            print(f"\n-------------Episode number: {episode}-------------")
            self.env.reset(self.global_model)
            done = 0
            self.send_models()
            state = torch.full((1, len(self.aggre_clients)), 1.).view(-1)
            random_indices = torch.tensor(random.sample(range(0, self.num_clients), self.aggre_num))
            self.aggre_clients = [self.clients[i] for i in random_indices]
            for i in range(self.global_rounds):
                self.current_round = i
                s_t = time.time()
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate global model")

                action = self.agent.select_action(state)
                self.receive_models_RL(action, self.aggre_clients)
                
                # Track which clients were selected for aggregation
                for client in self.aggre_clients:
                    self.client_selection_count[client.id] += 1
                
                self.aggregate_parameters()
                self.send_models()
                self.evaluate(self.benign_clients, round_num=i, eval_stage='before_training')
                reward, opt_reward = self.test_server(i), 1
                print('Reward {:.4f}'.format(reward))

                if reward == opt_reward:
                    done = 1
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
                print("\nEvaluate local model")
                self.evaluate(self.benign_clients, round_num=i, eval_stage='after_training')

                # Save global results
                global_test_acc = self.test_server(i)
                global_result_line = f"{i},{global_test_acc:.4f},{reward:.4f},{train_time - train_time_begin:.4f}\n"
                with open(self.global_results_file, 'a') as f:
                    f.write(global_result_line)

                # Update client-level data with AFTER training metrics
                self.update_client_level_data(i)

                next_state, self.aggre_clients = self.get_state()

                self.replay_buffer.add(state, action, next_state, reward, done)
                self.agent.update_parameters(self.replay_buffer, 16)

                state = next_state

                self.Budget.append(time.time() - s_t)
                print('-'*25, 'time cost', '-'*25, self.Budget[-1])
                if done:
                    break

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))

        self.save_results()
        self.save_global_model()
