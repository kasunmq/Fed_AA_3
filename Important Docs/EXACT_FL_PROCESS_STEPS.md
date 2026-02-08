# EXACT STEPS OF FED_AA_3 FEDERATED LEARNING PROCESS

## INITIALIZATION (Before Round 0)
```
1. Create 100 clients, each with local training data
2. Create global model on server
3. Create DDPG agent (for intelligent client selection)
4. send_models() → Server sends initial global model to all 100 clients
5. Randomly select 5 clients → store in self.aggre_clients
```

---

## ROUND 0 (FIRST ROUND)

### Step 1: receive_models_RL(action, aggre_clients)
- **Who sends?** The 5 aggre_clients selected during initialization
- **What do they send?** Their LOCAL COPIES of the global model (they haven't trained yet)
- **Server does:** Stores these 5 models in `self.uploaded_models`

### Step 2: aggregate_parameters()
- **What happens?** Average the 5 received models together
- **Result:** Updated global_model = weighted average of the 5 models
- **Note:** Since all 5 are identical (initial model), result = initial model

### Step 3: send_models()
- **Who receives?** All 100 clients
- **What do they receive?** The newly aggregated global model

### Step 4: evaluate(self.benign_clients) - BEFORE TRAINING
- **What is evaluated?** All 100 clients' local models (which are still the initial model)
- **Metrics:** Test accuracy, AUC, training loss
- **Output:** Baseline metrics before any training

### Step 5: test_server()
- **What is tested?** Global model on server's test data
- **Output:** Reward for DDPG agent

### Step 6: for client in self.clients: client.train()
- **Who trains?** All 100 clients
- **What do they use?** The global model they received in Step 3
- **What happens?** Each client performs local SGD on its own data
- **Duration:** local_epochs (default=1) iterations
- **IMPORTANT:** Clients update their local models BUT DON'T SEND BACK YET

### Step 7: evaluate(self.benign_clients) - AFTER TRAINING
- **What is evaluated?** All 100 clients' newly trained local models
- **Metrics:** Test accuracy, AUC, training loss
- **Output:** Shows improvement from training

### Step 8: next_state, self.aggre_clients = self.get_state()
- **What is calculated?**
  - Randomly select 10 clients
  - Calculate parameter differences between them
  - Pass this to DDPG agent
  - DDPG selects the 5 "best" clients from these 10
- **Result:** Store selected 5 clients in self.aggre_clients
- **These 5 will be used for aggregation in ROUND 1**

### Step 9: self.replay_buffer.add() + self.agent.update_parameters()
- **What happens?** Update DDPG agent with experience (state, action, reward)

---

## ROUND 1

### Step 1: receive_models_RL(action, aggre_clients)
- **Who sends?** The 5 clients selected at END of Round 0
- **What do they send?** Their TRAINED models from Round 0 training (Step 6 of Round 0)
- **Server does:** Stores these 5 trained models in `self.uploaded_models`

### Step 2: aggregate_parameters()
- **What happens?** Average the 5 TRAINED models
- **Result:** Updated global_model = weighted average of Round 0 trained models
- **This is NEW and IMPROVED** compared to initial model

### Step 3: send_models()
- **Who receives?** All 100 clients
- **What do they receive?** The newly aggregated global model (improved from Round 0)

### Step 4: evaluate(self.benign_clients) - BEFORE TRAINING
- **What is evaluated?** All 100 clients using this NEW global model
- **Output:** Baseline metrics with improved global model

### Step 5-9: Repeat same as Round 0
- Train all 100 clients with new global model
- Evaluate after training
- Select next round's aggregation clients
- Update DDPG agent

---

## ROUND 2-99: Repeat the same pattern

---

## KEY INSIGHT: THE PIPELINE

```
Round 0:
  Aggregate(initial models) → Train all 100 → Select 5 for next
  
Round 1:
  Aggregate(trained models from Round 0) → Train all 100 → Select 5 for next
  
Round 2:
  Aggregate(trained models from Round 1) → Train all 100 → Select 5 for next
  
Round 3:
  Aggregate(trained models from Round 2) → Train all 100 → Select 5 for next
  
... and so on ...
```

**Each round's aggregation uses the trained models from the PREVIOUS round**

---

## SUMMARY: WHAT MAKES THIS DIFFERENT FROM STANDARD FEDAVG

| Standard FedAvg | FED_AA_3 |
|---|---|
| Train clients → Receive models → Aggregate all selected → Send back | Train clients → At END select who to aggregate → Receive in NEXT round → Aggregate |
| All selected clients are aggregated equally | Only 5 selected clients are aggregated (chosen by DDPG) |
| Simple averaging | Weighted averaging using DDPG agent weights |
| No learning for selection | DDPG agent learns which clients are trustworthy |

