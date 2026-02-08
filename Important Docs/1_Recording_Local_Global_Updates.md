# Recording Local and Global Updates in FED_AA_3

## Overview
This document explains the complete logic for recording round-wise local and global evaluation results in the FED_AA_3 federated learning system. The implementation saves three separate CSV files with different metrics for analysis.

---

## Architecture & File Structure

### Result Files Created
1. **`local_results_before_training_<timestamp>.txt`** - Local model metrics BEFORE training
2. **`local_results_after_training_<timestamp>.txt`** - Local model metrics AFTER training
3. **`global_results_<timestamp>.txt`** - Global model metrics (aggregated model performance)

### Location
All result files are saved in: `FedAA/Results/<timestamp>/`

### File Format
All files use CSV format with headers and are created during server initialization.

---

## Implementation Details

### 1. Server Initialization (`serverbase.py` - `__init__` method)

**Purpose:** Initialize result files with proper directory structure and CSV headers.

**Code Location:** `serverbase.py`, lines 62-88

**Logic Flow:**

```
Step 1: Create Results Directory
├─ Check if Results/ folder exists in FedAA/ parent directory
├─ If not exists → Create directory using os.makedirs()
└─ Path: <project_root>/FedAA/Results/

Step 2: Generate Timestamp
├─ Format: "%Y-%m-%d_%H-%M-%S"
├─ Example: "2026-02-05_14-30-45"
└─ Ensures unique files for each run

Step 3: Define File Paths
├─ global_results_<timestamp>.txt
├─ local_results_before_training_<timestamp>.txt
└─ local_results_after_training_<timestamp>.txt

Step 4: Write CSV Headers
├─ Local Results Header:
│  └─ "Round No,Train Loss,Test Accuracy,Test AUC,Std Test Accuracy,Std Test AUC\n"
├─ Global Results Header:
│  └─ "Round No,Test Accuracy,Reward,Train Time\n"
└─ Files initialized with 'w' mode (overwrites if exists)
```

**Code Snippet:**
```python
# Initialize result files for saving round-wise evaluations
results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Results')
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
self.global_results_file = os.path.join(results_dir, f"global_results_{timestamp}.txt")
self.local_before_results_file = os.path.join(results_dir, f"local_results_before_training_{timestamp}.txt")
self.local_after_results_file = os.path.join(results_dir, f"local_results_after_training_{timestamp}.txt")

# Write headers to all three files
header_local = "Round No,Train Loss,Test Accuracy,Test AUC,Std Test Accuracy,Std Test AUC\n"
header_global = "Round No,Test Accuracy,Reward,Train Time\n"

with open(self.local_before_results_file, 'w') as f:
    f.write(header_local)
with open(self.local_after_results_file, 'w') as f:
    f.write(header_local)
with open(self.global_results_file, 'w') as f:
    f.write(header_global)
```

---

### 2. Evaluate Method Enhancement (`serverbase.py` - `evaluate()` method)

**Purpose:** Compute local metrics and save them to appropriate result file based on evaluation stage.

**Code Location:** `serverbase.py`, lines 215-260

**Method Signature:**
```python
def evaluate(self, benign_clients, round_num=None, eval_stage='before_training', acc=None, loss=None):
```

**Parameters:**
- `benign_clients`: List of benign (non-adversarial) client IDs to evaluate
- `round_num`: Current round number (for labeling results)
- `eval_stage`: String indicating stage - `'before_training'` or `'after_training'`
- `acc`: Optional external accuracy list to append results
- `loss`: Optional external loss list to append results

**Logic Flow:**

```
Step 1: Collect Test Metrics from Benign Clients
├─ Call test_metrics(benign_clients)
├─ Returns: client IDs, num_samples, total_correct, total_auc
└─ Used to calculate test accuracy and AUC

Step 2: Collect Training Metrics from Benign Clients
├─ Call train_metrics(benign_clients)
├─ Returns: client IDs, num_samples, losses
└─ Used to calculate averaged training loss

Step 3: Calculate Aggregated Metrics
├─ test_acc = sum(correct) / sum(num_samples)
├─ test_auc = sum(auc) / sum(num_samples)
├─ test_std = standard_deviation of per-client accuracies
├─ train_loss = sum(losses) / sum(num_samples)
├─ accs = [accuracy_i / num_samples_i for each client]
└─ aucs = [auc_i / num_samples_i for each client]

Step 4: Update Internal Lists (if no external lists provided)
├─ If acc is None → append test_acc to self.rs_test_acc
├─ If loss is None → append train_loss to self.rs_train_loss
└─ Maintains historical records for final results

Step 5: Print Console Output
├─ Display all calculated metrics to console
└─ Provides real-time feedback during training

Step 6: Save Local Results to File
├─ Only if round_num is not None
├─ Format CSV line: "{round_num},{train_loss:.4f},{test_acc:.4f},{test_auc:.4f},{std_acc:.4f},{std_auc:.4f}\n"
├─ If eval_stage == 'before_training':
│  └─ Append to local_results_before_training_<timestamp>.txt
├─ If eval_stage == 'after_training':
│  └─ Append to local_results_after_training_<timestamp>.txt
└─ Use 'a' mode (append) to maintain all rounds

Step 7: Return Results
└─ Return (stats, train_loss) for further processing
```

**Code Snippet:**
```python
def evaluate(self, benign_clients, round_num=None, eval_stage='before_training', acc=None, loss=None):
    # Collect metrics from clients
    stats = self.test_metrics(benign_clients)
    stats_train = self.train_metrics(benign_clients)

    # Calculate aggregated metrics
    test_acc = sum(stats[2]) * 1.0 / sum(stats[1])
    test_auc = sum(stats[3]) * 1.0 / sum(stats[1])
    test_std = np.std([x / y if y != 0 else 0 for x, y in zip(stats[2], stats[1])])
    train_loss = sum(stats_train[2]) * 1.0 / sum(stats_train[1])
    accs = [a / n for a, n in zip(stats[2], stats[1])]
    aucs = [a / n for a, n in zip(stats[3], stats[1])]

    # Update internal lists if not provided externally
    if acc == None:
        self.rs_test_acc.append(test_acc)
        self.rs_test_std.append(test_std)
    else:
        acc.append(test_acc)

    if loss == None:
        self.rs_train_loss.append(train_loss)
    else:
        loss.append(train_loss)

    # Print metrics
    print("Averaged Train Loss: {:.4f}".format(train_loss))
    print("Averaged Test Accurancy: {:.4f}".format(test_acc))
    print("Averaged Test AUC: {:.4f}".format(test_auc))
    print("Std Test Accurancy: {:.4f}".format(np.std(accs)))
    print("Std Test AUC: {:.4f}".format(np.std(aucs)))
    
    # Save local results to appropriate file
    if round_num is not None:
        result_line = f"{round_num},{train_loss:.4f},{test_acc:.4f},{test_auc:.4f},{np.std(accs):.4f},{np.std(aucs):.4f}\n"
        if eval_stage == 'before_training':
            with open(self.local_before_results_file, 'a') as f:
                f.write(result_line)
        elif eval_stage == 'after_training':
            with open(self.local_after_results_file, 'a') as f:
                f.write(result_line)

    return stats, train_loss
```

---

### 3. Training Loop - Before Training Evaluation (`serverFedAA.py` - `train()` method)

**Purpose:** Evaluate the global model (after aggregation but before client training).

**Code Location:** `serverFedAA.py`, lines 65-75

**When Called:** BEFORE clients start local training in each round

**Logic:**
```
1. Global model is aggregated from previous round's client updates
2. Call evaluate() with eval_stage='before_training'
3. This measures how good the aggregated global model is
4. Results show: Does aggregation improve model?
5. Saved to: local_results_before_training_<timestamp>.txt
```

**Code:**
```python
self.evaluate(self.benign_clients, round_num=i, eval_stage='before_training')
```

**Timeline in Round:**
```
Round i Flow:
├─ Step 1: Aggregate global model (from round i-1 updates)
├─ Step 2: ✓ EVALUATE BEFORE TRAINING (eval_stage='before_training')
├─ Step 3: Send global model to all clients
├─ Step 4: Clients train locally
└─ Step 5: Evaluate after training (see next section)
```

---

### 4. Training Loop - After Training Evaluation (`serverFedAA.py` - `train()` method)

**Purpose:** Evaluate local models after clients have trained on aggregated global model.

**Code Location:** `serverFedAA.py`, lines 100-110

**When Called:** AFTER clients complete local training and before next aggregation

**Logic:**
```
1. All clients have trained on global model for local_epochs
2. Call evaluate() with eval_stage='after_training'
3. This measures: Did local training improve models?
4. Results show: How much do clients learn locally?
5. Saved to: local_results_after_training_<timestamp>.txt
```

**Code:**
```python
self.evaluate(self.benign_clients, round_num=i, eval_stage='after_training')
```

**Timeline in Round:**
```
Round i Flow (continued):
├─ Step 1: Aggregate global model
├─ Step 2: Evaluate before training
├─ Step 3: Send model to clients
├─ Step 4: Clients train locally
├─ Step 5: ✓ EVALUATE AFTER TRAINING (eval_stage='after_training')
└─ Step 6: Save global results (see next section)
```

---

### 5. Global Results Recording (`serverFedAA.py` - `train()` method)

**Purpose:** Record global model performance and training metrics.

**Code Location:** `serverFedAA.py`, lines 105-110

**When Called:** Immediately after local training evaluation, before next round preparation

**Logic Flow:**
```
Step 1: Calculate Global Test Accuracy
├─ Call self.test_server(i) 
├─ Evaluates global model on server's dedicated test dataset
└─ Returns: test_acc (accuracy of global model)

Step 2: Construct Global Result Line
├─ Round number: i
├─ Global test accuracy: from test_server(i)
├─ Reward: already computed in earlier evaluate call
├─ Train time: time.time() - train_time_begin
└─ Format: "{i},{global_test_acc:.4f},{reward:.4f},{train_time:.4f}\n"

Step 3: Write to Global Results File
├─ Open global_results_<timestamp>.txt in append mode ('a')
├─ Write CSV line
└─ Close file
```

**Code:**
```python
# Save global results
global_test_acc = self.test_server(i)
global_result_line = f"{i},{global_test_acc:.4f},{reward:.4f},{train_time - train_time_begin:.4f}\n"
with open(self.global_results_file, 'a') as f:
    f.write(global_result_line)
```

**Important Notes:**
- `test_server(i)` evaluates the global model on server's test data (NOT client data)
- This is different from `evaluate()` which uses benign client test data
- Global results are the "ground truth" of model performance
- Train time measures only the client training duration (not communication/aggregation)

---

## Complete Training Round Flow

Here's the complete sequence for each round:

```
═══════════════════════════════════════════════════════════════
ROUND i START
═══════════════════════════════════════════════════════════════

1. AGGREGATION PHASE
   ├─ Receive models from clients (from round i-1 training)
   └─ Aggregate into global model

2. ✓ BEFORE-TRAINING EVALUATION
   ├─ Call: evaluate(benign_clients, round_num=i, eval_stage='before_training')
   ├─ Evaluates: Global (aggregated) model on benign clients' test data
   ├─ Saves to: local_results_before_training_<timestamp>.txt
   └─ Output: test_acc_before, train_loss_before, test_auc_before, std_acc, std_auc

3. TRAINING PHASE
   ├─ Send global model to all clients
   ├─ Measure training start time: train_time_begin
   ├─ Each client:
   │  ├─ Trains locally for local_epochs
   │  ├─ Updates local model parameters
   │  └─ Adversarial clients may apply attacks here
   └─ Measure training end time: train_time

4. ✓ AFTER-TRAINING EVALUATION
   ├─ Call: evaluate(benign_clients, round_num=i, eval_stage='after_training')
   ├─ Evaluates: Local trained models on benign clients' test data
   ├─ Saves to: local_results_after_training_<timestamp>.txt
   └─ Output: test_acc_after, train_loss_after, test_auc_after, std_acc, std_auc

5. ✓ GLOBAL RESULTS RECORDING
   ├─ Call: test_server(i)
   ├─ Evaluates: Global model on server's dedicated test dataset
   ├─ Calculate reward metric
   ├─ Saves to: global_results_<timestamp>.txt
   └─ Output: Round i, Test Accuracy, Reward, Train Time

6. NEXT ROUND PREPARATION
   ├─ Get next state (parameter differences)
   ├─ Store experience in replay buffer
   ├─ Update DDPG agent
   └─ Move to round i+1

═══════════════════════════════════════════════════════════════
ROUND i END
═══════════════════════════════════════════════════════════════
```

---

## Data Saved in Each File

### Local Results Before Training
```csv
Round No,Train Loss,Test Accuracy,Test AUC,Std Test Accuracy,Std Test AUC
0,2.3045,0.6234,0.7123,0.0456,0.0534
1,2.1023,0.6512,0.7345,0.0423,0.0501
2,1.9834,0.6789,0.7567,0.0401,0.0478
...
```

**Meaning:**
- Train Loss: Average loss on clients' training data BEFORE training in this round
- Test Accuracy: Averaged accuracy of global model on clients' test data
- Test AUC: Averaged AUC of global model on clients' test data
- Std Test Accuracy: Standard deviation of per-client accuracies
- Std Test AUC: Standard deviation of per-client AUCs

**Interpretation:** Shows baseline performance after aggregation, before clients train.

### Local Results After Training
```csv
Round No,Train Loss,Test Accuracy,Test AUC,Std Test Accuracy,Std Test AUC
0,1.2345,0.7234,0.8123,0.0534,0.0612
1,1.0123,0.7512,0.8345,0.0501,0.0578
2,0.9834,0.7789,0.8567,0.0478,0.0545
...
```

**Meaning:**
- All metrics measured on LOCALLY TRAINED models
- Should show improvement compared to before training
- Larger differences = more effective local training

**Interpretation:** Shows improvement from local training. Comparison with "before_training" shows learning progress.

### Global Results
```csv
Round No,Test Accuracy,Reward,Train Time
0,0.6845,0.6845,45.2345
1,0.7123,0.7123,44.5678
2,0.7456,0.7456,43.8901
...
```

**Meaning:**
- Round No: Current round number
- Test Accuracy: Global model accuracy on SERVER's test dataset (ground truth)
- Reward: DDPG reward signal (same as test_accuracy in this implementation)
- Train Time: Time in seconds for all clients to complete local training

**Interpretation:** Primary performance metric. Shows convergence of global model. Not affected by benign vs adversarial clients.

---

## Key Differences Between Files

| Aspect | Before Training | After Training | Global |
|--------|-----------------|----------------|--------|
| **When Saved** | After aggregation, before training | After local training | After training, before next aggregation |
| **What Model** | Global aggregated model | Locally trained models | Global aggregated model |
| **Data Evaluated On** | Benign clients' test data | Benign clients' test data | Server's test data |
| **Purpose** | Baseline performance | Training effectiveness | Ground truth accuracy |
| **Expected Trend** | Should increase over rounds | Should increase faster | Main metric to track |
| **Affected by Attacks** | No (server model) | Yes (from benign clients) | No (server's own test data) |

---

## Metrics Explained

### Train Loss
- Averaged loss on clients' TRAINING data (not test data)
- Lower is better
- Shows: Are models fitting training data?

### Test Accuracy
- Averaged accuracy on clients' TEST data
- Higher is better
- Shows: How well do models generalize?

### Test AUC (Area Under Curve)
- ROC AUC for multi-class classification
- Values 0.0-1.0, higher is better
- Shows: Classification performance across all classes

### Std Test Accuracy / Std Test AUC
- Standard deviation of per-client accuracies/AUCs
- Lower is better (less variance = more uniform)
- Shows: Client fairness - do all clients benefit equally?

### Reward
- In FED_AA, reward = test accuracy on server data
- Used by DDPG agent to learn client selection policy
- Ranges 0.0-1.0

### Train Time
- Total time for all clients to complete local training
- In seconds
- Shows: Computational overhead

---

## File Access Methods

### Reading Results During Training
```python
# Results are appended in real-time
# You can read the files while training is ongoing
import pandas as pd

df_before = pd.read_csv('FedAA/Results/local_results_before_training_2026-02-05_14-30-45.txt')
df_after = pd.read_csv('FedAA/Results/local_results_after_training_2026-02-05_14-30-45.txt')
df_global = pd.read_csv('FedAA/Results/global_results_2026-02-05_14-30-45.txt')
```

### Analysis Example
```python
# Compare before and after training
improvement = df_after['Test Accuracy'] - df_before['Test Accuracy']
print(f"Average improvement per round: {improvement.mean():.4f}")

# Track global model convergence
print(f"Final global accuracy: {df_global['Test Accuracy'].iloc[-1]:.4f}")

# Identify fairness issues
print(f"Variance in test accuracy: {df_before['Std Test Accuracy'].mean():.4f}")
```

---

## Error Handling & Edge Cases

### Division by Zero
- If `sum(num_samples) == 0`, test metrics will fail
- This shouldn't happen in normal operation
- Check: Are benign clients being selected properly?

### File Write Failures
- If `Results/` directory is read-only, files won't be created
- Check: Directory permissions in `FedAA/`

### Missing Round Numbers
- If `evaluate()` called without `round_num` parameter, results won't be saved
- Always pass `round_num=i` in training loop

### Timestamp Collision
- Multiple runs starting at same second could overwrite files
- Solution: Timestamp uses HH-MM-SS format, very unlikely collision

---

## Summary

The result recording system provides **three complementary views** of federated learning progress:

1. **`local_results_before_training_*.txt`** - Shows aggregation quality
2. **`local_results_after_training_*.txt`** - Shows local learning effectiveness  
3. **`global_results_*.txt`** - Shows actual model performance (ground truth)

This multi-layered approach enables:
- ✓ Analysis of aggregation impact
- ✓ Measurement of local training effectiveness
- ✓ Tracking true model convergence
- ✓ Fairness evaluation across clients
- ✓ Computational overhead monitoring
- ✓ Debugging training issues

All results are saved in CSV format for easy analysis with pandas, matplotlib, or Excel.
