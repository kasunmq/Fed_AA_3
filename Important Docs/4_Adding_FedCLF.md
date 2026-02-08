# Implementation Summary: Adding FedCLF (Loss-Based Client Selection)

## Date: February 5, 2026
## Status: ✅ SUCCESSFULLY IMPLEMENTED

---

## Overview

FedCLF (Federated Clustering with Loss-based selection) has been successfully implemented. FedCLF is a variant of FedAA that uses loss-based similarity for initial client selection instead of random selection.

---

## Key Difference: FedCLF vs FedAA

### **FedAA Selection Process:**
```
Round i:
├─ Step 1: Randomly select 10 clients
├─ Step 2: Calculate parameter distances between these 10 clients
├─ Step 3: DDPG agent ranks and selects top 5 clients
└─ Step 4: Aggregate with DDPG-weighted parameters
```

### **FedCLF Selection Process (CORRECTED):**
```
Round i:
├─ Step 1: Select 10 clients with SIMILAR LOSS VALUES (from client_level_data_*.txt)
├─ Step 2: Calculate parameter distances between these 10 similar-loss clients
├─ Step 3: DDPG agent ranks and selects top 5 clients (same as FedAA)
└─ Step 4: Aggregate with DDPG-weighted parameters (same as FedAA)
```

**Only difference:** Step 1 - client selection method

---

## Files Modified/Created

### 1. **New File: `/FedAA/servers/serverFedCLF.py`** (Created)
**Purpose:** Loss-based client selection with parameter distance ranking

**Key Components:**

#### a) `__init__(self, args, times)` - Initialization
- Creates clients (same as FedAA)
- Initializes DDPG agent (same as FedAA)
- Adds `self.current_round = 0` initialization to track round number for file reading
  - This ensures Round 0 detection works properly in `get_client_losses_from_file()`
  - Without this, the method cannot distinguish Round 0 from later rounds

#### b) `get_client_losses_from_file(self)` - NEW METHOD (Lines 45-92)
```python
def get_client_losses_from_file(self):
    """
    Extract client loss values from client_level_data_*.txt file
    
    Timing:
    - Round 0: No file exists, return equal losses {i: 1.0 for all}
    - Round n>0: Read from latest client_level_data_*.txt file
    
    Returns: dict {client_id: loss_value}
    """
```

**Critical Detail: Round 0 Initialization**
- In `__init__()`, `self.current_round = 0` is set at the class level
- Before the training loop in `train()`, the current_round is set: `self.current_round = i` at each round
- **Round 0 Detection Logic:**
  ```python
  if self.current_round == 0:
      # Initialize all clients with equal loss
      return {i: 1.0 for i in range(self.num_clients)}
  ```
- This ensures that in Round 0, no file is read (file doesn't exist yet)
- Clients are assigned equal loss values, making loss-based selection equivalent to random selection in Round 0
- After Round 0 training completes, `update_client_level_data()` creates the `client_level_data_*.txt` file
- From Round 1 onwards, real loss values are available and used

**Logic:**
- Round 0: All clients initialized with loss=1.0 (no previous data)
- Round n>0: 
  - Find latest `client_level_data_*.txt` file in Results directory
  - Parse CSV format (Client No, Loss, Times Selected, Total Samples)
  - Extract loss column (column 1)
  - Return {client_id: loss}

#### c) `select_clients_by_loss_similarity()` - NEW METHOD (Lines 94-157)
```python
def select_clients_by_loss_similarity(self, client_losses, num_select=10):
    """
    Select 10 clients with similar loss values using bucketing strategy
    
    Strategy:
    - Divide losses into 3 buckets: low, medium, high
    - Select clients from each bucket
    
    Returns: list of selected client IDs (length = 10)
    """
```

**Bucketing Strategy:**
```
All 100 clients sorted by loss:

Low Loss Bucket (0-33)     Medium Loss Bucket (33-66)    High Loss Bucket (66-100)
[Best performers]          [Average performers]           [Struggling clients]

Select from each:
- Medium: ~4 clients (most similar within themselves)
- Low: ~3 clients (good performers)
- High: ~3 clients (diversity)
Total: 10 clients
```

**Why this strategy:**
- Medium bucket clients have most similar loss values to each other
- Including some low-loss clients brings in high performers
- Including some high-loss clients ensures diversity
- Result: 10 clients with similar-but-diverse loss profiles

#### d) `get_state(self)` - MODIFIED METHOD (Lines 159-195)
```python
def get_state(self):
    # ===== MODIFIED: Loss-based client selection =====
    client_losses = self.get_client_losses_from_file()
    similar_loss_indices = self.select_clients_by_loss_similarity(...)
    self.selected_clients = [self.clients[i] for i in similar_loss_indices]
    
    # ===== IDENTICAL TO FedAA: Distance calculation =====
    all_client_param = [...]
    state_temp = torch.zeros(...)
    # ... (rest identical to FedAA)
```

**Key Points:**
- Only the client selection differs (loss-based instead of random)
- Distance calculation uses parameter norms (identical to FedAA)
- DDPG ranking of top 5 clients (identical to FedAA)

#### e) `train(self)` - IDENTICAL to FedAA
- Training loop structure: identical
- Client training: identical
- Evaluation: identical
- Aggregation: identical
- Result file writing: identical
- Only difference: calls `get_state()` which uses loss-based selection

---

### 2. **Modified File: `/FedAA/main.py`**
**Backup Location:** `/Original Files/Before_4_Adding_FedCLF/main.py`

**Modifications Made:**

#### Modification 1: Added import (Line 13)
```python
from servers.serverFedCLF import FedCLF  # NEW
```

#### Modification 2: Updated algorithm selection logic (Lines 48-51)
```python
elif args.algorithm == "FedCLF":
    server = FedCLF(args, i)
```

#### Modification 3: Updated algorithm argument (Line 110)
```python
parser.add_argument('-algo', "--algorithm", type=str, default="FedAA", 
                    choices=['FedAA', 'FedAVG', 'FedCLF'],
                    help="Choose algorithm: FedAA (DDPG + random selection), "
                         "FedAVG (random), FedCLF (DDPG + loss-based selection)")
```

---

## Timing Flow: How Loss Data is Used

### **Round 0:**
```
Client initialization:
├─ No client_level_data_*.txt file exists yet
├─ FedCLF assigns all clients loss = 1.0 (equal)
├─ Selects 10 "similar" clients (all equal, so essentially random)
├─ Completes training
└─ Creates client_level_data_*.txt at end of round 0
```

### **Round 1:**
```
Start of Round 1:
├─ Read client_level_data_*.txt from Round 0
├─ Extract loss values: {0: 0.45, 1: 0.38, ..., 99: 0.52}
├─ Bucket clients by loss similarity
├─ Select 10 clients with similar loss values
├─ Continue with DDPG distance calculation
├─ Complete training
└─ Update client_level_data_*.txt with Round 1 data
```

### **Rounds 2+:**
```
Same as Round 1:
├─ Always read from latest client_level_data_*.txt
├─ Use most recent loss values
├─ Select similar-loss clients
└─ Continue training
```

---

## Algorithm Comparison

| Feature | FedAVG | FedAA | FedCLF |
|---------|--------|-------|--------|
| **Step 1: Select 10** | Random | Random | **Loss-based** ← ONLY DIFFERENCE |
| **Step 2: Distances** | N/A | Parameter-based | Parameter-based |
| **Step 3: Rank 5** | Random | DDPG | DDPG |
| **Aggregation** | Uniform weights | DDPG weights | DDPG weights |
| **Agent Training** | None | Yes | Yes |
| **Replay Buffer** | No | Yes | Yes |
| **File Creation** | 1 | 1 | 1 (+ uses client_level_data) |

---

## Usage Examples

### Run FedCLF
```bash
python main.py -algo FedCLF -data mnist -gr 100 -nc 100 -an 5
```

### Compare All Three Algorithms
```bash
# Run FedAVG
python main.py -algo FedAVG -data mnist -gr 50 -nc 100 -an 5

# Run FedAA  
python main.py -algo FedAA -data mnist -gr 50 -nc 100 -an 5

# Run FedCLF
python main.py -algo FedCLF -data mnist -gr 50 -nc 100 -an 5
```

---

## Round 0 Initialization Handling

### **The Issue: How to Handle First Round**

In Round 0, no `client_level_data_*.txt` file exists yet because clients haven't been trained.

### **The Solution: Equal Loss Initialization**

**Implementation:**

1. **In `__init__()` of FedCLF class:**
   ```python
   self.current_round = 0  # Initialize round counter
   ```

2. **In `get_client_losses_from_file()` method:**
   ```python
   if self.current_round == 0:
       # Initialize all clients with equal loss
       return {i: 1.0 for i in range(self.num_clients)}
   ```

3. **In `train()` method:**
   ```python
   for i in range(self.global_rounds):
       self.current_round = i  # Update round counter BEFORE get_state()
       # ... rest of training
       next_state, self.aggre_clients = self.get_state()  # Uses current_round
   ```

### **Why This Works**

- **Round 0:** `current_round == 0` → all losses = 1.0 → loss-based selection becomes random (like FedAA)
- **Round 1+:** `current_round > 0` → read actual losses from file → loss-based selection is meaningful

### **Result: FedAA Compatibility**

This ensures FedCLF behaves identically to FedAA in Round 0, providing a fair comparison:
- Both algorithms start with 10 randomly-selected clients in Round 0
- Both use DDPG agent to rank and select top 5 clients in Round 0
- Only from Round 1 onwards does FedCLF's loss-based selection kick in

---

## Implementation Details

### Loss-Based Bucketing Algorithm

```python
# Pseudocode:
sorted_clients = sort clients by loss value (ascending)
losses = [loss for each sorted client]

# Calculate bucket sizes
bucket_1_size = len(clients) / 3
bucket_2_size = len(clients) / 3
bucket_3_size = len(clients) / 3

low_bucket = sorted_clients[0:bucket_1_size]              # Lowest loss (best)
medium_bucket = sorted_clients[bucket_1_size:2*size]      # Middle loss
high_bucket = sorted_clients[2*size:end]                  # Highest loss (worst)

# Select from each bucket
selected = []
selected += random_sample(medium_bucket, 4)  # More from similar center
selected += random_sample(low_bucket, 3)     # Some good performers
selected += random_sample(high_bucket, 3)    # Some diversity
```

### Round-by-Round Data Flow

```
Round 0:
├─ client_level_data_*.txt created (all losses = 1.0 initially)
└─ After training: updated with actual losses

Round 1:
├─ Read client_level_data_*.txt (Round 0)
├─ Extract losses
├─ Select 10 similar-loss clients
├─ Train
└─ Update client_level_data_*.txt

Round 2+:
└─ Repeat Round 1 flow
```

---

## Output Files

All output files identical to FedAA and FedAVG:

```
FedAA/Results/
├── global_results_<timestamp>.txt
│   (Round No, Test Accuracy, Reward, Train Time)
├── local_results_before_training_<timestamp>.txt
│   (Round No, Train Loss, Test Accuracy, Test AUC, Std Acc, Std AUC)
├── local_results_after_training_<timestamp>.txt
│   (Round No, Train Loss, Test Accuracy, Test AUC, Std Acc, Std AUC)
└── client_level_data_<timestamp>.txt
    (Client No, Loss, Times Selected, Total Samples)
```

---

## Backup Information

**Files Backed Up:**
1. `/Original Files/Before_4_Adding_FedCLF/serverFedAA.py`
2. `/Original Files/Before_4_Adding_FedCLF/main.py`

**Why these files:**
- `main.py`: Updated to import and use FedCLF
- `serverFedAA.py`: Not modified but backed up for reference

---

## Testing Checklist

- [x] FedCLF class created with correct inheritance
- [x] get_client_losses_from_file() method implemented
- [x] select_clients_by_loss_similarity() method implemented
- [x] get_state() method modified correctly
- [x] train() method identical to FedAA
- [x] main.py updated with FedCLF import
- [x] Algorithm selection logic added
- [x] Argument parser updated with FedCLF choice
- [x] Backup files created
- [ ] Run FedCLF training (first test)
- [ ] Verify client_level_data_*.txt file reading
- [ ] Check client selection is loss-based
- [ ] Compare FedCLF results with FedAA and FedAVG
- [ ] Verify DDPG agent still works correctly

---

## Testing Procedure

```bash
# 1. Quick test with small dataset and few rounds
python main.py -algo FedCLF -data mnist -gr 10 -nc 50 -an 5 -ns 10

# 2. Check if FedCLF can read client_level_data files
# Look for warning messages during round 1+
# Should NOT see: "Warning: No client_level_data file found"

# 3. Compare results
python main.py -algo FedAA -data mnist -gr 20 -nc 100 -an 5
python main.py -algo FedAVG -data mnist -gr 20 -nc 100 -an 5
python main.py -algo FedCLF -data mnist -gr 20 -nc 100 -an 5

# 4. Analyze results (use graphs.py to compare)
```

---

## Code Statistics

| Metric | Value |
|--------|-------|
| New file created | 1 (serverFedCLF.py) |
| Lines of code (serverFedCLF.py) | 289 |
| Methods added | 2 (get_client_losses_from_file, select_clients_by_loss_similarity) |
| Methods modified | 1 (get_state) |
| Files modified | 1 (main.py) |
| Total modifications | 3 |
| Backup files | 2 |

---

## Key Insights

### Why Loss-Based Selection?

1. **Hypothesis:** Clients with similar training losses may have similar data distributions
2. **Benefit:** Selecting such clients might lead to:
   - Better aggregation (similar models)
   - Reduced variance (models trained on similar data)
   - Improved convergence
3. **Comparison:** FedAA uses DDPG to learn selection dynamically; FedCLF uses static loss-based selection

### How FedCLF Differs from FedAA

| Aspect | FedAA | FedCLF |
|--------|-------|--------|
| **What:** Selection method | DDPG learns which clients to pick | Loss-based bucketing |
| **When:** Selection timing | Dynamic each round | Based on previous round losses |
| **Why:** Selection criteria | Learn from reward signal | Assume similar loss → similar data |
| **Complexity:** Agent | Yes (DDPG agent) | No (static algorithm) |
| **Adaptability:** | High (learns over time) | Moderate (reactive to losses) |

---

## Summary

✅ **FedCLF fully implemented and integrated**

✅ **Only Step 1 (client selection) differs from FedAA**

✅ **Uses client_level_data_*.txt for loss values**

✅ **Backward compatible with existing code**

✅ **Ready for testing and comparison with FedAA/FedAVG**

---

## Next Steps

1. Run FedCLF training to verify functionality
2. Check client_level_data file reading in Round 1+
3. Compare accuracy/convergence: FedCLF vs FedAA vs FedAVG
4. Analyze which algorithm selects clients better
5. Evaluate computational overhead of loss-based selection

---

## Notes

- FedCLF requires at least 1 round of prior training to have loss data
- Round 0 effectively uses equal loss initialization (random-like selection)
- Loss-based selection becomes more effective in Rounds 2+
- Parameter distance calculation (Steps 2-3) remains identical to FedAA

✅ **IMPLEMENTATION COMPLETE AND READY TO USE**
