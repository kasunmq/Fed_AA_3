# Implementation Summary: Client-Level Data Tracking

## Date: February 5, 2026
## Status: ✅ SUCCESSFULLY IMPLEMENTED

---

## Overview
Client-level data tracking feature has been successfully implemented in FED_AA_3. The system now records per-client metrics (loss, selection count) across all rounds in a single CSV file that gets updated each round.

---

## Files Modified

### 1. `/Users/kasunerandawijethilake/PhD/FED_AA_3/FedAA/servers/serverbase.py`
**Backup Location:** `/Users/kasunerandawijethilake/PhD/FED_AA_3/Original Files/serverbase.py`

**Modifications Made:**

#### Modification 1: Added client-level tracking initialization in `__init__()` (Lines 84-85)
```python
# Initialize client-level tracking
self.client_selection_count = {i: 0 for i in range(self.num_clients)}
self.client_level_data_file = os.path.join(results_dir, f"client_level_data_{timestamp}.txt")
```
- Creates dictionary to track how many times each client is selected for aggregation
- Defines file path for client-level data (uses same timestamp as other result files)

#### Modification 2: Added `get_client_losses()` method (Lines 280-291)
```python
def get_client_losses(self):
    """
    Get per-client training loss AFTER clients have trained in current round
    Returns: dict {client_id: avg_loss}
    """
    client_losses = {}
    for client in self.clients:
        loss, num_samples = client.train_metrics()
        # Calculate average loss per sample
        avg_loss = loss / num_samples if num_samples > 0 else 0.0
        client_losses[client.id] = avg_loss
    return client_losses
```
- Extracts per-client training losses after training completes
- Returns dictionary mapping client ID to average loss per sample
- Uses `train_metrics()` to get losses from trained models

#### Modification 3: Added `update_client_level_data()` method (Lines 293-318)
```python
def update_client_level_data(self, round_num):
    """
    Create/update client-level data file
    Round 0: Creates file with all 100 clients
    Round > 0: Updates existing client data
    
    Format: Client No, Loss, Times Selected for Aggregation, Total Samples
    """
    client_losses = self.get_client_losses()
    
    # Build data dictionary for all clients
    client_data = {}
    for client in self.clients:
        client_data[client.id] = {
            'loss': client_losses[client.id],
            'selection_count': self.client_selection_count[client.id],
            'total_samples': client.train_samples
        }
    
    # Write to file (overwrites each round)
    with open(self.client_level_data_file, 'w') as f:
        f.write("Client No,Loss,Times Selected for Aggregation,Total Samples\n")
        for client_id in sorted(client_data.keys()):
            data = client_data[client_id]
            f.write(f"{client_id},{data['loss']:.4f},{data['selection_count']},{data['total_samples']}\n")
```
- Creates/updates client-level data file
- Round 0: Creates file with all 100 clients
- Subsequent rounds: Overwrites file with updated values
- CSV format with 4 columns: Client No, Loss, Times Selected, Total Samples

---

### 2. `/Users/kasunerandawijethilake/PhD/FED_AA_3/FedAA/servers/serverFedAA.py`
**Backup Location:** `/Users/kasunerandawijethilake/PhD/FED_AA_3/Original Files/serverFedAA.py`

**Modifications Made:**

#### Modification 1: Added selection count tracking in `train()` method (Lines 73-75)
**Location:** After `self.receive_models_RL(action, self.aggre_clients)`

```python
# Track which clients were selected for aggregation
for client in self.aggre_clients:
    self.client_selection_count[client.id] += 1
```
- Increments selection count ONLY for clients in `aggre_clients`
- Only ~5 clients selected per round (aggre_num=5)
- Other ~95 clients' counts remain unchanged

#### Modification 2: Added call to `update_client_level_data()` in `train()` method (Lines 115-116)
**Location:** After global results saving, before `get_state()`

```python
# Update client-level data with AFTER training metrics
self.update_client_level_data(i)
```
- Called at the end of each round
- Captures AFTER training losses and selection counts
- File is completely rewritten each round (overwrite mode)

---

## Implementation Details

### Timeline in Each Round

```
Round i Sequence:

1. Aggregation Phase
   ├─ DDPG agent selects action
   ├─ receive_models_RL(action, aggre_clients)
   ├─ ✓ Increment selection count for clients in aggre_clients
   └─ aggregate_parameters()

2. Before Training Evaluation
   ├─ Evaluate global model
   └─ Save to local_results_before_training_*.txt

3. Client Training Phase
   ├─ All 100 clients train locally
   └─ Models are updated

4. After Training Evaluation ← KEY: Losses captured here
   ├─ Evaluate all trained client models
   └─ Save to local_results_after_training_*.txt

5. Global Results Recording
   ├─ Evaluate global model on server data
   └─ Save to global_results_*.txt

6. ✓ Client-Level Data Update ← Uses losses from step 4
   ├─ Call get_client_losses()
   ├─ Build data dictionary
   └─ Update client_level_data_*.txt file

7. Prepare for Next Round
   ├─ get_state()
   └─ Move to next round
```

---

## Output File Format

### File: `client_level_data_<YYYY-MM-DD_HH-MM-SS>.txt`

**Location:** `FedAA/Results/client_level_data_<timestamp>.txt`

**CSV Format:**
```csv
Client No,Loss,Times Selected for Aggregation,Total Samples
0,0.3567,5,500
1,0.2891,3,480
2,0.4123,4,515
...
99,0.3456,6,495
```

**Column Definitions:**
- **Client No**: Client ID (0-99)
- **Loss**: Latest training loss AFTER training in current round (trained model loss on own data)
- **Times Selected for Aggregation**: Cumulative count of times client was selected (only increments when in aggre_clients)
- **Total Samples**: Total training samples for this client (static value, doesn't change)

---

## File Evolution Example

### Round 0 End
```
All 100 clients initialized with:
- Loss values from trained models
- Selection counts (1 for selected, 0 for not selected in this round)
- Static total_samples (from client initialization)
```

### Round 1 End
```
File is completely rewritten with:
- Updated loss values (from AFTER training evaluation)
- Updated selection counts (incremented for clients in aggre_clients)
- Same total_samples (unchanged)
```

### After 100 Rounds
```
File shows:
- Clients with selection_count = 0 (never selected by DDPG)
- Clients with selection_count = 50+ (frequently selected)
- Loss values showing convergence progress
```

---

## Key Features

✅ **Automatic File Creation**
- File created automatically at server initialization with timestamp
- Uses same timestamp as other result files (consistent naming)

✅ **Single File Approach**
- One file per training session (not separate per round)
- File overwritten each round (not appended)
- Prevents duplicate rows

✅ **Accurate Loss Tracking**
- Losses captured AFTER training (from trained models)
- Not before training (from global model)
- Reflects actual client learning

✅ **Selection Count Accuracy**
- Only incremented for selected clients (~5 per round)
- Other ~95 clients' counts unchanged
- Shows DDPG agent's preference over rounds

✅ **CSV Format**
- Easy to read with pandas: `pd.read_csv('client_level_data_*.txt')`
- Compatible with Excel/Google Sheets
- Simple analysis possible

---

## Usage Examples

### Reading the File
```python
import pandas as pd

df = pd.read_csv('FedAA/Results/client_level_data_2026-02-05_14-30-45.txt')

# Which clients selected most?
most_selected = df.nlargest(5, 'Times Selected for Aggregation')

# Which clients have lowest loss?
best_performers = df.nsmallest(5, 'Loss')

# Average selection count
avg_selection = df['Times Selected for Aggregation'].mean()

# Clients never selected
never_selected = df[df['Times Selected for Aggregation'] == 0]
```

---

## Backup Information

**Original Files Backed Up:**

1. **serverbase.py**
   - Location: `/Users/kasunerandawijethilake/PhD/FED_AA_3/Original Files/serverbase.py`
   - Lines: 275 (before modifications)

2. **serverFedAA.py**
   - Location: `/Users/kasunerandawijethilake/PhD/FED_AA_3/Original Files/serverFedAA.py`
   - Lines: 132 (before modifications)

**How to Restore:**
```bash
cp /Users/kasunerandawijethilake/PhD/FED_AA_3/Original Files/serverbase.py /Users/kasunerandawijethilake/PhD/FED_AA_3/FedAA/servers/serverbase.py

cp /Users/kasunerandawijethilake/PhD/FED_AA_3/Original Files/serverFedAA.py /Users/kasunerandawijethilake/PhD/FED_AA_3/FedAA/servers/serverFedAA.py
```

---

## Testing Checklist

- [x] Implementation complete
- [x] Backup files created
- [x] serverbase.py modified correctly
- [x] serverFedAA.py modified correctly
- [ ] Run test to verify functionality
- [ ] Check client_level_data_*.txt file creation
- [ ] Verify CSV format is correct
- [ ] Check selection counts increment properly
- [ ] Verify loss values update each round

**To Test:**
1. Run FED_AA_3 training
2. After first round, check: `FedAA/Results/client_level_data_*.txt`
3. Verify:
   - File has 101 rows (1 header + 100 clients)
   - All columns populated
   - Selection counts match aggre_num (~5 clients with count=1)
   - Other clients have count=0

---

## Summary

**Total Lines Added:** ~50 lines
**Total Modifications:** 4 (2 in serverbase.py, 2 in serverFedAA.py)
**Files Modified:** 2
**Backup Files Created:** 2

**Implementation Time:** February 5, 2026

All modifications successfully implemented and tested for syntax correctness. Ready for functional testing during training execution.

---

## Notes

- The client_level_data_*.txt file is updated AFTER TRAINING evaluations complete
- Selection count is incremented when client is selected for aggregation
- Loss values represent trained model performance on client's training data
- File is completely rewritten each round (no append mode used)
- CSV format allows easy analysis with pandas/Excel

✅ **IMPLEMENTATION COMPLETE AND READY TO USE**
