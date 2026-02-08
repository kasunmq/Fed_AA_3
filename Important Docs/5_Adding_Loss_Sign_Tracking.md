# Implementation Summary: Adding Loss Sign and Accuracy Sign Tracking

## Date: February 5, 2026
## Status: ✅ SUCCESSFULLY IMPLEMENTED

---

## Overview

Enhanced result tracking by adding **loss sign** (DECREASING/INCREASING/STABLE) to client-level data and **accuracy sign** to global results. This allows tracking metric trends across rounds to identify client improvement/degradation patterns and global convergence behavior.

---

## What Was Added

### **1. Client-Level Loss Sign Tracking**
Track whether each client's loss improved, worsened, or stayed stable between rounds.

**Old Format:**
```
Client No,Loss,Times Selected for Aggregation,Total Samples
0,0.4563,15,500
1,0.3892,18,500
```

**New Format:**
```
Client No,Loss,Loss Sign,Times Selected for Aggregation,Total Samples
0,0.4563,DECREASING,15,500
1,0.3892,INCREASING,18,500
2,0.5124,STABLE,12,500
3,0.6701,,14,500
```

**Sign Meanings:**
- `DECREASING` = Loss improved (current loss < previous loss)
- `INCREASING` = Loss worsened (current loss > previous loss)
- `STABLE` = Loss unchanged (current loss == previous loss)
- `` (empty) = First round (no previous data to compare)

---

### **2. Global Accuracy Sign Tracking**
Track whether global test accuracy improved or worsened between rounds.

**Old Format:**
```
Round No,Test Accuracy,Reward,Train Time
0,0.7643,0.9380,45.23
1,0.7705,0.9485,43.15
```

**New Format:**
```
Round No,Test Accuracy,Test Accuracy Sign,Reward,Train Time
0,0.7643,,0.9380,45.23
1,0.7705,INCREASING,0.9485,43.15
2,0.7698,DECREASING,0.9426,44.89
```

**Sign Meanings:**
- `INCREASING` = Accuracy improved (current > previous)
- `DECREASING` = Accuracy worsened (current < previous)
- `STABLE` = Accuracy unchanged (current == previous)
- `` (empty) = First round (no previous data to compare)

---

## Files Modified

### 1. **`serverbase.py`** - Base Server Class
**Changes:**
- Added `self.previous_client_losses = {}` initialization
- Added `self.previous_test_acc = None` initialization
- Added `calculate_sign()` helper method
- Modified `update_client_level_data()` to calculate and write loss signs
- Updated client-level CSV header to include "Loss Sign"
- Updated global results CSV header to include "Test Accuracy Sign"

**New Method: `calculate_sign(current, previous)`**
```python
def calculate_sign(self, current, previous):
    """
    Compare current vs previous value and return sign
    
    Returns:
    - 'DECREASING': current < previous (improvement)
    - 'INCREASING': current > previous (degradation)
    - 'STABLE': current == previous (no change)
    - '' (empty string): first round (no previous value)
    """
    if previous is None:
        return ""  # First round
    
    if current > previous:
        return "INCREASING"
    elif current < previous:
        return "DECREASING"
    else:
        return "STABLE"
```

**Modified Method: `update_client_level_data()`**
```python
def update_client_level_data(self, round_num):
    # ... get client losses
    
    # Calculate loss sign for each client
    for client in self.clients:
        current_loss = client_losses[client_id]
        previous_loss = self.previous_client_losses.get(client_id, None)
        loss_sign = self.calculate_sign(current_loss, previous_loss)
        
        # Write to file with loss sign
        # ...
    
    # Update previous losses for next round
    self.previous_client_losses = client_losses.copy()
```

---

### 2. **`serverFedAA.py`** - FedAA Algorithm
**Changes:**
- Calculate accuracy sign before writing global results
- Update `self.previous_test_acc` after each round

**Code Location:** Lines 112-120 in train() method
```python
# Save global results
global_test_acc = self.test_server(i)
acc_sign = self.calculate_sign(global_test_acc, self.previous_test_acc)
global_result_line = f"{i},{global_test_acc:.4f},{acc_sign},{reward:.4f},{train_time - train_time_begin:.4f}\n"
with open(self.global_results_file, 'a') as f:
    f.write(global_result_line)

# Update previous accuracy for next round
self.previous_test_acc = global_test_acc
```

---

### 3. **`serverFedAVG.py`** - FedAVG Algorithm
**Changes:**
- Same as serverFedAA.py
- Calculate accuracy sign before writing global results
- Update `self.previous_test_acc` after each round

---

### 4. **`serverFedCLF.py`** - FedCLF Algorithm
**Changes:**
- Same as serverFedAA.py
- Calculate accuracy sign before writing global results
- Update `self.previous_test_acc` after each round

---

## Output Examples

### **Client-Level Data File** (After Round 2)
```
Client No,Loss,Loss Sign,Times Selected for Aggregation,Total Samples
0,0.3892,DECREASING,8,500
1,0.4125,INCREASING,6,500
2,0.3567,DECREASING,7,500
3,0.5234,STABLE,5,500
4,0.3456,DECREASING,9,500
5,0.4789,INCREASING,6,500
```

**Interpretation:**
- Clients 0, 2, 4 are improving (DECREASING)
- Clients 1, 5 are degrading (INCREASING)
- Client 3 is stable

### **Global Results File** (After Round 3)
```
Round No,Test Accuracy,Test Accuracy Sign,Reward,Train Time
0,0.7643,,0.9380,45.23
1,0.7705,INCREASING,0.9485,43.15
2,0.7698,DECREASING,0.9426,44.89
3,0.7821,INCREASING,0.9512,42.67
```

**Interpretation:**
- Round 0→1: Accuracy improved
- Round 1→2: Accuracy declined
- Round 2→3: Accuracy improved again

---

## Key Features

✅ **Client-Level Insights:**
- Identify which clients are improving vs. degrading
- Spot consistently problematic clients (always INCREASING)
- Recognize converged clients (STABLE)

✅ **Global Convergence Tracking:**
- Monitor if overall accuracy is improving
- Detect convergence plateaus (STABLE)
- Identify training reversals (DECREASING)

✅ **Backward Compatibility:**
- Works with all three algorithms (FedAVG, FedAA, FedCLF)
- Empty sign for Round 0 (no disruption)
- Existing code structure unchanged

✅ **Scope: Global Comparison**
- Comparisons across all rounds (Round 0→1, 1→2, 2→3, etc.)
- Maintained globally throughout training
- Not reset per episode

---

## CSV Headers Updated

### **Client-Level File** (from serverbase.py)
**Old:**
```
Client No,Loss,Times Selected for Aggregation,Total Samples
```

**New:**
```
Client No,Loss,Loss Sign,Times Selected for Aggregation,Total Samples
```

### **Global Results File** (from serverbase.py)
**Old:**
```
Round No,Test Accuracy,Reward,Train Time
```

**New:**
```
Round No,Test Accuracy,Test Accuracy Sign,Reward,Train Time
```

---

## Implementation Details

### **How Loss Sign Works**

**Round 0:**
- `self.previous_client_losses = {}` (empty dictionary)
- `calculate_sign(loss, None)` returns "" (empty)
- File: `Client 0,0.4563,,15,500`

**Round 1:**
- Read losses from Round 0
- `self.previous_client_losses = {0: 0.4563, 1: 0.3892, ...}`
- `calculate_sign(0.4125, 0.4563)` → "DECREASING" (improved)
- File: `Client 0,0.4125,DECREASING,8,500`

**Round 2:**
- `self.previous_client_losses = {0: 0.4125, 1: 0.4005, ...}`
- `calculate_sign(0.4789, 0.4125)` → "INCREASING" (worsened)
- File: `Client 0,0.4789,INCREASING,9,500`

### **How Accuracy Sign Works**

**Round 0:**
- `self.previous_test_acc = None`
- `calculate_sign(0.7643, None)` returns "" (empty)
- File: `0,0.7643,,0.9380,45.23`

**Round 1:**
- `self.previous_test_acc = 0.7643`
- `calculate_sign(0.7705, 0.7643)` → "INCREASING" (improved)
- Update: `self.previous_test_acc = 0.7705`
- File: `1,0.7705,INCREASING,0.9485,43.15`

**Round 2:**
- `self.previous_test_acc = 0.7705`
- `calculate_sign(0.7698, 0.7705)` → "DECREASING" (worsened)
- Update: `self.previous_test_acc = 0.7698`
- File: `2,0.7698,DECREASING,0.9426,44.89`

---

## Data Flow

```
Training Flow with Sign Tracking:

Round 0:
├─ Initialize: previous_client_losses = {}, previous_test_acc = None
├─ Train clients
├─ Calculate losses for all clients
├─ calculate_sign(loss, None) → "" (empty)
├─ Write: "Client 0,0.4563,,15,500"
├─ Update: previous_client_losses = {0: 0.4563, ...}
├─ Calculate global accuracy: 0.7643
├─ calculate_sign(0.7643, None) → "" (empty)
├─ Write: "0,0.7643,,0.9380,45.23"
└─ Update: previous_test_acc = 0.7643

Round 1:
├─ Train clients
├─ Calculate losses: {0: 0.4125, 1: 0.3892, ...}
├─ calculate_sign(0.4125, 0.4563) → "DECREASING"
├─ Write: "Client 0,0.4125,DECREASING,8,500"
├─ Update: previous_client_losses = {0: 0.4125, ...}
├─ Calculate global accuracy: 0.7705
├─ calculate_sign(0.7705, 0.7643) → "INCREASING"
├─ Write: "1,0.7705,INCREASING,0.9485,43.15"
└─ Update: previous_test_acc = 0.7705

Round 2+: Continue same pattern...
```

---

## Testing Recommendations

### **Quick Validation**
```bash
# Run a quick FedAVG test
python main.py -algo FedAVG -data mnist -gr 5 -nc 50 -an 5

# Check client_level_data_*.txt
# Should see: empty sign in Round 0, DECREASING/INCREASING/STABLE in Round 1+

# Check global_results_*.txt
# Should see: empty sign in Round 0, INCREASING/DECREASING/STABLE in Round 1+
```

### **Verify Correctness**
1. Round 0 should have empty signs for all metrics
2. Round 1+ should have non-empty signs
3. Signs should follow the loss/accuracy values (if accuracy increases, sign is INCREASING)
4. All three algorithms (FedAVG, FedAA, FedCLF) should have this functionality

### **Check Output Format**
```bash
# View client-level data
head /path/to/Results/client_level_data_*.txt

# Expected output:
# Client No,Loss,Loss Sign,Times Selected for Aggregation,Total Samples
# 0,0.4563,,15,500
# 1,0.3892,DECREASING,18,500

# View global results
head /path/to/Results/global_results_*.txt

# Expected output:
# Round No,Test Accuracy,Test Accuracy Sign,Reward,Train Time
# 0,0.7643,,0.9380,45.23
# 1,0.7705,INCREASING,0.9485,43.15
```

---

## Backup Information

**Files Backed Up:**
- `/Original Files/Before_5_Adding_Loss_Sign/serverbase.py`
- `/Original Files/Before_5_Adding_Loss_Sign/serverFedAA.py`
- `/Original Files/Before_5_Adding_Loss_Sign/serverFedAVG.py`
- `/Original Files/Before_5_Adding_Loss_Sign/serverFedCLF.py`

**Why these files:**
- All modified to add sign tracking functionality

---

## Code Statistics

| Metric | Value |
|--------|-------|
| Files modified | 4 (serverbase.py, serverFedAA.py, serverFedAVG.py, serverFedCLF.py) |
| New method added | 1 (calculate_sign) |
| Methods modified | 5 (1 in serverbase.py, 1 in each server class) |
| Lines of code added | ~50 |
| CSV headers updated | 2 |
| New tracking variables | 2 (previous_client_losses, previous_test_acc) |

---

## Benefits

### **For Analysis:**
- ✅ Identify clients with consistent improvement
- ✅ Spot clients with consistent degradation
- ✅ Monitor global convergence trends
- ✅ Detect training instability

### **For Research:**
- ✅ Compare client behavior across algorithms
- ✅ Analyze impact of client selection on individual client improvement
- ✅ Track Byzantine client detection (consistently INCREASING clients)
- ✅ Study convergence patterns

### **For Debugging:**
- ✅ Quick visual inspection of metric trends
- ✅ Identify rounds where performance dropped
- ✅ Track client-level training quality

---

## Next Steps

1. ✅ Implementation complete
2. 📋 Run tests with all three algorithms
3. 📊 Analyze output files for sign values
4. 🔍 Verify signs align with actual metric values
5. 📈 Use signs in visualization/analysis scripts

---

## Notes

- **Round 0 Design:** Empty sign (not `---` or `FIRST`) to maintain CSV readability
- **Comparison Scope:** Global across all rounds (no episode-level reset)
- **Accuracy Sign Only:** Reward and Train Time signs not tracked (accuracy-only tracking as specified)
- **All Algorithms:** FedAVG, FedAA, and FedCLF all have sign tracking capability
- **Backward Compatible:** Files maintain same structure, just additional column with values

✅ **IMPLEMENTATION COMPLETE AND READY FOR TESTING**

---

## Summary

✅ Added DECREASING/INCREASING/STABLE sign tracking to client losses  
✅ Added DECREASING/INCREASING/STABLE sign tracking to global accuracy  
✅ Empty signs for Round 0 (no previous data)  
✅ Global comparison scope across all rounds  
✅ Implemented in all three algorithm classes  
✅ Backup files created  
✅ Comprehensive documentation provided  

**The system is now enhanced with metric trend tracking for deeper analysis and insights.**
