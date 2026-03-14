# EHAT Experiment Log

## Model Configuration
- Model: modern-125m (12L, 768d, RMSNorm, RoPE, QK-norm)
- Seq_len: 1024, bucket_exits: 4,8,12
- Baseline config: device_bs=64, total_bs=512, lr=0.0036, Muon, 5100 iters, warmdown=1450
- 4x H100 80GB GPUs

## Checkpoints (HuggingFace: verysweatydog/ehat)
| Checkpoint | Description | Val LM Loss |
|---|---|---|
| dense_baseline_step5000.pt | Pure LM baseline | 3.33 |
| phase_a1_frozen_step1000.pt | Stage A EHAT modules (frozen backbone) | 3.3173 (preserved) |
| stage_b_frozen_step2000.pt | Stage B modules (frozen backbone) | 3.3270 (preserved) |

## Run Results

### 1. Dense Baseline
- Final val loss: **3.3327**
- This is the reference for all subsequent experiments

### 2. Exit Dropout Only
- Pure LM loss ~0.06 higher than baseline at 2k steps
- Exit loss adds slight overhead to backbone optimization

### 3. Joint Training From Scratch (7 attempts, ALL FAILED)
Joint training of backbone + EHAT modules from random init consistently degrades LM quality:
- lambda_state=1.0 with MSE on 768-dim latents produces huge losses (250+)
- Even very small lambdas (state=0.001, spec=0.01) show widening gap vs baseline
- Aux losses fundamentally compete with LM gradient
- detach_aux_backbone causes aux losses to explode (no useful signal)

**Conclusion:** Following the ehat.txt phased training schedule is essential.

### 4. Phase A1: Frozen Backbone (Stage A)
- Config: frozen backbone from baseline checkpoint, lr=0.003, tf=1.0
- lambda_state=0.1, spec=0.2, self=0.1
- Val LM stays exactly at 3.3173 throughout (backbone frozen = no degradation)
- Val aux total: 30.9 -> 21.2 -> 20.7 (plateaued at ~1000 steps)
- Speed: ~900K tok/s (no backbone gradients)
- max_horizon=3 was used for this run

### 5. Phase A3: Unfreezing Backbone (FAILED)
Two attempts at unfreezing backbone from Phase A1 checkpoint:

**v2 (backbone_lr_factor=0.1):**
- Val LM: 3.26 -> 6.21 at step 250 (complete destabilization)

**v3 (backbone_lr_factor=0.01):**
- Val LM: 3.26 -> 3.31 (step 250) -> 3.67 (step 500)
- Slower destabilization but still degraded past baseline

**Conclusion:** Aux loss gradients flowing into backbone push representations away from LM objective, regardless of LR magnitude. The ehat.txt spec notes "if destabilization appears, revert to detached training." A true sg_kappa implementation with very small kappa (0.001) might work but hasn't been tested.

### 6. Stage B: Frozen Backbone (stage_b_no_packets)
- Config: frozen backbone from baseline, bs=32, activation_checkpointing, adamw, lr=0.003
- lambda_state=0.1, spec=0.2, self=0.1, ov=0.03, vert=0.1
- Val aux total: 239.7 -> 83.1 -> 72.5 -> 67.9 -> 66.1 -> 63.3 (2k steps)
- Val LM stays at 3.3270 throughout
- Higher total loss numbers vs Stage A due to more active loss components (context head, vertical transport)

## Key Findings

1. **Frozen backbone training works:** EHAT modules can be trained without degrading LM quality
2. **Unfreezing always destabilizes:** Even 0.01x backbone LR leads to LM degradation within 500 steps
3. **Phased approach from ehat.txt is correct:** must freeze backbone first, then very carefully unfreeze (if at all)
4. **Need draft quality evaluation:** aux losses decrease during training, but we haven't measured whether the drafters produce useful speculative tokens

## Future Plan

### Immediate Next Steps
1. **Build evaluation/inference script** to measure draft acceptance rate and early exit accuracy
2. **Try `stage_a_utility`** (frozen) - adds utility head for dynamic bucket selection
3. **Try `stage_b_full`** (frozen) - adds packets on top of stage_b_no_packets
4. **Longer frozen training** (5k+ steps) - current runs may not have fully converged

### Research Directions
5. **Implement true sg_kappa mechanism** for very weak gradient flow:
   ```python
   h_out = h.detach() + kappa * (h - h.detach())  # kappa ~ 0.001
   ```
   This allows the backbone to receive a tiny gradient signal without destabilizing.

6. **Stage C experiments** - event-driven hierarchy inspired by Schmidhuber's history compression:
   - Only unexpected inputs trigger events
   - Automatizer (backbone) predicts Chunker (event core) state
   - Dense event distillation first, then sparse student

7. **Scale to larger models** if 125M results are promising
