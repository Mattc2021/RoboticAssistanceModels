# Seeing-Eye Rover — model card

Research prototype for supervised household object-finding assistance. Not a certified mobility aid or autonomous navigation product.

## Architecture and training
Fine-tuned SmolVLA (`lerobot/smolvla_base`), with a front RGB image, two wheel velocities and text instruction as inputs. Predicts a ten-step chunk of linear and angular velocity commands. The control layer applies finite-value checks, limits, freshness watchdog and deadman gating. GroundingDINO and CSRT tracking are separate research components, not part of the learned motion controller.

The published checkpoint is Training Cycle 1, step 20,000. The README reports 20 training episodes (1,153 frames) out of 25 successful demonstrations. Evaluation is limited by dataset size and domain coverage.

## Offline held-out evaluation
From `outputs/vla/evaluation/full_episode_v1_loss_weighted_run1_checkpoint_step_20000_test/summary.json`: 173 frames, linear MAE 0.114 m/s, angular MAE 0.507 rad/s, turn direction agreement 63.6%, stop accuracy 50%, finite action rate 100%. These are offline action-prediction metrics, not closed-loop safety or object-finding success rates.

## Limitations and release status
Generalization and stopping remain significant limitations. Use only in supervised research with validated physical limits, human override and independent physical stop. Hardware integration tests are separate from CPU regression tests. Raw data and optimizer state are private. Redistribution rights and binary review are not certified by this card; verify upstream and contributor permissions before distributing weights. No new model artifact is supplied here.


## Proposed licensing for v0.1.0

The proposed Apache 2.0 license applies only to original project source code, scripts and documentation for which the contributors and other applicable rights holders have authorized licensing. Third-party material retains its own terms. Model checkpoints, processor artifacts, and datasets are excluded from this proposed grant; their redistribution requires separate authorization. This proposal does not establish permission to distribute any existing model artifacts. See the licensing proposal in `docs/licensing/PROPOSAL.md`. No new grant takes effect through this review document.
