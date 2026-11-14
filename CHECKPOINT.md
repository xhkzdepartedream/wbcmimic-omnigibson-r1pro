# 2026-11-14 WBCMimic / R1Pro checkpoint

Main implementation commits: be230a8, 670dc24, 523f6cd, and 7246d41. This is an incomplete augmentation checkpoint, not a successful contact-generation release.

## Resume from the last finished result

Read runs/BC_official_20261114_root05/BC_summary.json and runs/BC_official_20261114_root05.exit. Final status PASS, exit 0. B1-B4 and C1-C4 all pass under the official R1Pro YAML. The run has ended; no need to repeat it. Raw trajectories and the exact run_bc.py snapshot are in that run directory.

Root02 had passing hold and whole-body examples, but sequential tests conflicted with a frozen idle joint near its limit. Root03 ended on a fixture API error. Root04 used an arbitrary A3 test posture and tracked poorly. Root05 resets each test to the official YAML's default R1Pro posture, which removed those test-state confounds without changing thresholds. Preserve the original 1 cm / 3 deg arrival thresholds and 5 s timeout.

Root05 results: C1 dual-hand hold errors 7.85/8.77 mm and 0.52/0.75 degrees after 3 s. C2 both arms completed 5 cm out-and-back moves. C3 moved both world-hand goals 10 cm with 99.75 mm base travel. C4 completed a 15 cm one-hand goal with 100.85 mm base travel; it also passed at base yaw 30 degrees with 106.99 mm travel. B4 checked 433 records: official upper action mapping and base normalization matched, and adjacent actual-state records were continuous; measured-vs-integrated joint state differed by up to 3.06 mrad. This establishes non-contact whole-body control only, not contact retention or successful augmentation.

`wbog/augmentation.py` now implements the object-relative target rule `T_new = O_new @ inv(O_source) @ T_source`. Four server-side unit tests pass (identity, translation invariant, rotation/translation multiplication order, invalid rigid transform rejection). This tests the math helper only; no source seed has been decoded and no transformed trajectory has yet been executed.

## Code and operating entry points

- Python: /home/binjie/anaconda3/envs/behavior/bin/python.
- Main files: wbog/wbc_qp.py, wbog/official_sim.py, run_bc.py, B1_qp_mapping.md.
- Official installed YAML: /home/binjie/BEHAVIOR-1K/OmniGibson/omnigibson/eval/r1pro.yaml.
- Base commands are internally normalized; output limits +/-0.75 m/s, +/-1 rad/s. Upper joint commands are physical absolute radians. Do not use A custom normalization for official data.
- Main owns B (QP), C (tracking), E (generation) personally. Deputy owns D seed screening and retrieval. Do not add/commit the deputy run_d*.py work without coordination.
- No dependency installation or shared environment change was performed.

## Pending source trajectory

D evidence: runs/D1_20261113_233732/. Local frames currently cover radio demonstrations only. Drawer candidates have annotations but missing data/video. Prioritize closing-drawer candidates 20070,20080,21200,21880,22410 from putting away Halloween decorations, bottom_cabinet_rhdbzv_0. Candidate annotations do not prove persistent-contact coordination.

The deputy is to fetch episode mapping then one necessary data/video shard, total new downloads at most 2 GiB, and investigate matching source scene/initial-state recovery. The 61-D state alone cannot restore the full world; investigate separate raw-state sources, not velocity integration presented as exact recovery.

## Acceptance still outstanding

Deputy D work must identify a media-backed contact seed and matching scene/state recovery path, or establish the exact missing assets. Then: replay the source operation in its original scene; apply a nonzero object-pose transform and solve new actions; complete a contact operation with simultaneous base/arm progress; save aligned actions and actual observations; replay in a new process. Contact generation has not yet run.

All code and artifacts are in this server project. No runtime dependency on the laptop /tmp directory. GPU experiments must run on this server, never on the user's laptop. Long remote processes must be bounded and detached with persistent logs and exit status.
