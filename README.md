# Goal Learning Lab | Small-network agent research

[OGBench experiments and paired results](ogbench/GOAL_CONTROLS.md) · [Training setup](ogbench/README.md)

**Research notes · 5 December 2026 · provisional benchmark selection**

Which agent-learning problems are suitable for 35 rounds of automated algorithm search on a Tillicum H200? The search agent proposes code changes after reviewing each round. The policy being trained can be a small MLP, CNN or recurrent network. Neither language models inside the policy nor hindsight replay are required.

**First choice for general algorithm search:** reproduce GCIQL on OGBench Cube Double. Use Cube Triple to test scaling to longer tasks. **First choice for a communication study:** run a short learned-policy pilot on BabyAI. Defer full PARTNR-Dialog until the effect of communication can be separated from furniture selection and execution.

No 35-round run has started in this repository. The four new candidates below have published implementations. Their H200 training times and scores have not been measured here.

| Research question | Candidate | Evidence to collect before committing |
|---|---|---|
| Can a small policy combine subskills from fixed trajectories? | [OGBench](#1-ogbench) | Reproduce the baseline, then test transfer to more objects |
| Can one trajectory teach many goals? | [CraftaxGC](#2-craftaxgc) | Measure success across all goals and across difficulty groups |
| Can a visual policy retain its skills under unseen rendering changes? | [KAGE-Bench](#3-kage-bench) | Check transfer while retaining in-distribution performance |
| Can teammates learn new tasks without forgetting old ones? | [MEAL](#4-meal) | Measure retention on previously learned tasks |
| Does reward relabeling weaken instruction following? | [BabyAI](#babyai) | Measure instruction dependence with a learned policy |
| Can two embodied agents coordinate better by talking? | [PARTNR-Dialog](#partnr-dialog) | Establish a clean communication intervention with grounded actions |

## Evidence and scope

This survey prioritizes 2025–2026 papers with public training code. BabyAI is included because we already screened it. Literature scores, local measurements and proposed experiments are separated below. Different tasks, checkpoint rules and training budgets make scores across benchmarks incomparable. The references are a shortlist, not a leaderboard.

The working preference is a credible baseline below 60% success, ideally 20–50%, where binary success is the benchmark metric. Keep the published training budget and strong comparisons for confirmation. A low score caused by a broken executor, missing observations or a floor effect gives the search little useful feedback.

## Published candidates

### 1. OGBench

A simulated arm learns from a fixed collection of trajectories and is evaluated by acting in the simulator. Cube Double and Cube Triple require moving two or three cubes to target configurations. Puzzle uses a robot arm to toggle interacting buttons. The state-based GCIQL implementation uses three 512-unit hidden layers in its actor and value networks. Holding the training data fixed makes differences between algorithm revisions easier to interpret.

| State-based dataset | GCIQL | LAVL | CTA |
|---|---:|---:|---:|
| `cube-single-play-v0` | 68 ± 6 | 83 ± 4 | 86 ± 3 |
| `cube-double-play-v0` | 40 ± 5 | 42 ± 8 | 50 ± 5 |
| `cube-triple-play-v0` | 3 ± 1 | 11 ± 2 | 17 ± 1 |
| `puzzle-4x4-play-v0` | 26 ± 3 | — | 84 ± 3 |

Published success percentages with uncertainty as printed in the tables. The dash denotes a missing comparison. Another variant in the CTA table reaches 60 ± 4 on Double and 18 ± 1 on Triple. Beating GCIQL alone would not establish a new best result. Puzzle also demonstrates why a low historical baseline can overstate the remaining opportunity.

- [Park et al., OGBench, ICLR 2025, Table 2](https://arxiv.org/pdf/2410.20092) · [task demonstrations](https://seohong.me/projects/ogbench/) · [reference code](https://github.com/seohongpark/ogbench) · [GCIQL network](https://github.com/seohongpark/ogbench/blob/master/impls/agents/gciql.py)
- [Kang et al., LAVL, ICML 2026](https://proceedings.mlr.press/v306/kang26f.html) · [results](https://arxiv.org/pdf/2605.25740#page=7) · [official implementation](https://github.com/oh-lab/LAVL)
- [Kim et al., CTA, ICML 2026](https://proceedings.mlr.press/v306/kim26x.html) · [full results table](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26x/kim26x.pdf). CTA is a published comparison. Its training code was not verified in this survey.
- [Opryshko et al., ICML 2026](https://proceedings.mlr.press/v306/opryshko26a.html) show that test-time graph search can substantially change goal-reaching results. Track inference compute separately.

**Pilot.** Follow the official installation guide. Start in `impls/` with `main.py`, `agents/gciql.py` and the dataset-specific flags in [hyperparameters.sh](https://github.com/seohongpark/ogbench/blob/master/impls/hyperparameters.sh). Verify the actor coefficient, evaluation tasks, dataset version and update count before comparing to the paper. Add GCBC as a simple control and LAVL as a stronger comparison. Search goal sampling, value estimation and subgoal selection separately. Keep the policy input, training data and evaluation budget fixed. Use Double for development and reserve Triple for transfer, since near-zero success on Triple could make ranking unstable.

### 2. CraftaxGC

One agent pursues many different goals in a procedurally generated world. Craftax Classic has 136 goals and full Craftax has 512. The official JAX repository contains separate implementations of PPO, PQN, PQN with HER, LEO and Dual LEO. The policies use convolutional and dense layers. Full experiments can take hundreds of millions to a billion environment steps.

**Pilot.** Compare PPO, PQN with and without HER, and Dual LEO (PPO). The official entry points are `ppo.py`, `pqn.py`, `leo.py` and `dual_leo_ppo.py`. Keep the goal distribution fixed. Report success averaged over goals, including rare goals, and check that gains on difficult goals do not erase easy skills. Confirm that short runs predict longer-run rankings before using them for search.

[Matthews et al., Craftax, ICML 2024](https://proceedings.mlr.press/v235/matthews24a.html) · [LEO, ICML 2026](https://proceedings.mlr.press/v306/matthews26a.html) · [LEO paper and hyperparameters](https://arxiv.org/pdf/2605.23551) · [official purejaxgcrl code](https://github.com/MichaelTMatthews/purejaxgcrl). A separate exploration direction is [RePPO, ICML 2026](https://proceedings.mlr.press/v306/nishimori26a.html), with [single-file JAX code](https://github.com/nissymori/remax-rl). Check the goal and reward definitions before comparing these projects.

### 3. KAGE-Bench

A PPO-CNN policy receives a single RGB frame. Training and evaluation change one visual factor at a time while keeping control dynamics fixed. The benchmark groups 34 pairs into six suites.

| Visual factor | Training success | Evaluation success |
|---|---:|---:|
| Agent appearance | 76% | 60% |
| Background | 90% | 42% |
| Distractors | 81% | 56% |
| Effects | 82% | 16% |
| Filters | 83% | 11% |
| Layout | 86% | 32% |

These are **per-run maxima** averaged over seeds and configuration pairs in Table 1. The maxima need not occur at the same checkpoint. Report a fixed-checkpoint result separately. The paper reports 25M steps per seed, 10 seeds per pair and about 500 GPU-hours for the complete sweep on A100 hardware. Simulator-only throughput overstates training throughput.

**Pilot.** Use the published training and evaluation YAML pairs with `rl_algorithms/jax/ppo_jax.py`. Compare PPO-CNN with simple augmentation controls before searching for new losses. Reserve entire visual factors for transfer. Track return and completion together because a simple repetitive policy can make progress without robust control.

[Cherepanov et al., ICML 2026](https://proceedings.mlr.press/v306/cherepanov26a.html) · [Table 1 and protocol](https://arxiv.org/pdf/2601.14232#page=7) · [training code and configs](https://github.com/CognitiveAISystems/kage-bench)

### 4. MEAL

Teams learn sequences of tasks. The default actor–critic uses a two-layer MLP with 128 units per layer. The authors report about four hours on one GPU for a 100-task, 10-billion-step run. This is a paper measurement. Continual learning makes this a different question from our earlier single-layout cooking pilot.

**Pilot.** Start with IPPO fine-tuning and a published retention baseline such as EWC. The repository provides `experiments/train.py` and reproduction scripts. Compare matched sequences and team sizes. Measure old-task forgetting and new-task learning together. Confirm improvements on long sequences because short sequences can miss late failures.

[Tomilin et al., ICML 2026](https://proceedings.mlr.press/v306/tomilin26a.html) · [architecture and scaling results](https://arxiv.org/pdf/2506.14990) · [official MEAL code](https://github.com/TTomilin/MEAL)

## Local experiments and limits

The [previous research fork](https://github.com/RuokeZhang/Looking-Back-Tuning-Out/tree/58b0384699305401178d1ad2dce99e92d8406464/rewrite/results) contains the original scripts and measurements. The results below are local pilots, with different policies and observation spaces. Do not compare them to published full-benchmark scores.

### BabyAI

**Decision: run one small learned-policy pilot if studying instruction use.** We picked `BabyAI-GoTo-v0` with distractors. The default `GoToObjMaze` configuration sets `num_dists=1`, leaving little choice among objects. The stock task uses a fixed instruction generator. Studying a learned speaker would require an explicitly labeled extension.

We evaluated MiniGrid 3.0.0's scripted BabyAIBot on 64 paired layouts (seeds 1200–1263). The simulator always scored the original instruction. We changed the instruction given to the bot and ran the same actions in paired worlds until either verifier stopped or 96 actions elapsed.

| Instruction given to the bot | Original task successes | Rate |
|---|---:|---:|
| Correct mission | 50/64 | 78.1% |
| First object description in sorted inventory, independent of the mission | 9/64 | 14.1% |
| First description that deliberately excludes the target | 8/64 | 12.5% |

The correct mission added 41 successes relative to the goal-independent control, a 64.1 percentage point difference. In 45 of 64 wrong-instruction cases the alternative verifier succeeded while the original failed. Those are potential hindsight examples. A relabeled episode must still respect first success, termination and the recomputed reward. The blind control has privileged access to inventory. The 5.63-second scripted screen includes no neural training.

**Proposed pilot.** Train a compact local-view CNN, instruction encoder and GRU with matched seeds and budgets. Start with ordinary learning and evaluate the same checkpoint on correct, masked and shuffled missions. Train a separate instruction-blind control. If the learned agent reaches objects and depends on language, compare ordinary replay, standard HER and matched instruction relabeling. Use a common off-policy learner for the replay comparison. Record original-task success, whether any object was reached and chosen-object changes under message swaps. Keep new layouts and unseen color–object combinations outside the search. A sensitivity gap by itself does not prove a HER-induced communication trap.

[Environment documentation](https://minigrid.farama.org/main/environments/babyai/GoTo/) · [MiniGrid source](https://github.com/Farama-Foundation/Minigrid) · [screening code and paired results](https://github.com/RuokeZhang/Looking-Back-Tuning-Out/tree/58b0384699305401178d1ad2dce99e92d8406464/rewrite/results/benchmark-screen)

### PARTNR-Dialog

**Decision: defer as the primary search environment.** The inspected decentralized runner passes the task instruction to both planners. Communication can still help coordination. The pilot does not establish its causal effect.

| What we measured | Result | Interpretation |
|---|---:|---|
| Three-way navigation with a privileged follower | 98.33% without HER, 90.24% standard HER, 96.81% CHR | Simplified option selection with synthetic messages |
| Exact placement-category plan, held-out scenes | 181/246 (73.6%) | Category prediction excludes room and instance selection |
| Complete physical tasks, first 12 eligible episodes | 1/12 (8.3%) | Single scene, scripted assignments, oracle motor skills |
| Mean task completion in those 12 episodes | 17.0% | Partial progress averaged over episodes |

The supervised pilot trained a three-layer Transformer on 23,819 filtered training episodes with width 192 and six heads. The H200 training loop took 19.19 seconds for 12 epochs. Physical evaluation took 284 seconds for 12 episodes. These durations exclude different portions of setup and cannot predict full LLawCo runtime.

The original logs contain skill replies and queues, without frame-by-frame poses. Reloading the scenes reproduced all 12 queues. The scripted message adapter preserved all 12 transmitted queues. Of 37 required placements, the plan omitted three, assigned the wrong furniture type twice and chose the wrong instance 21 times. Twenty of those 21 choices fell outside the allowed rooms. Four episodes reached the step limit. In episode 13, all three moves returned success but the executor selected a living-room table for a bedroom task. The first fix is to let the policy select a concrete instance using room information.

**Selection bias.** The placement subset included 232 unconstrained and 14 temporal tasks, with zero spatial or object-state tasks under the official predicates. Full validation includes 454 spatial, 265 temporal and 222 object-state tasks among 1,000 episodes, with overlapping types. The exploratory split by number of relation–furniture pairs yielded 174/203 exact plans for one pair and 7/43 for multiple pairs. We inspected these outcomes before defining the subgroup. It is unsuitable as a primary test set.

**If revisited.** LLawCo uses `train_2k` and `val`. The local files share scene 102817140. The proposed internal split excludes its 11 training episodes, leaving 1,598 fit and 391 development episodes across separate scenes. Keep all 1,000 validation episodes out of the search. Some validation results have been inspected, so reserve another untouched test for final claims. Use native message transport and matched no-talk, learned-talk and shuffled-message conditions. Any private-goal version should be reported separately. Changing a goal can change a second physical agent's actions, which complicates hindsight replay.

[PARTNR paper and Table 13](https://arxiv.org/pdf/2411.00081) · [LLawCo, ICML 2026](https://www.merl.com/publications/docs/TR2026-081.pdf) · [official split selection](https://github.com/merlresearch/llawco/blob/main/LLawCo_partnr/scripts/run_exp.sh#L106-L111) · [navigation pilot](https://github.com/RuokeZhang/Looking-Back-Tuning-Out/tree/58b0384699305401178d1ad2dce99e92d8406464/rewrite/results/partnr-pilot) · [training, split and trajectory audit](https://github.com/RuokeZhang/Looking-Back-Tuning-Out/tree/58b0384699305401178d1ad2dce99e92d8406464/rewrite/results/benchmark-screen/partnr-grounding)

### Other transfer evidence

- [Original speaker–listener search](https://github.com/RuokeZhang/Looking-Back-Tuning-Out/tree/58b0384699305401178d1ad2dce99e92d8406464/rewrite/results/attention-replay/performance-search/algorithm-search/results). On 32 paired K=8 confirmation seeds, round 29 reached 53.13% against a 35.35% guided reference. Combining rounds 22 and 29 gave 50.26%. The interval for the combined-minus-29 difference included zero. The guided reference includes original-goal supervision and scripted exploration.
- [Moving AI grid transfer](https://github.com/RuokeZhang/Looking-Back-Tuning-Out/tree/58b0384699305401178d1ad2dce99e92d8406464/rewrite/results/private-goal-grids). Across eight paired seeds, auxiliary supervision reached 35.99%, adding ranking reached 44.52%, and adding wrong-arrival correction to both reached 35.34%. This adaptation uses fixed symbols. The maps have informed development and are no longer sealed holdouts.
- [Overcooked pilot](https://github.com/RuokeZhang/Looking-Back-Tuning-Out/tree/58b0384699305401178d1ad2dce99e92d8406464/rewrite/results/overcooked-pilot). At a relabeling probability of 0.8, all three methods reached 100% on the simplified private-order task. This ceiling does not generalize to the full game or continual MEAL sequences.
- [CVDN](https://cvdn.dev/) provides human navigator–oracle dialogues. It is useful for checking language dependence, but replacing the goal does not generate the human replies that would have followed. Defer until a counterfactual dialogue protocol is defined.

## Proposed 35-round search protocol

1. **Choose the claim before tuning.** Use Cube Double for a general offline learning project. Use BabyAI for the narrower instruction-replay question. Keep results from different projects separate.
2. **Reproduce first.** Pin upstream commits, data versions, task IDs and evaluation rules. Measure end-to-end H200 time, compilation, evaluation cost, memory and variance across matched seeds. Estimate the cost of the complete search and confirmation before launching it.
3. **Freeze evaluation.** Give Astra development metrics and training logs only. Separate development goals, seeds and environments from final tests. For benchmarks with fixed test goals, derive development goals from the training data and reserve official test goals for confirmation. Check that a shorter budget preserves method rankings.
4. **Iterate.** For each round record the hypothesis, parent commit, patch, seed list, budget, failed runs, results and next decision. Permit changes to training losses, replay, network architecture and curricula. Keep scoring, data access and test selection outside the editable training code.
5. **Confirm.** Compare promising candidates against equally tuned controls on fresh paired seeds. Report mean effects, uncertainty, compute and negative results. Ablate each claimed component and transfer the final method without task-specific retuning.

### Collaboration handoff

Two independent workstreams are available. One can reproduce OGBench and profile the H200. The other can test a learned BabyAI listener and verify relabeling semantics. Both workstreams are currently unassigned. Before launching a job, record the owner, branch, dataset, seed range, Slurm ID and output location so parallel work does not consume the same budget twice. Keep credentials, raw datasets, checkpoints and private session transcripts out of Git.
