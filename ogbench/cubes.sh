#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200-mig
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH -c 1
#SBATCH --mem=28G
#SBATCH -t 04:00:00
#SBATCH -J chr-cube
#SBATCH -o logs/cube-%j.log
set -euo pipefail
root="$PWD"
# Standalone runs supply the same per-cell run ID and index as a cluster array.
run_id="${OG_RUN_ID:-${SLURM_JOB_ID:-}}"
array_id="${OG_CELL_ID:-${SLURM_ARRAY_JOB_ID:-}}"
task_index="${OG_TASK_INDEX:-${SLURM_ARRAY_TASK_ID:-}}"
run_dir="$root/runs/$run_id"
if [[ "${2:-}" == search ]]; then
    exec python3 -u search.py
fi
if [[ "${2:-}" == candidate ]]; then
    run_dir="$root/search/round-$3"
fi
export PYTHONPATH="$root/upstream:$root/support:$root/extra"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled TQDM_DISABLE=1
export OGBENCH_DATA_DIR="$root/data" PYTHONDONTWRITEBYTECODE=1
runner="${OG_PYTHON:-$root/../../cooking/env/bin/python3}"
if [[ "${2:-}" == arm-probe ]]; then
    [[ "$1" == double ]]
    export PYTHONPATH="$root/upstream/impls:$PYTHONPATH" JAX_PLATFORMS=cpu
    probe_dir="$root/runs/probe-$array_id"
    mkdir -p "$probe_dir"
    checkpoint=("$root/runs/confirm-$3/seed-$task_index/$4"/dummy/double/*/params_1000000.pkl)
    [[ ${#checkpoint[@]} -eq 1 && -s "${checkpoint[0]}" ]]
    exec "$runner" -u arm_probe.py "${checkpoint[0]}" "$probe_dir/seed-$task_index.json"
fi
cd "$root/upstream/impls"
case "$1" in
    double|triple|quadruple) cube="$1"; dataset="cube-$cube-play-v0";;
    puzzle-4x4|scene)
        [[ "${2:-}" == arm-confirm ]]
        cube="$1"
        dataset="$cube-play-v0"
        if [[ "${OG_AGENT:-gciql}" == gciql ]]; then ARM_CONDITIONS="${ARM_CONDITIONS:-control}"; fi
        ;;
    *) exit 2;;
esac
for suffix in "" "-val"; do
    test -s "$OGBENCH_DATA_DIR/$dataset$suffix.npz"
done
echo "Starting $dataset on $(hostname) at $(date +%Y-%m-%dT%H:%M:%S%z)"
"$runner" -u -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
agent=gciql
alpha=1.0
expectile=0.9
if [[ "${OG_AGENT:-gciql}" == gcivl ]]; then
    [[ "${2:-}" == arm-confirm ]]
    agent=gcivl
    alpha=10.0
    ARM_CONDITIONS="${ARM_CONDITIONS:-control arm-task-actor arm-task-value arm-task-both}"
fi
if [[ "${OG_AGENT:-gciql}" == crl ]]; then
    [[ "${2:-}" == arm-confirm ]]
    agent=crl
    alpha=3.0
fi
if [[ "${2:-}" == candidate ]]; then
    alpha="$4"
    expectile="$5"
fi
args=(--train_steps=1000000 --eval_episodes=50 --eval_interval=100000 --save_interval=100000)
entry=main.py
case "${2:-full}" in
    full) ;;
    smoke) args=(--train_steps=10 --log_interval=10 --eval_tasks=1 --eval_episodes=1 --save_interval=10) ;;
    resume-final)
        previous="$3"
        if [[ -s "$previous/params_1000000.pkl" ]] || grep -q ',1000000$' "$previous/eval.csv"; then
            echo 'Final evaluation already recorded.'
            exit 0
        fi
        test -s "$previous/params_900000.pkl"
        args+=(--restore_path="$previous" --restore_epoch=900000)
        entry="$run_dir/main.py"
        mkdir -p "$(dirname "$entry")"
        grep -Fq 'range(1, FLAGS.train_steps + 1)' main.py
        sed 's/range(1, FLAGS.train_steps + 1)/range(FLAGS.restore_epoch + 1, FLAGS.train_steps + 1)/' main.py > "$entry"
        export PYTHONPATH="$PWD:$PYTHONPATH"
        ;;
    screen|train-only|control|motion|candidate|confirm|arm-shuffle|arm-warmup|arm-horizon|arm-matched|arm-confirm)
        evaluation='i % FLAGS.eval_interval == 0'
        arm="$2"
        if [[ "$2" == confirm || "$2" == arm-* ]]; then
            [[ "$cube" == double || "$2" == arm-confirm ]]
            if [[ "$2" == arm-confirm ]]; then
                if [[ "$cube" == triple ]]; then
                    read -ra arms <<< "${ARM_CONDITIONS:-control arm-warmup}"
                else
                    read -ra arms <<< "${ARM_CONDITIONS:-control arm-shuffle arm-horizon arm-matched arm-warmup}"
                fi
                arm_count=${#arms[@]}
                [[ "$task_index" -lt "$((8 * arm_count))" ]]
                arm="${arms[task_index % arm_count]}"
                if [[ "$cube" == scene ]]; then
                    [[ "$arm" == control || "$arm" == arm-task-* || "$arm" == robot-dropout-value || "$arm" == robot-dropout-both || "$arm" == arm-joints-value || "$arm" == joints-drop-value || "$arm" == joints-drop-both || "$arm" == arm-drop-value || "$arm" == arm-drop-both || "$arm" == oraclerep-fixed || "$arm" == her-task ]]
                elif [[ "$cube" == puzzle-4x4 ]]; then
                    [[ "$arm" == control || "$arm" == arm-task-actor || "$arm" == arm-task-value || "$arm" == arm-task-both || "$arm" == arm-drop-value || "$arm" == arm-drop-both || "$arm" == joints-drop-value || "$arm" == joints-drop-both ]]
                fi
                SEED=$((task_index / arm_count + ${OG_FIRST_SEED:-9}))
            elif [[ "$2" == confirm ]]; then
                [[ "$task_index" -lt 24 ]]
                arms=(control 16 20)
                arm="${arms[task_index % 3]}"
                SEED=$((task_index / 3 + 1))
            else
                SEED="$task_index"
            fi
            run_dir="$root/runs/confirm-$array_id/seed-$SEED/$arm"
            export JAX_COMPILATION_CACHE_DIR="$root/search/jax-cache"
            evaluation='i in (100000, 800000, 900000, 1000000)'
            if [[ "$2" == arm-confirm && "${3:-}" == smoke ]]; then
                args=(--train_steps=10 --log_interval=10 --eval_tasks=1 --eval_episodes=1 --save_interval=10)
                evaluation='i == 10'
            elif [[ "${3:-}" == timing && ( "$cube" == quadruple || "${OG_REFINED:-0}" == 1 || -n "${OG_STUDY_PLATFORM:-}" ) ]]; then
                args=(--train_steps=100000 --eval_episodes=50 --log_interval=5000 --save_interval=100000)
                evaluation='i == 100000'
            elif [[ "${3:-}" == repeat && ( "$cube" == puzzle-4x4 || -n "${OG_STUDY_PLATFORM:-}" ) ]]; then
                args=(--train_steps=20000 --log_interval=1000 --save_interval=20000)
                evaluation='False'
            fi
        elif [[ "$2" != train-only ]]; then
            args=(--train_steps=100000 --eval_tasks=5 --eval_episodes=10 --eval_interval=100000 --save_interval=100000)
        else
            args=(--train_steps=1000000 --eval_interval=1000001 --save_interval=100000)
        fi
        # Skip the step-one evaluation in a job-local copy.
        entry="$run_dir/main.py"
        mkdir -p "$(dirname "$entry")"
        if [[ -n "${OG_STUDY_PLATFORM:-}" ]]; then
            "$runner" "$root/study_hardware.py" "$run_dir"
            if [[ "${3:-}" != repeat ]]; then
                [[ -z "${XLA_FLAGS:-}" && -z "${CUBLAS_WORKSPACE_CONFIG:-}" ]]
            fi
        fi
        if [[ "${OG_REFINED:-0}" == 1 ]]; then
            [[ "$XLA_FLAGS" == "--xla_gpu_deterministic_ops=true --xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0" && "$CUBLAS_WORKSPACE_CONFIG" == ":4096:8" ]]
            printf '%s\n' "$XLA_FLAGS" "$CUBLAS_WORKSPACE_CONFIG" > "$run_dir/determinism.txt"
        fi
        grep -Fq 'if i == 1 or i % FLAGS.eval_interval == 0:' main.py
        sed "s/if i == 1 or i % FLAGS.eval_interval == 0:/if $evaluation:/" main.py > "$entry"
        if [[ "${3:-}" == timing ]]; then
            sed -i '/^            if FLAGS.eval_on_cpu:/i\            evaluation_start = time.monotonic()' "$entry"
            sed -i '/^            eval_logger.log(/a\            print("evaluation_seconds", time.monotonic() - evaluation_start, flush=True)' "$entry"
        fi
        if [[ "$2" != train-only && "$2" != screen ]]; then
            [[ "$cube" == double || "$2" == arm-confirm ]]
            if [[ "$cube" == triple ]]; then
                # Keep the checkpoint even if a long Triple rollout reaches the time limit.
                sed -i '/^        # Save agent\./,+2d; /^        # Evaluate agent\./i\        if i % FLAGS.save_interval == 0:\n            save_agent(agent, FLAGS.save_dir, i)\n' "$entry"
                [[ "$(grep -Fc 'save_agent(agent, FLAGS.save_dir, i)' "$entry")" -eq 1 ]]
            fi
            echo "$2 arm=$arm seed=${SEED:-0}"
            eval_seed=20261206
            if [[ "$2" == confirm || "$2" == arm-* ]]; then
                eval_seed='1000000 + 100 * FLAGS.seed + i // 100000'
                if [[ "$arm" == robot-dropout-* || "$arm" == hand-drop-both ]]; then
                    [[ "$agent" == gciql && ( "$cube" == triple || "$cube" == scene ) ]]
                    patch -s -o "$run_dir/gciql_arm.py" agents/gciql.py < "$root/robot_dropout.patch"
                    sed -i "s/^ARM_MODE = .*/ARM_MODE = '$arm'/" "$run_dir/gciql_arm.py"
                    sed -i '/^    agent_class = agents/c\    from gciql_arm import GCIQLAgent as agent_class' "$entry"
                elif [[ "$arm" == arm-* || "$arm" == joints-drop-* || "$arm" == orient-drop-value ]]; then
                    patch -s -o "$run_dir/gciql_arm.py" agents/gciql.py < "$root/arm_shuffle.patch"
                    sed -i "s/^ARM_MODE = .*/ARM_MODE = '$arm'/" "$run_dir/gciql_arm.py"
                    grep -Fq "ARM_MODE = '$arm'" "$run_dir/gciql_arm.py"
                    if [[ "$arm" == arm-horizon || "$arm" == arm-matched ]]; then
                        sed '/^        batch.* = self.get_observations(actor_goal_idxs)$/a\        batch["actor_horizon"] = actor_goal_idxs - idxs' utils/datasets.py > "$run_dir/arm_dataset.py"
                        grep -Fq 'actor_goal_idxs - idxs' "$run_dir/arm_dataset.py"
                        sed -i 's/^from utils.datasets import /from arm_dataset import /' "$entry"
                        grep -Fq 'from arm_dataset import ' "$entry"
                    fi
                    if [[ "$agent" == crl ]]; then
                        patch -s -o "$run_dir/crl_goal.py" agents/crl.py < "$root/crl_goal.patch"
                        sed -i '/^    agent_class = agents/c\    from crl_goal import CRLAgent as agent_class' "$entry"
                        grep -Fq 'from crl_goal import CRLAgent as agent_class' "$entry"
                    elif [[ "$agent" == gcivl ]]; then
                        patch -s -o "$run_dir/gcivl_goal.py" agents/gcivl.py < "$root/gcivl_goal.patch"
                        sed -i '/^    agent_class = agents/c\    from gcivl_goal import GCIVLAgent as agent_class' "$entry"
                        grep -Fq 'from gcivl_goal import GCIVLAgent as agent_class' "$entry"
                    else
                        sed -i '/^    agent_class = agents/c\    from gciql_arm import GCIQLAgent as agent_class' "$entry"
                        grep -Fq 'from gciql_arm import GCIQLAgent as agent_class' "$entry"
                    fi
                elif [[ "$arm" == her-task ]]; then
                    [[ "$agent" == gciql ]]
                    patch -s -o "$run_dir/gciql_her_task.py" agents/gciql.py < "$root/her_task.patch"
                    sed -i '/^    agent_class = agents/c\    from gciql_her_task import GCIQLAgent as agent_class' "$entry"
                    grep -Fq 'from gciql_her_task import GCIQLAgent as agent_class' "$entry"
                elif [[ "$arm" == oraclerep || "$arm" == oraclerep-fixed ]]; then
                    # Upstream impls sample goals from full observations; use the oracle goals for GCDataset.
                    sed -e "0,/= self.get_observations(value_goal_idxs)$/s//= self.dataset['oracle_reps'][value_goal_idxs]/" \
                        -e "0,/= self.get_observations(actor_goal_idxs)$/s//= self.dataset['oracle_reps'][actor_goal_idxs]/" \
                        utils/datasets.py > "$run_dir/oracle_dataset.py"
                    [[ "$(grep -Fc "self.dataset['oracle_reps']" "$run_dir/oracle_dataset.py")" -eq 2 ]]
                    sed -i 's/^from utils.datasets import /from oracle_dataset import /' "$entry"
                    grep -Fq 'from oracle_dataset import ' "$entry"
                    if [[ "$arm" == oraclerep-fixed ]]; then
                        # Pad the official compact goals identically for the dataset and the simulator.
                        sed -i '/^        batch.*oracle_reps.*actor_goal_idxs.*$/a\        for key in ("value_goals", "actor_goals"):\n            padding = batch["observations"].shape[-1] - batch[key].shape[-1]\n            batch[key] = np.pad(batch[key], ((0, 0), (0, padding)))' "$run_dir/oracle_dataset.py"
                        sed '/^        goal = info.get.*goal.*$/a\        goal = np.pad(goal, (0, observation.shape[-1] - goal.shape[-1]))' utils/evaluation.py > "$run_dir/oracle_evaluation.py"
                        grep -Fq 'batch[key] = np.pad' "$run_dir/oracle_dataset.py"
                        grep -Fq 'goal = np.pad' "$run_dir/oracle_evaluation.py"
                        sed -i 's/^from utils.evaluation import /from oracle_evaluation import /' "$entry"
                        grep -Fq 'from oracle_evaluation import evaluate' "$entry"
                    else
                        # GCIQL sizes its goal inputs from an observation; oracle goals hold each cube's xyz.
                        oracle_goal_dim=9
                        if [[ "$cube" == double ]]; then
                            oracle_goal_dim=6
                        fi
                        sed "s/^        ex_goals = ex_observations$/        ex_goals = ex_observations[..., :$oracle_goal_dim]/" agents/gciql.py > "$run_dir/gciql_oracle.py"
                        grep -Fq "ex_goals = ex_observations[..., :$oracle_goal_dim]" "$run_dir/gciql_oracle.py"
                        sed -i '/^    agent_class = agents/c\    from gciql_oracle import GCIQLAgent as agent_class' "$entry"
                        grep -Fq 'from gciql_oracle import GCIQLAgent as agent_class' "$entry"
                    fi
                elif [[ "$arm" != control ]]; then
                    cp "$root/search/round-$arm/proposal.json" "$run_dir/proposal.json"
                fi
            fi
            sed -i "/^            if FLAGS.eval_on_cpu:/i\\            env.reset(seed=$eval_seed)" "$entry"
            grep -Fq "env.reset(seed=$eval_seed)" "$entry"
            if [[ "$arm" != control && "$arm" != arm-* && "$arm" != joints-drop-* && "$arm" != robot-dropout-* && "$arm" != hand-drop-both && "$arm" != orient-drop-value && "$arm" != oraclerep && "$arm" != oraclerep-fixed && "$arm" != her-task ]]; then
                cp "$root/motion_goals.py" "$(dirname "$entry")/"
                sed -i '/^    train_dataset = dataset_class/a\    from motion_goals import prefer_motion\n    prefer_motion(train_dataset, FLAGS.seed)' "$entry"
                grep -Fq 'prefer_motion(train_dataset, FLAGS.seed)' "$entry"
            fi
        fi
        export PYTHONPATH="$PWD:$PYTHONPATH"
        ;;
    *) exit 2;;
esac
# Oracle variants load the same play data with OGBench's task representation.
if [[ "${arm:-}" == oraclerep || "${arm:-}" == oraclerep-fixed ]]; then
    dataset="${dataset%-v0}-oraclerep-v0"
fi
agent_options=(--agent.expectile="$expectile")
if [[ "$agent" == crl ]]; then agent_options=(); fi
"$runner" -u "$entry" --env_name="$dataset" --agent="agents/$agent.py" --agent.alpha="$alpha" "${agent_options[@]}" \
    --seed="${SEED:-0}" --video_episodes=0 --save_dir="$run_dir" \
    --run_group="$cube" "${args[@]}"

if [[ -n "${OG_STUDY_PLATFORM:-}" ]]; then printf '0\n' > "$run_dir/completed.txt"; fi
