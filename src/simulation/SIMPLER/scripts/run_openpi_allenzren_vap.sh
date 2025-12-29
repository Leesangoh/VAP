XDG_RUNTIME_DIR=/usr/lib
LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"

model_name=allenzrenpi

tasks=(
    bridge_vap.sh
    move_near_variant_agg_vap.sh
    move_near_visual_matching_vap.sh
    pick_pen_holder_variant_agg_vap.sh
    pick_pen_holder_visual_matching_vap.sh
)
# Note: drawer tasks are commented out as they are not used for personalization tasks.

ckpts=(
    $HF_HOME/open-pi-zero/bridge_beta_step19296_2024-12-26_22-30_42.pt
    $HF_HOME/open-pi-zero/fractal_beta_step29576_2024-12-29_13-10_42.pt
)

action_ensemble_temp=-0.8

for i in ${!tasks[@]}; do
    task=${tasks[$i]}
    cuda=$((i % 3))

    if [[ "$task" == *"bridge"* ]]; then
        ckpt_path=${ckpts[0]}
    else
        ckpt_path=${ckpts[1]}
    fi

    logging_dir=results/results_vap/$(basename $ckpt_path)${action_ensemble_temp}
    mkdir -p $logging_dir

    echo "Running task: $task with checkpoint: $ckpt_path on GPU: $cuda"
    bash scripts/$task $ckpt_path $model_name $action_ensemble_temp $logging_dir $cuda &
done

wait