ckpt_path=$HF_HOME/open-pi-zero/bridge_beta_step19296_2024-12-26_22-30_42.pt
policy_model=allenzrenpi
action_ensemble_temp=-0.8

calc_metrics() {
  exp_dir="$1"
  total=0
  success=0
  moved_true=0
  moved_false=0

  while IFS= read -r -d '' f; do
    base=$(basename "$f")
    total=$((total + 1))
    case "$base" in
      success_*) success=$((success + 1)) ;;
      failure_*) ;;
    esac
    if [[ "$base" == *"moved_correct_obj_True"* ]]; then
      moved_true=$((moved_true + 1))
    elif [[ "$base" == *"moved_correct_obj_False"* ]]; then
      moved_false=$((moved_false + 1))
    fi
  done < <(find "$exp_dir" -type f -name "*.mp4" -print0)

  denom=$((moved_true + moved_false))
  if [ "$total" -gt 0 ]; then
    success_rate=$(awk "BEGIN {printf \"%.6f\", ${success}/${total}}")
  else
    success_rate="0.000000"
  fi
  if [ "$denom" -gt 0 ]; then
    correct_ratio=$(awk "BEGIN {printf \"%.6f\", ${moved_true}/${denom}}")
  else
    correct_ratio="0.000000"
  fi

  cat <<JSON > "${exp_dir}/result.json"
{
  "total_episodes": ${total},
  "success_count": ${success},
  "success_rate": ${success_rate},
  "moved_correct_true": ${moved_true},
  "moved_correct_false": ${moved_false},
  "correct_movement_ratio": ${correct_ratio}
}
JSON
}

#for prompt_type in bbox mask; do
for prompt_type in mask; do
  if [ "${prompt_type}" = "bbox" ]; then
    base_dir=results/results_vap/ablation_prompt/bbox
    alpha_values="0.5"
  else
    base_dir=results/results_vap/ablation_prompt/alpha
    alpha_values="0.3 0.5 0.7"
  fi

  for vap_alpha in ${alpha_values}; do
    if [ "${prompt_type}" = "bbox" ]; then
      logging_dir=${base_dir}
    else
      logging_dir=${base_dir}/a_${vap_alpha}
    fi

    # scene_name=bridge_table_1_v1
    # robot=widowx
    # rgb_overlay_path=ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png
    # robot_init_x=0.147
    # robot_init_y=0.028

    # CUDA_VISIBLE_DEVICES=0 python simpler_env/main_inference.py --policy-model ${policy_model} --ckpt-path ${ckpt_path} --action-ensemble-temp ${action_ensemble_temp} --logging-dir ${logging_dir} \
    #   --robot ${robot} --policy-setup widowx_bridge \
    #   --control-freq 5 --sim-freq 500 --max-episode-steps 60 \
    #   --env-name PutOwlOrnamentOnPlateInScene-v0 --scene-name ${scene_name} \
    #   --rgb-overlay-path ${rgb_overlay_path} \
    #   --robot-init-x ${robot_init_x} ${robot_init_x} 1 --robot-init-y ${robot_init_y} ${robot_init_y} 1 --obj-variation-mode episode --obj-episode-range 0 24 \
    #   --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
    #   --use-vap --vap-prompt-type ${prompt_type} --vap-alpha ${vap_alpha} --personalization_reference_image_path ${VAP_HOME}/datasets/train/simulation/owl_ornament1/positive_examples_cropped &

    # CUDA_VISIBLE_DEVICES=1 python simpler_env/main_inference.py --policy-model ${policy_model} --ckpt-path ${ckpt_path} --action-ensemble-temp ${action_ensemble_temp} --logging-dir ${logging_dir} \
    #   --robot ${robot} --policy-setup widowx_bridge \
    #   --control-freq 5 --sim-freq 500 --max-episode-steps 60 \
    #   --env-name PickShaverBakedTexInScene-v0 --scene-name ${scene_name} \
    #   --rgb-overlay-path ${rgb_overlay_path} \
    #   --robot-init-x ${robot_init_x} ${robot_init_x} 1 --robot-init-y ${robot_init_y} ${robot_init_y} 1 --obj-variation-mode episode --obj-episode-range 0 24 \
    #   --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
    #   --use-vap --vap-prompt-type ${prompt_type} --vap-alpha ${vap_alpha} --personalization_reference_image_path ${VAP_HOME}/datasets/train/simulation/shaver1/positive_examples_cropped &

    # CUDA_VISIBLE_DEVICES=2 python simpler_env/main_inference.py --policy-model ${policy_model} --ckpt-path ${ckpt_path} --action-ensemble-temp ${action_ensemble_temp} --logging-dir ${logging_dir} \
    #   --robot ${robot} --policy-setup widowx_bridge \
    #   --control-freq 5 --sim-freq 500 --max-episode-steps 60 \
    #   --env-name PutCameraOnTableClothInScene-v0 --scene-name ${scene_name} \
    #   --rgb-overlay-path ${rgb_overlay_path} \
    #   --robot-init-x ${robot_init_x} ${robot_init_x} 1 --robot-init-y ${robot_init_y} ${robot_init_y} 1 --obj-variation-mode episode --obj-episode-range 0 24 \
    #   --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
    #   --use-vap --vap-prompt-type ${prompt_type} --vap-alpha ${vap_alpha} --personalization_reference_image_path ${VAP_HOME}/datasets/train/simulation/camera1/positive_examples_cropped &

    scene_name=bridge_table_1_v2
    robot=widowx_sink_camera_setup
    rgb_overlay_path=ManiSkill2_real2sim/data/real_inpainting/bridge_sink.png
    robot_init_x=0.127
    robot_init_y=0.06

    CUDA_VISIBLE_DEVICES=1 python simpler_env/main_inference.py --policy-model ${policy_model} --ckpt-path ${ckpt_path} --action-ensemble-temp ${action_ensemble_temp} --logging-dir ${logging_dir} \
      --robot ${robot} --policy-setup widowx_bridge \
      --control-freq 5 --sim-freq 500 --max-episode-steps 120 \
      --env-name PutCupStrawInBasketScene-v0 --scene-name ${scene_name} \
      --rgb-overlay-path ${rgb_overlay_path} \
      --robot-init-x ${robot_init_x} ${robot_init_x} 1 --robot-init-y ${robot_init_y} ${robot_init_y} 1 --obj-variation-mode episode --obj-episode-range 0 24 \
      --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
      --use-vap --vap-prompt-type ${prompt_type} --vap-alpha ${vap_alpha} --personalization_reference_image_path ${VAP_HOME}/datasets/train/simulation/cup_straw1/positive_examples_cropped &

    wait
    calc_metrics "${logging_dir}"
    echo "Completed prompt_type=${prompt_type} vap_alpha=${vap_alpha}."
  done
done

echo "All processes completed."
