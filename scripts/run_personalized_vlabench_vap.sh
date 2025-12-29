#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl

########################################
# PORT 8001 (GPU 0)
########################################

echo "[INFO] Starting evaluation on PORT 8001 with GPU 0"
CUDA_VISIBLE_DEVICES=0 conda run -n openpi_torch \
  python src/simulation/models/openpi_torch/scripts/serve_policy.py --port 8001 \
    policy:checkpoint \
    --policy.config=pi05_vlabench_single_wo_button \
    --policy.dir="${HF_HOME}/pi05-vlabench" &
echo $! > serve_8001.pid

(
  echo "[INFO] Running evaluation on PORT 8001"
  cd src/simulation/VLABench
  conda run -n vlabench \
    python -u scripts/evaluate_policy.py \
      --save-dir logs/vap \
      --n-episode 50 --policy openpi \
      --tasks select_leather_bag \
      --eval-track personalized_vlabench --visulization --replanstep 4 --use-segmentation-guide --ref-img-path ${VAP_HOME}/datasets/train/simulation/bag1/positive_examples_cropped --port 8001 \
      > output_personalized_vlabench_8001.log 2>&1

  if [[ -f ../serve_8001.pid ]]; then
    SERVE_PID=$(cat ../serve_8001.pid)
    echo "[8001] Killing serve PID=${SERVE_PID}"
    kill "${SERVE_PID}" 2>/dev/null || true
    rm -f ../serve_8001.pid
  fi
) &


########################################
# PORT 8002 (GPU 1)
########################################
echo "[INFO] Starting evaluation on PORT 8002 with GPU 1"
CUDA_VISIBLE_DEVICES=1 conda run -n openpi_torch \
  python src/simulation/models/openpi_torch/scripts/serve_policy.py --port 8002 \
    policy:checkpoint \
    --policy.config=pi05_vlabench_single_wo_button \
    --policy.dir="${HF_HOME}/pi05-vlabench" &
echo $! > serve_8002.pid

(
    echo "[INFO] Running evaluation on PORT 8002"
  cd src/simulation/VLABench
  conda run -n vlabench \
    python -u scripts/evaluate_policy.py \
      --save-dir logs/vap \
      --n-episode 50 --policy openpi \
      --tasks select_shoe \
      --eval-track personalized_vlabench --visulization --replanstep 4 --use-segmentation-guide --ref-img-path ${VAP_HOME}/datasets/train/simulation/shoe1/positive_examples_cropped --port 8002 \
      > output_personalized_vlabench_8002.log 2>&1

  if [[ -f ../serve_8002.pid ]]; then
    SERVE_PID=$(cat ../serve_8002.pid)
    echo "[8002] Killing serve PID=${SERVE_PID}"
    kill "${SERVE_PID}" 2>/dev/null || true
    rm -f ../serve_8002.pid
  fi
) &


########################################
# PORT 8003 (GPU 2)
########################################
echo "[INFO] Starting evaluation on PORT 8003 with GPU 2"
CUDA_VISIBLE_DEVICES=1 conda run -n openpi_torch \
  python src/simulation/models/openpi_torch/scripts/serve_policy.py --port 8003 \
    policy:checkpoint \
    --policy.config=pi05_vlabench_single_wo_button \
    --policy.dir="${HF_HOME}/pi05-vlabench" &
echo $! > serve_8003.pid

(
    echo "[INFO] Running evaluation on PORT 8003"
  cd src/simulation/VLABench
  conda run -n vlabench \
    python -u scripts/evaluate_policy.py \
      --save-dir logs/vap \
      --n-episode 50 --policy openpi \
      --tasks select_cat_figurine \
      --eval-track personalized_vlabench --visulization --replanstep 4 --use-segmentation-guide --ref-img-path ${VAP_HOME}/datasets/train/simulation/cat1/positive_examples_cropped --port 8003 \
      > output_personalized_vlabench_8003.log 2>&1

  if [[ -f ../serve_8003.pid ]]; then
    SERVE_PID=$(cat ../serve_8003.pid)
    echo "[8003] Killing serve PID=${SERVE_PID}"
    kill "${SERVE_PID}" 2>/dev/null || true
    rm -f ../serve_8003.pid
  fi
) &


########################################
# PORT 8004 (GPU 3)
########################################
echo "[INFO] Starting evaluation on PORT 8004 with GPU 1"
CUDA_VISIBLE_DEVICES=2 conda run -n openpi_torch \
  python src/simulation/models/openpi_torch/scripts/serve_policy.py --port 8004 \
    policy:checkpoint \
    --policy.config=pi05_vlabench_single_wo_button \
    --policy.dir="${HF_HOME}/pi05-vlabench" &
echo $! > serve_8004.pid

(
    echo "[INFO] Running evaluation on PORT 8004"
  cd src/simulation/VLABench
  conda run -n vlabench \
    python -u scripts/evaluate_policy.py \
      --save-dir logs/vap \
      --n-episode 50 --policy openpi \
      --tasks select_miniature_house \
      --eval-track personalized_vlabench --visulization --replanstep 4 --use-segmentation-guide --ref-img-path ${VAP_HOME}/datasets/train/simulation/house1/positive_examples_cropped --port 8004 \
      > output_personalized_vlabench_8004.log 2>&1

  if [[ -f ../serve_8004.pid ]]; then
    SERVE_PID=$(cat ../serve_8004.pid)
    echo "[8004] Killing serve PID=${SERVE_PID}"
    kill "${SERVE_PID}" 2>/dev/null || true
    rm -f ../serve_8004.pid
  fi
) &

########################################
# PORT 8005 (GPU 0 Again)
########################################
echo "[INFO] Starting evaluation on PORT 8005 with GPU 0"
CUDA_VISIBLE_DEVICES=2 conda run -n openpi_torch \
  python src/simulation/models/openpi_torch/scripts/serve_policy.py --port 8005 \
    policy:checkpoint \
    --policy.config=pi05_vlabench_single_wo_button \
    --policy.dir="${HF_HOME}/pi05-vlabench" &
echo $! > serve_8005.pid

(
    echo "[INFO] Running evaluation on PORT 8005"
  cd src/simulation/VLABench
  conda run -n vlabench \
    python -u scripts/evaluate_policy.py \
      --save-dir logs/vap \
      --n-episode 50 --policy openpi \
      --tasks select_cup \
      --eval-track personalized_vlabench --visulization --replanstep 4 --use-segmentation-guide --ref-img-path ${VAP_HOME}/datasets/train/simulation/cup1/positive_examples_cropped --port 8005 \
      > output_personalized_vlabench_8005.log 2>&1

  if [[ -f ../serve_8005.pid ]]; then
    SERVE_PID=$(cat ../serve_8005.pid)
    echo "[8005] Killing serve PID=${SERVE_PID}"
    kill "${SERVE_PID}" 2>/dev/null || true
    rm -f ../serve_8005.pid
  fi
) &


wait
echo "[INFO] All jobs finished."