CUDA_VISIBLE_DEVICES=1 python src/simulation/models/openpi_torch/scripts/serve_policy.py --port 8011 \
    policy:checkpoint \
    --policy.config=pi05_so101_all_merged_horizon_32 \
    --policy.dir="<your-path-to-policy-dir>"