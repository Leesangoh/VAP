import argparse
import glob
from pathlib import Path
import pandas as pd

import numpy as np
from scipy.stats import kruskal

from simpler_env.utils.metrics import (
    construct_unordered_trial_results,
    get_dir_stats,
    mean_maximum_rank_violation,
    pearson_correlation,
    print_all_kruskal_results,
)


# Calculate metrics for personalization tasks


def calc_pick_pen_holder_stats(root_result_dir):
    """Calculate stats for personalized pen holder picking task (Fractal dataset)"""
    print("***Pick Pen Holder (Personalization) results***")

    # Real evaluation results placeholder (update with actual results)
    pen_holder_real_success = {
        "lr_switch": {  # horizontal laying, left-right flipped
            "ours": 0.0,
        },
        "upright": {  # standing
            "ours": 0.0,
        },
        "laid_vertically": {  # laying vertically
            "ours": 0.0,
        },
    }

    ckpt_alias_keys = list(pen_holder_real_success["lr_switch"].keys())
    pen_holder_orientation_map_dict = {
        "lr_switch": "lr_switch",
        "upright": "upright",
        "laid_vertically": "laid_vertically",
    }
    n_orientations = len(pen_holder_orientation_map_dict)
    n_trials_per_ckpt_per_orientation = 25  # number of trials per checkpoint per orientation

    # Extra patterns for filtering results
    extra_pattern_require_sim_variants = ["rgb_overlay_None"]
    extra_pattern_require_visual_matching = ["rgb_overlay_google_pen_holder_real_eval_1"]

    # Get simulation variant success
    pen_holder_sim_variant_success = {
        k1: {k2: [] for k2 in ckpt_alias_keys}
        for k1 in pen_holder_orientation_map_dict.keys()
    }

    # Hardcoded variant aggregation result dirs
    base_variants = [
        "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderInScene-v0_{}_True",
    ]
    base_visual_matching_variants = []
    for visual_matching_urdf_version in [
        "None",
        "recolor_tabletop_visual_matching_1",
        "recolor_tabletop_visual_matching_2",
        "recolor_cabinet_visual_matching_1",
    ]:
        base_visual_matching_variants.append(
            "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderInScene-v0_{}_True"
            + f"_urdf_version_{visual_matching_urdf_version}"
        )

    background_variants = [
        "google_pick_pen_holder_1_v4_alt_background/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderInScene-v0_{}_True",
        "google_pick_pen_holder_1_v4_alt_background_2/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderInScene-v0_{}_True",
    ]
    lighting_variants = [
        "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderInScene-v0_{}_True_slightly_brighter_lighting_True",
        "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderInScene-v0_{}_True_slightly_darker_lighting_True",
    ]
    distractor_variants = [
        "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderDistractorInScene-v0_{}_True",
        "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderDistractorInScene-v0_{}_True_distractor_config_more",
    ]
    table_texture_variants = [
        "Baked_sc1_staging_objaverse_cabinet1_h870/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderInScene-v0_{}_True",
        "Baked_sc1_staging_objaverse_cabinet2_h870/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/GraspSinglePenHolderInScene-v0_{}_True",
    ]

    for pen_holder_orientation in pen_holder_orientation_map_dict.keys():
        for ckpt_alias in ckpt_alias_keys:
            for variant in (
                base_variants
                + background_variants
                + lighting_variants
                + distractor_variants
                + table_texture_variants
            ):
                variant = variant.format(
                    pen_holder_orientation_map_dict[pen_holder_orientation]
                )
                variant = f"{root_result_dir}/{CKPT_MAPPING[ckpt_alias]}/{variant}"
                avg_sim_success = np.mean(
                    get_dir_stats(
                        variant,
                        extra_pattern_require=extra_pattern_require_sim_variants,
                        succ_fail_pattern=["success_obj", "failure_obj"],
                    )
                )
                if np.isnan(avg_sim_success):
                    print(f"WARNING: avg_sim_success is nan for {variant}")
                pen_holder_sim_variant_success[pen_holder_orientation][ckpt_alias].append(
                    avg_sim_success
                )

            pen_holder_sim_variant_success[pen_holder_orientation][ckpt_alias] = np.mean(
                pen_holder_sim_variant_success[pen_holder_orientation][ckpt_alias]
            )

    print("-" * 20)
    for pen_holder_orientation in pen_holder_orientation_map_dict.keys():
        print(
            f"{pen_holder_orientation} sim variant avg success",
            pen_holder_sim_variant_success[pen_holder_orientation],
        )
        print(
            f"{pen_holder_orientation} real success",
            pen_holder_real_success[pen_holder_orientation],
        )
        print(
            f"{pen_holder_orientation} MMRV",
            mean_maximum_rank_violation(
                list(pen_holder_sim_variant_success[pen_holder_orientation].values()),
                list(pen_holder_real_success[pen_holder_orientation].values()),
            ),
        )
        print(
            f"{pen_holder_orientation} pearson correlation",
            pearson_correlation(
                list(pen_holder_sim_variant_success[pen_holder_orientation].values()),
                list(pen_holder_real_success[pen_holder_orientation].values()),
            ),
        )

    avg_orientation_sim_variant_results = []
    avg_orientation_real_results = []
    for ckpt_alias in ckpt_alias_keys:
        avg_orientation_sim_variant_results.append([])
        avg_orientation_real_results.append([])
        for pen_holder_orientation in pen_holder_orientation_map_dict.keys():
            avg_orientation_sim_variant_results[-1].append(
                pen_holder_sim_variant_success[pen_holder_orientation][ckpt_alias]
            )
            avg_orientation_real_results[-1].append(
                pen_holder_real_success[pen_holder_orientation][ckpt_alias]
            )
        avg_orientation_sim_variant_results[-1] = np.mean(
            avg_orientation_sim_variant_results[-1]
        )
        avg_orientation_real_results[-1] = np.mean(avg_orientation_real_results[-1])
    print("avg_orientation_sim_variant_results", avg_orientation_sim_variant_results)
    print("avg_orientation_real_results", avg_orientation_real_results)
    print(
        "mean_maximum_rank_violation(avg_orientation_sim_variant_results, avg_orientation_real_results)",
        mean_maximum_rank_violation(
            avg_orientation_sim_variant_results, avg_orientation_real_results
        ),
    )
    print(
        "pearson_correlation(avg_orientation_sim_variant_results, avg_orientation_real_results)",
        pearson_correlation(
            avg_orientation_sim_variant_results, avg_orientation_real_results
        ),
    )
    print("-" * 20)

    # Get visual matching success
    pen_holder_sim_visual_matching_success = {
        k1: {k2: [] for k2 in ckpt_alias_keys}
        for k1 in pen_holder_orientation_map_dict.keys()
    }
    for pen_holder_orientation in pen_holder_orientation_map_dict.keys():
        for ckpt_alias in ckpt_alias_keys:
            for variant in base_visual_matching_variants:
                variant = variant.format(
                    pen_holder_orientation_map_dict[pen_holder_orientation]
                )
                variant = f"{root_result_dir}/{CKPT_MAPPING[ckpt_alias]}/{variant}"
                avg_sim_success = np.mean(
                    get_dir_stats(
                        variant,
                        extra_pattern_require=extra_pattern_require_visual_matching,
                        succ_fail_pattern=["success_obj", "failure_obj"],
                    )
                )
                if np.isnan(avg_sim_success):
                    print(f"WARNING: avg_sim_success is nan for {variant}")
                pen_holder_sim_visual_matching_success[pen_holder_orientation][
                    ckpt_alias
                ].append(avg_sim_success)
            print(
                f"Orientation {pen_holder_orientation}, ckpt {ckpt_alias} all robot arm visual matching success: {pen_holder_sim_visual_matching_success[pen_holder_orientation][ckpt_alias]}"
            )
            pen_holder_sim_visual_matching_success[pen_holder_orientation][ckpt_alias] = (
                np.mean(
                    pen_holder_sim_visual_matching_success[pen_holder_orientation][
                        ckpt_alias
                    ]
                )
            )

    for pen_holder_orientation in pen_holder_orientation_map_dict.keys():
        print(
            f"{pen_holder_orientation} visual matching sim success",
            pen_holder_sim_visual_matching_success[pen_holder_orientation],
        )
        print(
            f"{pen_holder_orientation} real success",
            pen_holder_real_success[pen_holder_orientation],
        )
        print(
            f"{pen_holder_orientation} MMRV",
            mean_maximum_rank_violation(
                list(
                    pen_holder_sim_visual_matching_success[pen_holder_orientation].values()
                ),
                list(pen_holder_real_success[pen_holder_orientation].values()),
            ),
        )
        print(
            f"{pen_holder_orientation} pearson correlation",
            pearson_correlation(
                list(
                    pen_holder_sim_visual_matching_success[pen_holder_orientation].values()
                ),
                list(pen_holder_real_success[pen_holder_orientation].values()),
            ),
        )
        print_all_kruskal_results(
            construct_unordered_trial_results(
                n_trials_per_ckpt_per_orientation,
                list(
                    pen_holder_sim_visual_matching_success[pen_holder_orientation].values()
                ),
            ),
            construct_unordered_trial_results(
                n_trials_per_ckpt_per_orientation,
                list(pen_holder_real_success[pen_holder_orientation].values()),
            ),
            f"{pen_holder_orientation} kruskal:",
        )

    avg_orientation_sim_visual_matching_results = []
    avg_orientation_real_results = []
    for ckpt_alias in ckpt_alias_keys:
        avg_orientation_sim_visual_matching_results.append([])
        avg_orientation_real_results.append([])
        for pen_holder_orientation in pen_holder_orientation_map_dict.keys():
            avg_orientation_sim_visual_matching_results[-1].append(
                pen_holder_sim_visual_matching_success[pen_holder_orientation][ckpt_alias]
            )
            avg_orientation_real_results[-1].append(
                pen_holder_real_success[pen_holder_orientation][ckpt_alias]
            )
        avg_orientation_sim_visual_matching_results[-1] = np.mean(
            avg_orientation_sim_visual_matching_results[-1]
        )
        avg_orientation_real_results[-1] = np.mean(avg_orientation_real_results[-1])
    print(
        "avg_orientation_sim_visual_matching_results",
        avg_orientation_sim_visual_matching_results,
    )
    print("avg_orientation_real_results", avg_orientation_real_results)
    print(
        "mean_maximum_rank_violation(avg_orientation_sim_visual_matching_results, avg_orientation_real_results)",
        mean_maximum_rank_violation(
            avg_orientation_sim_visual_matching_results, avg_orientation_real_results
        ),
    )
    print(
        "pearson_correlation(avg_orientation_sim_visual_matching_results, avg_orientation_real_results)",
        pearson_correlation(
            avg_orientation_sim_visual_matching_results, avg_orientation_real_results
        ),
    )
    print_all_kruskal_results(
        construct_unordered_trial_results(
            n_trials_per_ckpt_per_orientation * n_orientations,
            avg_orientation_sim_visual_matching_results,
        ),
        construct_unordered_trial_results(
            n_trials_per_ckpt_per_orientation * n_orientations,
            avg_orientation_real_results,
        ),
        "avg kruskal:",
    )

    print("*" * 20)
    for _ in range(3):
        print()

    # Process results and return
    ret_dict = {}
    ret_dict["pen_holder/matching_avg"] = avg_orientation_sim_visual_matching_results
    ret_dict["pen_holder/variant_avg"] = avg_orientation_sim_variant_results
    for key, val in pen_holder_sim_visual_matching_success.items():
        ret_dict[f"pen_holder/matching/{key}"] = [succ for _, succ in val.items()]
    for key, val in pen_holder_sim_variant_success.items():
        ret_dict[f"pen_holder/variant/{key}"] = [succ for _, succ in val.items()]
    return ret_dict


def calc_move_near_stats(root_result_dir):
    """Calculate stats for personalized move near task (Fractal dataset)"""
    print("***Move Near (Personalization) results***")

    # Real evaluation results placeholder
    move_near_real_success = {
        "ours": 0.0,
    }

    ckpt_alias_keys = list(move_near_real_success.keys())
    n_trials_per_ckpt = 60  # number of trials per checkpoint

    # Extra patterns required in file name
    extra_pattern_require_sim_variants = ["rgb_overlay_None"]
    extra_pattern_require_visual_matching = ["rgb_overlay_google_move_near_real_eval_1"]

    # Get simulation variant success
    move_near_sim_variant_success = {k: [] for k in ckpt_alias_keys}

    # Hardcoded variant aggregation result dirs
    base_variants = [
        "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/MoveNearGoogleInScene-v0",
    ]
    base_visual_matching_variants = []
    for visual_matching_urdf_version in [
        "None",
        "recolor_tabletop_visual_matching_1",
        "recolor_tabletop_visual_matching_2",
        "recolor_cabinet_visual_matching_1",
    ]:
        base_visual_matching_variants.append(
            f"google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/MoveNearGoogleBakedTexInScene-v0_urdf_version_{visual_matching_urdf_version}_baked_except_bpb_orange"
        )

    background_variants = [
        "google_pick_pen_holder_1_v4_alt_background/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/MoveNearGoogleInScene-v0",
        "google_pick_pen_holder_1_v4_alt_background_2/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/MoveNearGoogleInScene-v0",
    ]
    lighting_variants = [
        "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/MoveNearGoogleInScene-v0_slightly_brighter_lighting_True",
        "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/MoveNearGoogleInScene-v0_slightly_darker_lighting_True",
    ]
    distractor_variants = [
        "google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/MoveNearGoogleInScene-v0_no_distractor_True",
    ]
    table_texture_variants = [
        "Baked_sc1_staging_objaverse_cabinet1_h870/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/MoveNearGoogleInScene-v0",
        "Baked_sc1_staging_objaverse_cabinet2_h870/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/MoveNearGoogleInScene-v0",
    ]

    for ckpt_alias in ckpt_alias_keys:
        for variant in (
            base_variants
            + background_variants
            + lighting_variants
            + distractor_variants
            + table_texture_variants
        ):
            variant = f"{root_result_dir}/{CKPT_MAPPING[ckpt_alias]}/{variant}"
            avg_sim_success = np.mean(
                get_dir_stats(
                    variant,
                    extra_pattern_require=extra_pattern_require_sim_variants,
                    succ_fail_pattern=["success_obj", "failure_obj"],
                )
            )
            if np.isnan(avg_sim_success):
                print(f"WARNING: avg_sim_success is nan for {variant}")
            move_near_sim_variant_success[ckpt_alias].append(avg_sim_success)
        move_near_sim_variant_success[ckpt_alias] = np.mean(
            move_near_sim_variant_success[ckpt_alias]
        )

    print("-" * 20)
    print("sim variant avg success", move_near_sim_variant_success)
    print("real success", move_near_real_success)
    print(
        "MMRV",
        mean_maximum_rank_violation(
            list(move_near_sim_variant_success.values()),
            list(move_near_real_success.values()),
        ),
    )
    print(
        "pearson correlation",
        pearson_correlation(
            list(move_near_sim_variant_success.values()),
            list(move_near_real_success.values()),
        ),
    )
    print("-" * 20)

    # Get visual matching success
    move_near_sim_visual_matching_success = {k: [] for k in ckpt_alias_keys}
    for ckpt_alias in ckpt_alias_keys:
        for variant in base_visual_matching_variants:
            variant = f"{root_result_dir}/{CKPT_MAPPING[ckpt_alias]}/{variant}"
            avg_sim_success = np.mean(
                get_dir_stats(
                    variant,
                    extra_pattern_require=extra_pattern_require_visual_matching,
                    succ_fail_pattern=["success_obj", "failure_obj"],
                )
            )
            if np.isnan(avg_sim_success):
                print(f"WARNING: avg_sim_success is nan for {variant}")
            move_near_sim_visual_matching_success[ckpt_alias].append(avg_sim_success)

        print(
            f"Ckpt {ckpt_alias} all robot arm visual matching success: {move_near_sim_visual_matching_success[ckpt_alias]}"
        )
        move_near_sim_visual_matching_success[ckpt_alias] = np.mean(
            move_near_sim_visual_matching_success[ckpt_alias]
        )

    print("sim visual matching success", move_near_sim_visual_matching_success)
    print("real success", move_near_real_success)
    print(
        "visual matching MMRV",
        mean_maximum_rank_violation(
            list(move_near_sim_visual_matching_success.values()),
            list(move_near_real_success.values()),
        ),
    )
    print(
        "visual matching pearson correlation",
        pearson_correlation(
            list(move_near_sim_visual_matching_success.values()),
            list(move_near_real_success.values()),
        ),
    )
    print_all_kruskal_results(
        construct_unordered_trial_results(
            n_trials_per_ckpt, list(move_near_sim_visual_matching_success.values())
        ),
        construct_unordered_trial_results(
            n_trials_per_ckpt, list(move_near_real_success.values())
        ),
        "avg kruskal:",
    )

    print("*" * 20)
    for _ in range(3):
        print()

    ret_dict = {}
    ret_dict["move_near/variant"] = [
        succ for _, succ in move_near_sim_variant_success.items()
    ]
    ret_dict["move_near/matching"] = [
        succ for _, succ in move_near_sim_visual_matching_success.items()
    ]
    return ret_dict


def calc_bridge_put_on_env_stats(root_result_dir):
    """Calculate stats for personalized Bridge dataset tasks"""
    print("***Bridge Put On Env (Personalization) results***")

    # Real evaluation results placeholder
    real_partial_success_dict = {
        "put_camera_on_tablecloth": {
            "ours": 0.0,
        },
        "put_owl_ornament_on_plate": {
            "ours": 0.0,
        },
        "pick_shaver": {
            "ours": 0.0,
        },
        "put_cup_straw_in_basket": {
            "ours": 0.0,
        },
    }
    real_success_dict = {
        "put_camera_on_tablecloth": {
            "ours": 0.0,
        },
        "put_owl_ornament_on_plate": {
            "ours": 0.0,
        },
        "pick_shaver": {
            "ours": 0.0,
        },
        "put_cup_straw_in_basket": {
            "ours": 0.0,
        },
    }

    tasks = list(real_success_dict.keys())
    ckpt_alias_keys = list(real_success_dict[tasks[0]].keys())
    n_trials_per_ckpt = 24  # number of trials per checkpoint

    # Extra patterns required in file name
    extra_pattern_require_visual_matching = {
        "put_camera_on_tablecloth": "rgb_overlay_bridge_real_eval_1",
        "put_owl_ornament_on_plate": "rgb_overlay_bridge_real_eval_1",
        "pick_shaver": "rgb_overlay_bridge_real_eval_1",
        "put_cup_straw_in_basket": "rgb_overlay_bridge_sink",
    }

    # Hardcoded visual matching variants
    base_visual_matching_variants_dict = {
        "put_camera_on_tablecloth": [
            "bridge_table_1_v1/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PutCameraOnTableClothInScene-v0",
        ],
        "put_owl_ornament_on_plate": [
            "bridge_table_1_v1/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PutOwlOrnamentOnPlateInScene-v0",
        ],
        "pick_shaver": [
            "bridge_table_1_v1/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PickShaverBakedTexInScene-v0",
        ],
        "put_cup_straw_in_basket": [
            "bridge_table_1_v2/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PutCupStrawInBasketScene-v0",
        ],
    }

    # Success pattern
    succ_fail_pattern = ["success_obj_episode", "failure_obj_episode"]
    # Partial success pattern (grasping)
    partial_succ_fail_pattern = ["is_src_obj_grasped_True", "is_src_obj_grasped_False"]

    # Get visual matching success
    ret_dict = {}
    for task in tasks:
        real_success = real_success_dict[task]
        real_partial_success = real_partial_success_dict[task]
        print("*" * 10, f"Results for {task}", "*" * 10)

        sim_visual_matching_success = {k: [] for k in ckpt_alias_keys}
        sim_visual_matching_partial_success = {k: [] for k in ckpt_alias_keys}
        for ckpt_alias in ckpt_alias_keys:
            base_visual_matching_variants = base_visual_matching_variants_dict[task]
            for variant in base_visual_matching_variants:
                variant = f"{root_result_dir}/{CKPT_MAPPING[ckpt_alias]}/{variant}"
                avg_sim_success = np.mean(
                    get_dir_stats(
                        variant,
                        extra_pattern_require=extra_pattern_require_visual_matching[
                            task
                        ],
                        succ_fail_pattern=succ_fail_pattern,
                    )
                )
                avg_sim_partial_success = np.mean(
                    get_dir_stats(
                        variant,
                        extra_pattern_require=extra_pattern_require_visual_matching[
                            task
                        ],
                        succ_fail_pattern=partial_succ_fail_pattern,
                    )
                )
                if np.isnan(avg_sim_success) or np.isnan(avg_sim_partial_success):
                    print(f"WARNING: avg_sim_success is nan for {variant}")
                sim_visual_matching_success[ckpt_alias].append(avg_sim_success)
                sim_visual_matching_partial_success[ckpt_alias].append(
                    avg_sim_partial_success
                )
            sim_visual_matching_success[ckpt_alias] = np.mean(
                sim_visual_matching_success[ckpt_alias]
            )
            sim_visual_matching_partial_success[ckpt_alias] = np.mean(
                sim_visual_matching_partial_success[ckpt_alias]
            )

        print(
            "sim visual matching partial success", sim_visual_matching_partial_success
        )
        print("real partial success", real_partial_success)
        print(
            "visual matching MMRV (partial success)",
            mean_maximum_rank_violation(
                list(sim_visual_matching_partial_success.values()),
                list(real_partial_success.values()),
            ),
        )
        print(
            "visual matching pearson correlation (partial success) ",
            pearson_correlation(
                list(sim_visual_matching_partial_success.values()),
                list(real_partial_success.values()),
            ),
        )
        print_all_kruskal_results(
            construct_unordered_trial_results(
                n_trials_per_ckpt, list(sim_visual_matching_partial_success.values())
            ),
            construct_unordered_trial_results(
                n_trials_per_ckpt, list(real_partial_success.values())
            ),
            "avg kruskal (partial success):",
        )

        print("sim visual matching success", sim_visual_matching_success)
        print("real success", real_success)
        print(
            "visual matching MMRV",
            mean_maximum_rank_violation(
                list(sim_visual_matching_success.values()), list(real_success.values())
            ),
        )
        print(
            "visual matching pearson correlation",
            pearson_correlation(
                list(sim_visual_matching_success.values()), list(real_success.values())
            ),
        )
        print_all_kruskal_results(
            construct_unordered_trial_results(
                n_trials_per_ckpt, list(sim_visual_matching_success.values())
            ),
            construct_unordered_trial_results(
                n_trials_per_ckpt, list(real_success.values())
            ),
            "avg kruskal:",
        )

        print("*" * 20)
        for _ in range(3):
            print()

        ret_dict[f"{task}/matching_partial"] = [
            succ for _, succ in sim_visual_matching_partial_success.items()
        ]
        ret_dict[f"{task}/matching_entire"] = [
            succ for _, succ in sim_visual_matching_success.items()
        ]

    return ret_dict


# Define checkpoint alias-to-directory mapping
CKPT_MAPPING = {
    "ours": "TODO",
}

parser = argparse.ArgumentParser()
parser.add_argument(
    "--log-dir-root", type=str, default="./results/", help="log directory"
)
args = parser.parse_args()

# Replace the CKPT_MAPPING with the actual checkpoint directories
CKPT_MAPPING["ours"] = Path(args.log_dir_root).name

pick_pen_holder_results = calc_pick_pen_holder_stats(str(Path(args.log_dir_root).parent))
move_near_results = calc_move_near_stats(str(Path(args.log_dir_root).parent))
bridge_put_on_results = calc_bridge_put_on_env_stats(str(Path(args.log_dir_root).parent))

results = {
    **pick_pen_holder_results,
    **move_near_results,
    **bridge_put_on_results,
    "ckpt_name": ["ours"],
}

df = pd.DataFrame(results)
df.loc[0, "ckpt_name"] = CKPT_MAPPING["ours"]
df.to_csv(f"{args.log_dir_root}/results.csv", index=False, float_format="%.3f")
print("\n" + "="*80)
print("FINAL RESULTS SUMMARY")
print("="*80)
print(df)
print("\n")
exit(0)
