"""
Clean results viewer - shows only non-NaN metrics in pretty tables
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from simpler_env.utils.metrics import get_dir_stats

def get_metrics_from_videos(video_dir, extra_pattern=""):
    """Extract metrics directly from video filenames"""
    if not Path(video_dir).exists():
        return None

    # Get all results
    results = get_dir_stats(
        video_dir,
        extra_pattern_require=[extra_pattern] if extra_pattern else [],
        succ_fail_pattern=["success_obj", "failure_obj"]
    )

    if not results:
        return None

    # Count metrics from filenames
    from glob import glob
    video_files = glob(f"{video_dir}/**/*.mp4", recursive=True)

    if not video_files:
        return None

    total = 0
    success = 0
    moved_correct = 0
    grasped = 0

    for fname in video_files:
        if extra_pattern and extra_pattern not in fname:
            continue

        total += 1

        if "success_obj" in fname:
            success += 1

        if "moved_correct_obj_True" in fname:
            moved_correct += 1

        if "grasped_True" in fname or "is_src_obj_grasped_True" in fname:
            grasped += 1

    if total == 0:
        return None

    return {
        'total': total,
        'success_rate': success / total,
        'correct_movement_rate': moved_correct / total,
        'grasp_rate': grasped / total,
    }


def show_fractal_results(checkpoint_dir):
    """Show Fractal (pen holder + move near) results"""
    print("\n" + "="*80)
    print(f"FRACTAL TASKS RESULTS: {Path(checkpoint_dir).name}")
    print("="*80)

    results = []

    # Pick Pen Holder - different orientations
    pen_holder_orientations = {
        'Horizontal (LR-switch)': 'lr_switch',
        'Standing (Upright)': 'upright',
        'Vertical (Laid)': 'laid_vertically'
    }

    base_path = f"{checkpoint_dir}/google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner"

    for orientation_name, orientation_key in pen_holder_orientations.items():
        # Variant aggregation (rgb_overlay_None)
        variant_dir = f"{base_path}/GraspSinglePenHolderInScene-v0_{orientation_key}_True"
        metrics = get_metrics_from_videos(variant_dir, "rgb_overlay_None")

        if metrics:
            results.append({
                'Task': f'Pick Pen Holder - {orientation_name}',
                'Type': 'Variant Agg',
                'Episodes': metrics['total'],
                'Success Rate': f"{metrics['success_rate']*100:.1f}%",
                'Correct Movement': f"{metrics['correct_movement_rate']*100:.1f}%",
                'Grasp Rate': f"{metrics['grasp_rate']*100:.1f}%",
            })

        # Visual matching (rgb_overlay_google_pen_holder_real_eval_1)
        for urdf in ['None', 'recolor_tabletop_visual_matching_1', 'recolor_tabletop_visual_matching_2', 'recolor_cabinet_visual_matching_1']:
            vm_dir = f"{base_path}/GraspSinglePenHolderInScene-v0_{orientation_key}_True_urdf_version_{urdf}"
            metrics = get_metrics_from_videos(vm_dir, "rgb_overlay_google_pen_holder_real_eval_1")

            if metrics:
                results.append({
                    'Task': f'Pick Pen Holder - {orientation_name}',
                    'Type': f'Visual Match ({urdf.split("_")[-1]})',
                    'Episodes': metrics['total'],
                    'Success Rate': f"{metrics['success_rate']*100:.1f}%",
                    'Correct Movement': f"{metrics['correct_movement_rate']*100:.1f}%",
                    'Grasp Rate': f"{metrics['grasp_rate']*100:.1f}%",
                })

    # Move Near
    move_near_dir = f"{base_path}/MoveNearGoogleInScene-v0"
    metrics = get_metrics_from_videos(move_near_dir, "rgb_overlay_None")

    if metrics:
        results.append({
            'Task': 'Move Near',
            'Type': 'Variant Agg',
            'Episodes': metrics['total'],
            'Success Rate': f"{metrics['success_rate']*100:.1f}%",
            'Correct Movement': f"{metrics['correct_movement_rate']*100:.1f}%",
            'Grasp Rate': f"{metrics['grasp_rate']*100:.1f}%",
        })

    # Move Near Visual Matching
    for urdf in ['None', 'recolor_tabletop_visual_matching_1', 'recolor_tabletop_visual_matching_2', 'recolor_cabinet_visual_matching_1']:
        vm_dir = f"{base_path}/MoveNearGoogleBakedTexInScene-v0_urdf_version_{urdf}_baked_except_bpb_orange"
        metrics = get_metrics_from_videos(vm_dir, "rgb_overlay_google_move_near_real_eval_1")

        if metrics:
            results.append({
                'Task': 'Move Near',
                'Type': f'Visual Match ({urdf.split("_")[-1]})',
                'Episodes': metrics['total'],
                'Success Rate': f"{metrics['success_rate']*100:.1f}%",
                'Correct Movement': f"{metrics['correct_movement_rate']*100:.1f}%",
                'Grasp Rate': f"{metrics['grasp_rate']*100:.1f}%",
            })

    if results:
        df = pd.DataFrame(results)
        print("\n" + df.to_string(index=False))
    else:
        print("\n❌ No Fractal task results found")

    return results


def show_bridge_results(checkpoint_dir):
    """Show Bridge dataset results"""
    print("\n" + "="*80)
    print(f"BRIDGE TASKS RESULTS: {Path(checkpoint_dir).name}")
    print("="*80)

    results = []

    bridge_tasks = {
        'Put Camera on Tablecloth': {
            'path': 'bridge_table_1_v1/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PutCameraOnTableClothInScene-v0',
            'overlay': 'rgb_overlay_bridge_real_eval_1',
        },
        'Put Owl Ornament on Plate': {
            'path': 'bridge_table_1_v1/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PutOwlOrnamentOnPlateInScene-v0',
            'overlay': 'rgb_overlay_bridge_real_eval_1',
        },
        'Pick Shaver': {
            'path': 'bridge_table_1_v1/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PickShaverBakedTexInScene-v0',
            'overlay': 'rgb_overlay_bridge_real_eval_1',
        },
        'Put Cup/Straw in Basket': {
            'path': 'bridge_table_1_v2/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PutCupStrawInBasketScene-v0',
            'overlay': 'rgb_overlay_bridge_sink',
        },
    }

    for task_name, task_info in bridge_tasks.items():
        task_dir = f"{checkpoint_dir}/{task_info['path']}"

        if not Path(task_dir).exists():
            continue

        # Get episode-based results
        from glob import glob
        video_files = glob(f"{task_dir}/**/*.mp4", recursive=True)
        video_files = [f for f in video_files if task_info['overlay'] in f]

        if not video_files:
            continue

        total = len(video_files)
        success = sum(1 for f in video_files if 'success_obj_episode' in f)
        grasped = sum(1 for f in video_files if 'is_src_obj_grasped_True' in f)
        moved_correct = sum(1 for f in video_files if 'moved_correct_obj_True' in f)
        on_target = sum(1 for f in video_files if 'src_on_target_True' in f)

        results.append({
            'Task': task_name,
            'Episodes': total,
            'Success Rate': f"{success/total*100:.1f}%",
            'Grasp Rate': f"{grasped/total*100:.1f}%",
            'Correct Movement': f"{moved_correct/total*100:.1f}%",
            'On Target': f"{on_target/total*100:.1f}%",
        })

    if results:
        df = pd.DataFrame(results)
        print("\n" + df.to_string(index=False))
    else:
        print("\n❌ No Bridge task results found")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./results/results_zepa",
        help="Directory containing checkpoint subdirectories"
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    if not results_dir.exists():
        print(f"❌ Error: Directory {results_dir} does not exist")
        return

    # Find all checkpoint subdirectories
    checkpoint_dirs = sorted([d for d in results_dir.iterdir() if d.is_dir()])

    if not checkpoint_dirs:
        print(f"❌ Error: No checkpoint subdirectories found in {results_dir}")
        return

    print("\n" + "🔍 PERSONALIZATION EVALUATION RESULTS" + "\n")
    print(f"Found {len(checkpoint_dirs)} checkpoint(s)")

    for ckpt_dir in checkpoint_dirs:
        # Try Fractal tasks
        fractal_results = show_fractal_results(ckpt_dir)

        # Try Bridge tasks
        bridge_results = show_bridge_results(ckpt_dir)

        if not fractal_results and not bridge_results:
            print(f"\n❌ No results found for {ckpt_dir.name}")

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("\nMetric Definitions:")
    print("  • Success Rate: Task completed successfully")
    print("  • Correct Movement: Robot moved the correct/target object")
    print("  • Grasp Rate: Robot successfully grasped an object")
    print("  • On Target: Object placed on target location (Bridge tasks only)")
    print()


if __name__ == "__main__":
    main()
