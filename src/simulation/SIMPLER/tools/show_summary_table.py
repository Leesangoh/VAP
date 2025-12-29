"""
Create a clean summary table of all results
"""
import argparse
from pathlib import Path
import pandas as pd
from glob import glob


def get_task_metrics(task_dir, overlay_pattern):
    """Get metrics from video filenames in a task directory"""
    video_files = glob(f"{task_dir}/**/*.mp4", recursive=True)
    video_files = [f for f in video_files if overlay_pattern in f]

    if not video_files:
        return None

    total = len(video_files)
    success = sum(1 for f in video_files if 'success_obj' in f)
    moved_correct = sum(1 for f in video_files if 'moved_correct_obj_True' in f)
    grasped = sum(1 for f in video_files if ('grasped_True' in f or 'is_src_obj_grasped_True' in f))

    return {
        'n': total,
        'success': f"{success}/{total} ({success/total*100:.0f}%)",
        'correct_move': f"{moved_correct}/{total} ({moved_correct/total*100:.0f}%)",
        'grasp': f"{grasped}/{total} ({grasped/total*100:.0f}%)",
    }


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
    checkpoint_dirs = sorted([d for d in results_dir.iterdir() if d.is_dir()])

    print("\n" + "="*100)
    print("PERSONALIZATION EVALUATION SUMMARY")
    print("="*100)

    # Fractal Tasks Summary
    print("\n📊 FRACTAL TASKS (Pen Holder + Move Near)")
    print("-"*100)

    fractal_rows = []
    for ckpt_dir in checkpoint_dirs:
        ckpt_name = ckpt_dir.name.split('_')[0]  # Get 'bridge' or 'fractal'

        base = f"{ckpt_dir}/google_pick_pen_holder_1_v4/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner"

        # Pick Pen Holder - all orientations combined
        pen_holder_all = []
        for orient in ['lr_switch', 'upright', 'laid_vertically']:
            task_dir = f"{base}/GraspSinglePenHolderInScene-v0_{orient}_True"
            metrics = get_task_metrics(task_dir, "rgb_overlay_None")
            if metrics:
                pen_holder_all.append(metrics)

        if pen_holder_all:
            # Aggregate across orientations
            total_n = sum(m['n'] for m in pen_holder_all)
            total_success = sum(int(m['success'].split('/')[0]) for m in pen_holder_all)
            total_correct = sum(int(m['correct_move'].split('/')[0]) for m in pen_holder_all)
            total_grasp = sum(int(m['grasp'].split('/')[0]) for m in pen_holder_all)

            fractal_rows.append({
                'Checkpoint': ckpt_name.upper(),
                'Task': 'Pick Pen Holder (All)',
                'Success': f"{total_success}/{total_n} ({total_success/total_n*100:.0f}%)",
                'Correct Movement': f"{total_correct}/{total_n} ({total_correct/total_n*100:.0f}%)",
                'Grasp': f"{total_grasp}/{total_n} ({total_grasp/total_n*100:.0f}%)",
            })

        # Move Near
        move_near_dir = f"{base}/MoveNearGoogleInScene-v0"
        metrics = get_task_metrics(move_near_dir, "rgb_overlay_None")
        if metrics:
            fractal_rows.append({
                'Checkpoint': ckpt_name.upper(),
                'Task': 'Move Near',
                'Success': metrics['success'],
                'Correct Movement': metrics['correct_move'],
                'Grasp': metrics['grasp'],
            })

    if fractal_rows:
        df = pd.DataFrame(fractal_rows)
        print(df.to_string(index=False))
    else:
        print("No Fractal task results found")

    # Bridge Tasks Summary
    print("\n\n📊 BRIDGE TASKS (Personalized Manipulation)")
    print("-"*100)

    bridge_tasks = {
        'Camera→Tablecloth': ('bridge_table_1_v1/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PutCameraOnTableClothInScene-v0', 'rgb_overlay_bridge_real_eval_1'),
        'Owl→Plate': ('bridge_table_1_v1/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PutOwlOrnamentOnPlateInScene-v0', 'rgb_overlay_bridge_real_eval_1'),
        'Pick Shaver': ('bridge_table_1_v1/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PickShaverBakedTexInScene-v0', 'rgb_overlay_bridge_real_eval_1'),
        'Cup→Basket': ('bridge_table_1_v2/arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos/PutCupStrawInBasketScene-v0', 'rgb_overlay_bridge_sink'),
    }

    bridge_rows = []
    for ckpt_dir in checkpoint_dirs:
        ckpt_name = ckpt_dir.name.split('_')[0]

        for task_short, (task_path, overlay) in bridge_tasks.items():
            task_dir = f"{ckpt_dir}/{task_path}"
            metrics = get_task_metrics(task_dir, overlay)

            if metrics:
                # For bridge, also get episode success
                video_files = glob(f"{task_dir}/**/*.mp4", recursive=True)
                video_files = [f for f in video_files if overlay in f]
                total = len(video_files)
                episode_success = sum(1 for f in video_files if 'success_obj_episode' in f)

                bridge_rows.append({
                    'Checkpoint': ckpt_name.upper(),
                    'Task': task_short,
                    'Episode Success': f"{episode_success}/{total} ({episode_success/total*100:.0f}%)",
                    'Grasp': metrics['grasp'],
                    'Correct Movement': metrics['correct_move'],
                })

    if bridge_rows:
        df = pd.DataFrame(bridge_rows)
        print(df.to_string(index=False))
    else:
        print("No Bridge task results found")

    # Overall Statistics
    print("\n\n📈 OVERALL STATISTICS")
    print("-"*100)

    stats = []
    for ckpt_dir in checkpoint_dirs:
        ckpt_name = ckpt_dir.name

        # Count total episodes
        all_videos = glob(f"{ckpt_dir}/**/*.mp4", recursive=True)
        total_episodes = len(all_videos)
        total_success = sum(1 for f in all_videos if 'success_obj' in f)
        total_correct = sum(1 for f in all_videos if 'moved_correct_obj_True' in f)

        if total_episodes > 0:
            stats.append({
                'Checkpoint': ckpt_name,
                'Total Episodes': total_episodes,
                'Overall Success Rate': f"{total_success/total_episodes*100:.1f}%",
                'Overall Correct Movement': f"{total_correct/total_episodes*100:.1f}%",
            })

    if stats:
        df = pd.DataFrame(stats)
        print(df.to_string(index=False))

    print("\n" + "="*100)
    print("\n💡 TIP: Use 'python tools/show_results_clean.py' for detailed per-orientation results\n")


if __name__ == "__main__":
    main()
