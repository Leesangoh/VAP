"""
The scripts to launch auto scene load and key-point based trajectory generation.
"""
import numpy as np
import os
import json
import open3d as o3d
import mediapy
import argparse
import traceback
from dm_control import viewer
from tqdm import tqdm
from datetime import datetime
from scipy.spatial.transform import Rotation as R
from VLABench.robots import Franka
from VLABench.tasks import *
from VLABench.utils.data_utils import save_single_data, process_observations
from VLABench.utils.utils import find_key_by_value, get_logger
from VLABench.envs import load_env
from VLABench.utils.skill_lib import SkillLib
from VLABench.configs import name2config
# 맨 위 import들 아래 적당한 초기에 추가
import logging, re

class ConvergenceAbort(Exception):
    pass

PATTERN = re.compile(r"Failed to converge after 99 steps")

# 원래 로거 메서드 백업
_orig__log = logging.Logger._log

def _patched__log(self, level, msg, args, **kwargs):
    # 최종 문자열로 변환 (로그 포맷팅 반영)
    try:
        text = (msg % args) if args else str(msg)
    except Exception:
        text = str(msg)

    # WARNING 이상 + 패턴 매치 → 즉시 예외로 끊기
    if level >= logging.WARNING and PATTERN.search(text):
        raise ConvergenceAbort(text)

    return _orig__log(self, level, msg, args, **kwargs)

# 전역 패치 (한 번만)
logging.Logger._log = _patched__log

logger = logging.getLogger(__name__)

os.environ["MUJOCO_GL"] = "egl"

def get_args():
    parser = argparse.ArgumentParser(description='Generate trajectory for a task')
    parser.add_argument('--task-name', default="select_poker", type=str, help='task name')
    parser.add_argument('--record-video', default=True, help='record video')
    parser.add_argument('--save-dir', default="/media/shiduo/LENOVO_USB_HDD/dataset/VLABench")
    parser.add_argument('--n-sample', default=1, type=int, help='number of samples to generate')
    parser.add_argument('--start-id', default=0, type=int, help='start index for data storage')
    parser.add_argument('--robot', default="franka", type=str, help='robot name')
    parser.add_argument('--debug', action="store_true", default=False, help='debug mode')
    parser.add_argument('--early-stop', action="store_true", default=False, help='whether use early stop when skill failed to carry out')
    parser.add_argument('--max-episode', default=100, type=int, help='max episode number in the directory')
    parser.add_argument('--eval-unseen', default=False, action="store_true", help='evaluate unseen object categories')
    args = parser.parse_args()
    return args

def get_all_hdf5_files(directory):
    hdf5_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.hdf5'):
                hdf5_files.append(os.path.join(root, file))
    return hdf5_files

def generate_trajectory(args, index, logger, episode_config=None):

    try:

        env = load_env(args.task_name, robot=args.robot, eval=args.eval_unseen, episode_config=episode_config)
        env.reset()
        episode_config = env.save()
        
        # load key prior information and task specific variables
        target_entity = env.task.config_manager.target_entity
        instruction = env.task.get_instruction()

        # Print instruction for debugging/verification
        logger.info(f"Task Instruction: {instruction}")
        logger.info(f"Target Entity: {target_entity}")
        logger.info(f"Entities in scene: {list(env.task.entities.keys())}")

        meta_info = dict(
            target_entity=[target_entity],
            entities=list(env.task.entities.keys()),
            instruction=[instruction],
        )
        
        # register the expert sequence
        skill_seq = env.get_expert_skill_sequence()

        # start auto trajectory generation
        observations, waypoints= [], []
        if skill_seq is not None: # normal case
            for skill in skill_seq:
                # give time limit for each skill execution
                # To prevent fail of converging when the skill is hard to carry out

                try:
                    obs, waypoint, stage_success, task_success = skill(env)
                except ConvergenceAbort as e:
                    logger.warning(f"{skill} triggered convergence warning → abort this sample.")
                    env.close()
                    return False, episode_config, None  # 즉시 실패로 리턴 (리트라이로 넘어감)

                
                if args.debug:
                    for o in obs: observations.append(dict(rgb=o["rgb"]))
                else:
                    observations.extend(obs)
                    waypoints.extend(waypoint)
                if args.early_stop and not stage_success:
                    logger.warning(f"{skill} failed, early quit...")
                    break
                if task_success:
                    break
        else: # TODO: some special tasks should be handled based on the feedback
            raise NotImplementedError("No expert skill sequence found")
        
        
        if not task_success:
            logger.warning("Task failed, skip saving data")
            return task_success, episode_config, None
        else:
            logger.info("Task success, saving data")

        task_dir = os.path.join(args.save_dir, args.task_name)
        if args.record_video:
            frames = [] 
            for i, o in enumerate(observations):
                assert len(o["ee_state"]) == 8, f"ee_state should be 8-dim, got {len(o['ee_state'])}"
                o["ee_state"][7] = 1 - o["ee_state"][7] # change the state of gripper to match the real one
                print("waypoint: ", waypoints[i])
                print("ee_state: ", o["ee_state"])
                frames.append(np.vstack([np.hstack(o["rgb"][:2]), np.hstack(o["rgb"][2:4])]))
            if not os.path.exists(task_dir):
                os.makedirs(task_dir)
            mediapy.write_video(os.path.join(task_dir, f"demo_{index}_success_{task_success}.mp4"), 
                                frames, fps=10) 
        
        # timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        data_to_save = process_observations(observations)
        
        robot_position = env.robot.robot_config["position"]
        robot_frame_waypoints = [np.array(waypoint) - np.concatenate([robot_position, np.zeros(5)]) for waypoint in waypoints]
        data_to_save["trajectory"] = robot_frame_waypoints
        data_to_save["entities"] = meta_info["entities"]
        data_to_save["target_entity"] = meta_info["target_entity"]
        data_to_save["episode_config"] = json.dumps(episode_config)
        data_to_save["instruction"] =meta_info["instruction"]
        # save_single_data(data_to_save,
        #                 save_dir=task_dir,
        #                 filename=f"data_{index}.hdf5",
        #                 )
        env.close()

        return task_success, episode_config, data_to_save
    except Exception as e:
        err = traceback.TracebackException.from_exception(e)
        print("".join(err.format()))
        return False, None, None
    
        
def get_region_from_config(episode_config):
    """Extract x-region (left/middle/right) from episode config"""
    try:
        config_dict = json.loads(episode_config) if isinstance(episode_config, str) else episode_config
        components = config_dict.get('task', {}).get('components', [])
        for component in components:
            if 'painting' in component.get('name', '') or any(cat in component.get('name', '') for cat in ['_fruit', '_book', '_drink', '_toy']):
                x_pos = component.get('position', [0, 0, 0])[0]

                # Classify x region only (left/middle/right)
                if x_pos < -0.083:
                    return 'left'
                elif x_pos > 0.083:
                    return 'right'
                else:
                    return 'middle'
    except:
        pass
    return None

def load_region_stats(task_dir, start_idx):
    """Load region distribution statistics from file"""
    stats_file = os.path.join(task_dir, f"region_stats_{start_idx}.json")
    if os.path.exists(stats_file):
        with open(stats_file, 'r') as f:
            return json.load(f)
    # Initialize 3 x-regions only
    return {'left': 0, 'middle': 0, 'right': 0}

def save_region_stats(task_dir, stats, start_idx):
    """Save region distribution statistics to file"""
    stats_file = os.path.join(task_dir, f"region_stats_{start_idx}.json")
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)

def get_target_region(stats):
    """Determine which region to target for balanced sampling"""
    if sum(stats.values()) == 0:
        return None  # No preference for first sample
    # Return region with minimum count
    return min(stats, key=stats.get)

if __name__ == "__main__":
    args = get_args()
    logger = get_logger()
    task_dir = os.path.join(args.save_dir, args.task_name)

    # Load or initialize region statistics for stratified sampling
    region_stats = load_region_stats(task_dir, args.start_id)
    logger.info(f"Current region distribution: {region_stats}")

    for i in tqdm(range(args.n_sample)):
        i += args.start_id
        try:
            h5_files = get_all_hdf5_files(task_dir)
            if len(h5_files) > args.max_episode:
                logger.info(f"Task {args.task_name} has reached the maximum episode number, skip")
                break

            # Determine target x-region for balanced sampling
            target_region = get_target_region(region_stats)
            if target_region:
                logger.info(f"Targeting under-represented x-region: {target_region}")

            # Keep trying until success
            success = False
            episode_config = None
            max_retries_same_config = 5  # Try same config only 5 times
            max_region_attempts = 3  # Try only 3 times to hit target region, then accept any

            # Try to generate a config in the target region
            region_attempts = 0
            while not success:
                # Generate new random config
                success, episode_config, data_to_save = generate_trajectory(args, i, logger, episode_config=None)

                # If successful, check if we should prefer a different region for balance
                if success and target_region and region_attempts < max_region_attempts:
                    actual_region = get_region_from_config(episode_config)
                    if actual_region != target_region:
                        # This succeeded but wrong region - try a few more times
                        logger.info(f"Config succeeded in '{actual_region}' region, preferring '{target_region}'. Attempt {region_attempts + 1}/{max_region_attempts}")
                        region_attempts += 1
                        success = False  # Try again
                        continue
                    else:
                        # Hit target region!
                        logger.info(f"Successfully hit target region '{target_region}'")

            # Update region statistics after successful generation
            actual_region = get_region_from_config(episode_config)
            assert actual_region is not None, "Failed to determine region from episode config"

            save_single_data(data_to_save,
                save_dir=task_dir,
                filename=f"data_{i}.hdf5",
                )

            region_stats[actual_region] = region_stats.get(actual_region, 0) + 1
            save_region_stats(task_dir, region_stats, args.start_id)
            logger.info(f"Generated trajectory in '{actual_region}' region. Distribution: {region_stats}")

        except Exception as e:
            err = traceback.TracebackException.from_exception(e)
            print("".join(err.format()))
            raise ValueError("Error in trajectory generation loop")