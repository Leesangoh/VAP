import os
import argparse
import json
from VLABench.evaluation.evaluator import Evaluator
from VLABench.evaluation.model.policy.openvla import OpenVLA
from VLABench.evaluation.model.policy.base import RandomPolicy
from VLABench.tasks import *
from VLABench.robots import *
from PIL import Image
import numpy as np

os.environ["MUJOCO_GL"] = "glx"

task_dict = {
    "select_leather_bag": "bag1",
    "select_shoe": "shoe1",
    "select_cat_figurine": "cat1",
    "select_miniature_house": "house1",
    "select_cup": "cup1",
}

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Specific tasks to run, work when eval-track is None",
    )
    parser.add_argument(
        "--eval-track",
        default=None,
        type=str,
        choices=[
            "personalized_vlabench",
            "select_painting_wo_button_evaluation"
        ],
        help="The evaluation track to run",
    )
    parser.add_argument(
        "--n-episode",
        default=1,
        type=int,
        help="The number of episodes to evaluate for a task",
    )
    parser.add_argument("--policy", default="openvla", help="The policy to evaluate")
    parser.add_argument(
        "--model_ckpt",
        default="/remote-home1/sdzhang/huggingface/openvla-7b",
        help="The base model checkpoint path",
    )
    parser.add_argument(
        "--lora_ckpt",
        default="/remote-home1/pjliu/openvla/weights/vlabench/select_fruit+CSv1+lora/",
        help="The lora checkpoint path",
    )
    parser.add_argument(
        "--save-dir",
        default="logs",
        help="The directory to save the evaluation results",
    )
    parser.add_argument(
        "--visulization",
        action="store_true",
        default=False,
        help="Whether to visualize the episodes",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["success_rate"],
        choices=["success_rate", "intention_score", "progress_score"],
        help="The metrics to evaluate",
    )
    parser.add_argument(
        "--host", default="localhost", type=str, help="The host to the remote server"
    )
    parser.add_argument(
        "--port", default=8000, type=int, help="The port to the remote server"
    )
    parser.add_argument("--replanstep", default=4, type=int, help="The step to replan")
    parser.add_argument(
        "--use-vap",
        action="store_true",
        default=False,
        help="Whether to use segmentation guide for personalization",
    )
    parser.add_argument(
        "--ref-img-path",
        type=str,
        default=None,
        help="Path to reference images for segmentation guide",
    )
    args = parser.parse_args()
    return args


def evaluate(args):
    episode_config = None
    if args.eval_track is not None:
        args.save_dir = os.path.join(args.save_dir, args.eval_track)
        with open(
            os.path.join(
                os.getenv("VLABENCH_ROOT"),
                "configs/evaluation/tracks",
                f"{args.eval_track}.json",
            ),
            "r",
        ) as f:
            episode_config = json.load(f)
            tasks = list(episode_config.keys())
    if args.tasks is not None:
        tasks = args.tasks
    assert isinstance(tasks, list)

    evaluator = Evaluator(
        tasks=tasks,
        n_episodes=args.n_episode,
        episode_config=episode_config,
        max_substeps=1,  # repeat step in simulation
        save_dir=args.save_dir,
        visulization=args.visulization,
        metrics=args.metrics
    )
    if args.policy.lower() == "openvla":
        policy = OpenVLA(
            model_ckpt=args.model_ckpt,
            lora_ckpt=args.lora_ckpt,
            norm_config_file=os.path.join(
                os.getenv("VLABENCH_ROOT"), "configs/model/openvla_config.json"
            ),  # TODO: re-compuate the norm state by your own dataset
        )
    elif args.policy.lower() == "gr00t":
        from VLABench.evaluation.model.policy.gr00t import Gr00tPolicy

        policy = Gr00tPolicy(
            host=args.host, port=args.port, replan_steps=args.replanstep
        )
    elif args.policy.lower() == "openpi":
        from VLABench.evaluation.model.policy.openpi import OpenPiPolicy

        print("Loading OpenPiPolicy with host:", args.host, "and port:", args.port)

        # Setup personalization info if using segmentation guide
        personalization_info = None
        if args.use_vap:
            assert len(tasks) == 1, "Segmentation guide currently supports single task only."
            personalization_info = {
                "ref_img_path": args.ref_img_path,
                "name": task_dict[tasks[0]],
                "query": "object"
            }

        policy = OpenPiPolicy(
            host=args.host,
            port=args.port,
            replan_steps=args.replanstep,
            use_vap=args.use_vap,
            personalization_info=personalization_info
        )
    elif args.policy.lower() == "static":
        from VLABench.evaluation.model.policy.base import StaticPolicy

        policy = StaticPolicy(None)
    else:
        policy = RandomPolicy(None)

    result = evaluator.evaluate(policy, args)
    os.makedirs(
        os.path.join(args.save_dir, args.policy, args.eval_track), exist_ok=True
    )
    with open(
        os.path.join(
            args.save_dir, args.policy, args.eval_track, "evaluation_result.json"
        ),
        "w",
    ) as f:
        json.dump(result, f)


if __name__ == "__main__":
    print("Entered to Main!!")
    args = get_args()
    evaluate(args)
