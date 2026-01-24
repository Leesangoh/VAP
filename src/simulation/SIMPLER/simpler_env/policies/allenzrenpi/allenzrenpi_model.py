## must-have functions: step, visualize_epoch, reset

from typing import Optional, Sequence, List
import os
import matplotlib.pyplot as plt
import numpy as np
from collections import deque
from PIL import Image
import torch
import cv2 as cv
from simpler_env.utils.action.action_ensemble import ActionEnsembler
from omegaconf import OmegaConf
import time
#from simpler_env.policies.allenzrenpi.vlm_src.vlm import VLM
from simpler_env.policies.allenzrenpi.personalized_segmenter import get_personalized_segmenter
try:
    from simpler_env.policies.allenzrenpi.allenzrenpi_src.model.vla.pizero import (
        PiZeroInference,
    )
    from simpler_env.policies.allenzrenpi.allenzrenpi_src.agent.env_adapter.simpler import (
        BridgeSimplerAdapter,
        EDRSimplerAdapter,
    )
except ImportError as e:
    raise ImportError(
        f"Could not import open-pi-zero modules. Make sure the path is correct: {e}"
    )

PO_DICT = {
    "PutOwlOrnamentOnPlateInScene-v0": "owl_ornament1",
    "PickShaverBakedTexInScene-v0": "shaver1",
    "PutCameraOnTableClothInScene-v0": "camera1",
    "PutCupStrawInBasketScene-v0": "cup_straw1",
    "MoveNearGoogleInScene-v0": "bottle1",
    "MoveNearGoogleBakedTexInScene-v0": "bottle1",
    "GraspSinglePenHolderInScene-v0": "pen_holder1",
    "GraspSinglePenHolderDistractorInScene-v0": "pen_holder1",
    "GraspSinglePenHolderAltGoogleCameraInScene-v0": "pen_holder1",
    "GraspSinglePenHolderAltGoogleCamera2InScene-v0": "pen_holder1",
}


class AllenzrenPiInference:
    def __init__(
        self,
        saved_model_path: str = "/path/to/open-pi-zero/checkpoint",
        unnorm_key: Optional[str] = None,
        policy_setup: str = "widowx_bridge",
        exec_horizon: int = 4,
        image_size: list[int] = [224, 224],
        action_scale: float = 1.0,
        action_ensemble_temp: float = -0.8,
        use_torch_compile: bool = True,
        use_vap: bool = False,
        reference_image_path: Optional[str] = None,
        vap_mode: str = "full",
        vap_rewrite_template: str = "color",
        vap_agg: str = "vote",
        vap_k: int = 0,
        vap_ref_sampling: str = "random",
        vap_seed: int = 0,
        vap_prompt_type: str = "mask",
        vap_alpha: float = 0.5,
        env_name: Optional[str] = None,
    ) -> None:
        assert env_name is not None, "env_name must be provided."
        self.env_name = env_name
        gpu_idx = os.environ.get("GPU_IDX", 0)
        self.device = f"cuda:{gpu_idx}"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        if policy_setup == "widowx_bridge":
            unnorm_key = "bridge_orig/1.0.0" if unnorm_key is None else unnorm_key
            action_ensemble = True
            self.sticky_gripper_num_repeat = 1
            self.config_path = (
                "simpler_env/policies/allenzrenpi/config/eval/bridge.yaml"
            )
        elif policy_setup == "google_robot":
            unnorm_key = (
                "fractal20220817_data/0.1.0" if unnorm_key is None else unnorm_key
            )
            action_ensemble = True
            self.sticky_gripper_num_repeat = 10
            task_type = "apple"  # Any task_type (apple, coke, drawer, move) is okay. No difference in config.
            self.config_path = (
                f"simpler_env/policies/allenzrenpi/config/eval/fractal_{task_type}.yaml"
            )
        else:
            raise NotImplementedError(
                f"Policy setup {policy_setup} not supported for open-pi-zero models."
            )

        self.policy_setup = policy_setup
        self.unnorm_key = unnorm_key
        self.saved_model_path = saved_model_path
        self.image_used_for_segmentation = None

        project_root = os.environ.get("VAP_HOME", None)
        assert project_root is not None, "Please set VAP_HOME environment variable to the project root path."

        # Environment adapter
        if policy_setup == "widowx_bridge":
            self.env_adapter = BridgeSimplerAdapter(
                dataset_statistics_path=f"{project_root}/src/simulation/SIMPLER/simpler_env/policies/allenzrenpi/config/bridge_statistics.json",
                pretrained_model_path=os.environ.get(
                    "HF_HOME", "/tmp"
                )  # adjust to your model path
                + "/paligemma-3b-pt-224",
                tokenizer_padding="max_length",
                max_seq_len=276,
                num_image_tokens=256,
                image_size=image_size,
            )
        elif policy_setup == "google_robot":
            self.env_adapter = EDRSimplerAdapter(
                dataset_statistics_path=f"{project_root}/src/simulation/SIMPLER/simpler_env/policies/allenzrenpi/config/fractal_statistics.json",
                pretrained_model_path=os.environ.get("HF_HOME", "/tmp")
                + "/paligemma-3b-pt-224",
                tokenizer_padding="max_length",
                max_seq_len=276,
                num_image_tokens=256,
                image_size=image_size,
            )

        print(f"*** policy_setup: {policy_setup}, unnorm_key: {unnorm_key} ***")

        # Load config
        cfg = OmegaConf.load(self.config_path)

        # Model
        dtype = torch.bfloat16 if cfg.get("use_bf16", False) else torch.float32
        self.dtype = dtype

        self.vap_mode = vap_mode
        self.vap_rewrite_template = vap_rewrite_template
        self.vap_agg = vap_agg
        self.vap_k = vap_k
        self.vap_ref_sampling = vap_ref_sampling
        self.vap_seed = vap_seed
        self.vap_prompt_type = vap_prompt_type
        self.vap_alpha = vap_alpha

        self.vap_enabled = bool(use_vap) and vap_mode != "off"
        self.vap_prompt_enabled = self.vap_enabled and vap_mode in ("full", "mask_only")
        self.vap_rewrite_enabled = self.vap_enabled and vap_mode in ("full", "rewrite_only")

        self.vap_object_name = self._infer_object_name(reference_image_path)

        # Initialize VAP segmenter if enabled
        if self.vap_prompt_enabled and reference_image_path:
            ref_paths = self._resolve_reference_paths(reference_image_path)
            if vap_k > 0:
                ref_paths = self._subsample_reference_paths(
                    ref_paths, vap_k, vap_ref_sampling, vap_seed
                )
            # Extract object name from reference_image_path
            # Example: /path/to/owl_ornament1/positive_examples_cropped → owl_ornament1
            object_name = self.vap_object_name

            self.segmenter = get_personalized_segmenter(
                device=self.device,
                det_model_id="IDEA-Research/grounding-dino-tiny",
                embed_backend="dinov2",
                dino_model_id="facebook/dinov2-base",
                sam_model_id="facebook/sam2.1-hiera-tiny",
                dino_pool="cls",
                embed_batch_size=16,
                embed_amp=True,
                box_threshold=0.25,
                text_threshold=0.20,
                nms_iou=0.5,
                max_boxes=50,
                crop_padding_ratio=0.02,
                verbose=False,
            )

            self.segmenter.preembed_reference(
                ref_folder_path=reference_image_path,
                name=object_name,
                dino_model_id="facebook/dinov2-base",
                dino_pool="cls",
                ref_paths=ref_paths,
            )

            self.segmenter.enable_sam2_tracking(model_id="facebook/sam2.1-hiera-tiny", obj_id=1)
        else:
            self.segmenter = None

        # Load model with standard checkpoint loading
        self.model = PiZeroInference(cfg, use_ddp=False)
        data = torch.load(saved_model_path, weights_only=True, map_location="cpu")
        data["model"] = {k.replace("_orig_mod.", ""): v for k, v in data["model"].items()}
        self.model.load_state_dict(data["model"], strict=True)
        print(f"Loaded model from {saved_model_path}")
        self.model.freeze_all_weights()
        self.model.to(dtype)
        self.model.to(self.device)

        if use_torch_compile:
            print("Compiling model...")
            self.model = torch.compile(self.model, mode="default")
        self.model.eval()

        self.image_size = image_size
        self.action_scale = action_scale
        self.obs_horizon = 1
        self.obs_interval = 1
        self.pred_action_horizon = cfg.horizon_steps
        self.exec_horizon = exec_horizon
        self.image_history = deque(maxlen=self.obs_horizon)

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.action_ensemble = action_ensemble
        self.action_ensemble_temp = action_ensemble_temp

        if self.action_ensemble:
            self.action_ensembler = ActionEnsembler(
                self.pred_action_horizon, self.action_ensemble_temp
            )
        else:
            self.action_ensembler = None

        self.task = None
        self.task_description = None
        self.action_plan = deque()

    def _infer_object_name(self, reference_image_path: Optional[str]) -> str:
        if not reference_image_path:
            return "object"
        if os.path.isdir(reference_image_path):
            return os.path.basename(os.path.dirname(reference_image_path)) or "object"
        parent = os.path.basename(os.path.dirname(reference_image_path)) or "object"
        if parent in {"positive_examples_cropped", "positive_examples", "references"}:
            grandparent = os.path.basename(os.path.dirname(os.path.dirname(reference_image_path)))
            return grandparent or parent
        return parent

    def _resolve_reference_paths(self, reference_image_path: str) -> List[str]:
        if os.path.isfile(reference_image_path):
            return [reference_image_path]
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")
        ref_paths = []
        for name in sorted(os.listdir(reference_image_path)):
            if name.lower().endswith(exts):
                ref_paths.append(os.path.join(reference_image_path, name))
        return ref_paths

    def _subsample_reference_paths(
        self,
        ref_paths: List[str],
        vap_k: int,
        vap_ref_sampling: str,
        vap_seed: int,
    ) -> List[str]:
        if vap_k <= 0 or len(ref_paths) <= vap_k:
            return ref_paths
        if vap_ref_sampling == "first":
            return ref_paths[:vap_k]
        rng = np.random.default_rng(vap_seed)
        idx = rng.choice(len(ref_paths), size=vap_k, replace=False)
        idx = sorted(int(i) for i in idx)
        # "diverse" currently falls back to random selection for reproducibility.
        return [ref_paths[i] for i in idx]

    def _vap_prompt_mode(self) -> str:
        if self.vap_prompt_type == "bbox":
            return "bbox"
        return "overlay"

    def _vap_personalization_token(self) -> str:
        obj = self.vap_object_name or "object"
        obj = obj.strip().replace("_", " ").replace("\n", " ")
        if obj and obj[-1].isdigit():
            obj = obj[:-1].strip()
        if self.vap_rewrite_template == "highlighted":
            return f"the highlighted {obj}"
        if self.vap_rewrite_template == "highlighted_in_color":
            return f"the {obj} highlighted in red"
        return f"the red {obj}"

    def reset(self, task_description: str) -> None:
        self.image_history.clear()
        if self.action_ensemble:
            self.action_ensembler.reset()
        self.task_description = task_description
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None
        self.action_plan = deque()
        self.env_adapter.reset()

        if self.segmenter is not None:
            self.segmenter.reset_sam2_tracking()

    def step(
        self, image: np.ndarray, task_description: Optional[str] = None, *args, **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Input:
            image: np.ndarray of shape (H, W, 3), uint8
            task_description: Optional[str], task description; if different from previous task description, policy state is reset
        Output:
            raw_action: dict; raw policy action output
            action: dict; processed action to be sent to the maniskill2 environment, with the following keys:
                - 'world_vector': np.ndarray of shape (3,), xyz translation of robot end-effector
                - 'rot_axangle': np.ndarray of shape (3,), axis-angle representation of end-effector rotation
                - 'gripper': np.ndarray of shape (1,), gripper action
                - 'terminate_episode': np.ndarray of shape (1,), 1 if episode should be terminated, 0 otherwise
        """
        if task_description is not None:
            if task_description.strip() != self.task_description.strip():
                self.reset(task_description.strip())

        assert image.dtype == np.uint8
        org_image = image.copy()
        image = self._resize_image(image)
        

        assert image is not None, "Input image is None"

        # Build observation dict for environment adapter
        eef_pos = kwargs.get("eef_pos", None)
        obs = {"agent": {"eef_pos": eef_pos}}

        planned_now = False

        self._add_image_to_history(org_image)

        self.image_used_for_segmentation = None

        if not self.action_plan:
            planned_now = True

            if self.segmenter is not None and self.vap_prompt_enabled:
                if getattr(self.segmenter, "_rt_enabled", False):
                    if not getattr(self.segmenter, "_rt_inited", False):
                        start_time = time.time()
                        seg_out = self.segmenter.start_realtime_tracking_using_embedded_reference(
                            query="object",
                            image=org_image,
                            key=PO_DICT[self.env_name],
                            mode=self._vap_prompt_mode(),
                            agg_mode=self.vap_agg,
                            alpha=self.vap_alpha,
                        )
                        print(f"Segmentation tracking init time: {time.time() - start_time:.3f}s")
                    else:
                        seg_out = self.segmenter.realtime_track_step(
                            org_image,
                            mode=self._vap_prompt_mode(),
                            alpha=self.vap_alpha,
                        )

                    segmented_image = np.array(seg_out["segmented_image"])
                    self.image_used_for_segmentation = segmented_image
                    image = self._resize_image(segmented_image)

                    if task_description is not None and self.vap_rewrite_enabled:
                        if "{personalization_token}" in task_description:
                            token = self._vap_personalization_token()
                            task_description = task_description.format(personalization_token=token)
                            print("Personalized task description:", task_description)
                else:
                    assert False, "Non-tracking segmentation path is not implemented in this inference code."
            elif task_description is not None and self.vap_rewrite_enabled:
                if "{personalization_token}" in task_description:
                    token = self._vap_personalization_token()
                    task_description = task_description.format(personalization_token=token)
                    print("Personalized task description:", task_description)

            start_time = time.time()

            # Preprocess inputs using environment adapter
            inputs = self.env_adapter.preprocess(
                None, obs, task_description, input_image=image
            )  # env not used in preprocessing

            # Build masks and position IDs
            causal_mask, vlm_position_ids, proprio_position_ids, action_position_ids = (
                self.model.build_causal_mask_and_position_ids(
                    inputs["attention_mask"], dtype=self.dtype
                )
            )

            self._q_lens = {
                "vlm": int(vlm_position_ids.shape[1]),
                "proprio": int(proprio_position_ids.shape[1]),
                "action": int(action_position_ids.shape[1]),
            }

            image_text_proprio_mask, action_mask = (
                self.model.split_full_mask_into_submasks(causal_mask)
            )

            # Prepare final inputs
            model_inputs = {
                "input_ids": inputs["input_ids"],
                "pixel_values": inputs["pixel_values"].to(self.dtype),
                "image_text_proprio_mask": image_text_proprio_mask,
                "action_mask": action_mask,
                "vlm_position_ids": vlm_position_ids,
                "proprio_position_ids": proprio_position_ids,
                "action_position_ids": action_position_ids,
                "proprios": inputs["proprios"].to(self.dtype),
            }
            model_inputs = {k: v.to(self.device) for k, v in model_inputs.items()}

            # Model inference
            
            with torch.inference_mode():
                actions = self.model(**model_inputs)
            
            # Postprocess actions using environment adapter
            env_actions = self.env_adapter.postprocess(actions[0].float().cpu().numpy())
            self.action_plan.extend(env_actions[: self.exec_horizon])

            print(f"Model inference time: {time.time() - start_time:.3f}s")

        else:
            pass

        # Get next action from plan
        raw_actions = self.action_plan.popleft()

        raw_action = {
            "world_vector": np.array(raw_actions[:3]),
            "rotation_delta": np.array(raw_actions[3:6]),
            "open_gripper": np.array([raw_actions[6]]),  # gripper action
        }

        # Process raw_action to obtain the action to be sent to the maniskill2 environment
        action = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale
        action_rotation_axangle = raw_action["rotation_delta"]
        action["rot_axangle"] = (
            action_rotation_axangle * self.action_scale
        )  # action_scale = 1 in this case
        action["gripper"] = np.array([raw_actions[6]])

        action["terminate_episode"] = np.array([0.0])

        return raw_action, action

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = cv.resize(
            image, tuple(self.image_size), interpolation=cv.INTER_LANCZOS4
        )
        return image

    def _add_image_to_history(self, image: np.ndarray) -> None:
        if len(self.image_history) == 0:
            self.image_history.extend([image] * self.obs_horizon)
        else:
            self.image_history.append(image)

    def _obtain_image_history(self) -> List[Image.Image]:
        image_history = list(self.image_history)
        images = image_history[:: self.obs_interval]
        return images

    def visualize_epoch(
        self,
        predicted_raw_actions: Sequence[np.ndarray],
        images: Sequence[np.ndarray],
        save_path: str,
    ) -> None:
        images = [self._resize_image(image) for image in images]
        ACTION_DIM_LABELS = ["x", "y", "z", "roll", "pitch", "yaw", "grasp"]

        img_strip = np.concatenate(np.array(images[::3]), axis=1)

        # set up plt figure
        figure_layout = [["image"] * len(ACTION_DIM_LABELS), ACTION_DIM_LABELS]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(figure_layout)
        fig.set_size_inches([45, 10])

        # plot actions
        pred_actions = np.array(
            [
                np.concatenate(
                    [a["world_vector"], a["rotation_delta"], a["open_gripper"]], axis=-1
                )
                for a in predicted_raw_actions
            ]
        )
        for action_dim, action_label in enumerate(ACTION_DIM_LABELS):
            # actions have batch, horizon, dim, in this example we just take the first action for simplicity
            axs[action_label].plot(
                pred_actions[:, action_dim], label="predicted action"
            )
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)
