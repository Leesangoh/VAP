import websockets
import functools
import time
import collections
from typing import Dict, Tuple, Optional
import websockets.sync.client
from typing_extensions import override
import msgpack
import numpy as np
from PIL import Image
from VLABench.utils.utils import euler_to_quaternion, quaternion_to_euler
from VLABench.evaluation.model.policy.personalized_segmenter import (
    get_personalized_segmenter,
)
import cv2 as cv
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"


def pack_array(obj):
    if (isinstance(obj, (np.ndarray, np.generic))) and obj.dtype.kind in (
        "V",
        "O",
        "c",
    ):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")

    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]
        )

    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])

    return obj


Packer = functools.partial(msgpack.Packer, default=pack_array)
packb = functools.partial(msgpack.packb, default=pack_array)

Unpacker = functools.partial(msgpack.Unpacker, object_hook=unpack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)


class OpenPiPolicy:
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        replan_steps: int = 4,
        use_vap: bool = False,
        personalization_info: Optional[dict] = None,
    ) -> None:
        self._uri = f"ws://{host}:{port}"
        self._packer = Packer()
        self._ws, self._server_metadata = self._wait_for_server()
        self.action_plan = collections.deque(maxlen=replan_steps)
        self.replan_steps = replan_steps
        self.name = "openpi"
        self.control_mode = "ee"
        self.timestep = 0
        self.use_vap = use_vap
        self.personalization_info = personalization_info
        self.segmenter = None
        self.segmented_observation = None

        # Initialize segmenter if requested
        if self.use_vap:
            print("Initializing personalized segmenter...")
            if personalization_info is None:
                raise ValueError(
                    "personalization_info must be provided when use_vap is True"
                )

            self.segmenter = get_personalized_segmenter(
                device=device,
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
                ref_folder_path=personalization_info["ref_img_path"],
                name=personalization_info["name"],
                dino_model_id="facebook/dinov2-base",
                dino_pool="cls",
            )

            self.segmenter.enable_sam2_tracking(
                model_id="facebook/sam2.1-hiera-tiny", obj_id=1
            )

    def predict(self, observation, **kwargs):
        use_vap = kwargs.get("use_vap", False)

        self.segmented_observation = None

        if self.timestep % self.replan_steps == 0:
            # Apply segmentation guide if enabled
            segmented_observation = observation
            if use_vap and self.segmenter is not None:
                right, left, front, image_wrist = observation["rgb"]
                # Convert front image to PIL for segmentation
                front_pil = Image.fromarray(front.astype(np.uint8))
                left_pil = Image.fromarray(left.astype(np.uint8))

                # Use SAM2 real-time tracking
                if getattr(self.segmenter, "_rt_enabled", False):
                    # First frame: seed the tracker
                    if not self.segmenter.is_tracking("front"):
                        seg_out_front = self.segmenter.start_realtime_tracking_using_embedded_reference(
                            query="object",
                            image=front_pil,
                            key=f"{self.personalization_info['name']}",
                            mode="overlay",
                            session_id="front",
                        )
                    else:
                        seg_out_front = self.segmenter.realtime_track_step(
                            front_pil, mode="overlay", session_id="front"
                        )

                    # LEFT
                    if not self.segmenter.is_tracking("left"):
                        seg_out_left = self.segmenter.start_realtime_tracking_using_embedded_reference(
                            query="object",
                            image=left_pil,
                            key=f"{self.personalization_info['name']}",
                            mode="overlay",
                            session_id="left",
                        )
                    else:
                        seg_out_left = self.segmenter.realtime_track_step(
                            left_pil, mode="overlay", session_id="left")

                    segmented_image_front = np.array(seg_out_front["segmented_image"])
                    segmented_image_left = np.array(seg_out_left["segmented_image"])

                    # Replace front image with segmented version
                    segmented_observation = observation.copy()
                    segmented_observation["rgb"] = (
                        right,
                        segmented_image_left,
                        segmented_image_front,
                        image_wrist,
                    )

                    # Replace personalization token with "red object" in instruction
                    if (
                        "instruction" in segmented_observation
                        and self.personalization_info is not None
                    ):
                        segmented_observation["instruction"] = segmented_observation[
                            "instruction"
                        ].format(personalization_token="the blue object")

                    # Save segmented observation AFTER segmentation is complete
                    self.segmented_observation = segmented_observation

            observation = segmented_observation

            right, left, front, image_wrist = observation["rgb"]
            state = observation["ee_state"]
            pos, quat, gripper_state = state[:3], state[3:7], state[7]
            ee_euler = quaternion_to_euler(quat)
            pos -= np.array([0, -0.4, 0.78])
            state = np.concatenate([pos, ee_euler, np.array(gripper_state).reshape(-1)])
            # last element of state must be inversed
            state[-1] = 1 - state[-1]
            print("state: ", state)

            policy_input = {
                "observation/image": front,
                "observation/wrist_image": image_wrist,
                "observation/top_image": left,
                "observation/state": state,
                "prompt": observation["instruction"],
            }

            infer_result = self.infer(policy_input)
            action_chunk = infer_result["actions"]
            # print("action_chunk: ", action_chunk)
            action_chunk = action_chunk.copy()  # to avoid read-only error

            # for diff_action, we need to cumulate the action based on the current ee pos
            for i in range(len(action_chunk)):
                if i == 0:
                    action_chunk[i][:3] += pos
                    action_chunk[i][3:6] += ee_euler
                else:
                    action_chunk[i][:3] += action_chunk[i - 1][:3]
                    action_chunk[i][3:6] += action_chunk[i - 1][3:6]

            self.action_plan.extend(action_chunk[: self.replan_steps])
        self.timestep += 1
        raw_action = self.action_plan.popleft()
        target_pos, target_euler, gripper = (
            raw_action[:3],
            raw_action[3:6],
            raw_action[-1],
        )
        if gripper >= 0.1:
            gripper_state = np.ones(2) * 0.04
        else:
            gripper_state = np.zeros(2)
        target_pos = target_pos.copy()
        target_pos += np.array([0, -0.4, 0.78])

        return target_pos, target_euler, gripper_state

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        print(f"Waiting for server at {self._uri}...")
        while True:
            try:
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    ping_interval=60,
                    ping_timeout=300,
                )
                metadata = unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                print("Still waiting for server...")
                time.sleep(5)

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        return unpackb(response)

    @override
    def reset(self) -> None:
        self.timestep = 0
        self.action_plan = collections.deque(maxlen=self.replan_steps)
        if self.segmenter is not None:
            self.segmenter.reset_sam2_tracking()  # 모든 세션 초기화
    # def reset(self) -> None:
    #     self.timestep = 0
    #     self.action_plan = collections.deque(maxlen=self.replan_steps)

    #     if self.segmenter is not None:
    #         self.segmenter.reset_sam2_tracking()
