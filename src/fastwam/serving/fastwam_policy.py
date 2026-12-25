"""FastWAM policy wrapper for Tienyi websocket serving.

The robot client sends:
  images: {cam_high, cam_left_wrist, cam_right_wrist} CHW uint8, cropped+resized
  state:  (16,) float32  [xyz + quat xyzw + gripper] x 2
  prompt: str

The server returns:
  actions: (T, 20) float32  [xyz + rot6d + gripper] x 2
"""

from __future__ import annotations

import inspect
import logging
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

logger = logging.getLogger(__name__)

CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _as_hwc_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got shape {tuple(array.shape)}")
    if array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.moveaxis(array, 0, -1)
    if array.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got shape {tuple(array.shape)}")
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating) and array.max() <= 1.0:
            array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


class FastWAMPolicy:
    """Loads a FastWAM checkpoint and serves action chunks."""

    def __init__(
        self,
        cfg: DictConfig,
        checkpoint_path: str,
        dataset_stats_path: str,
        *,
        device: str = "cuda",
        mixed_precision: str = "bf16",
        num_inference_steps: int | None = None,
        sigma_shift: float | None = None,
        seed: int | None = None,
        compile_action_infer: bool = True,
        default_prompt: str | None = None,
    ) -> None:
        mixed_precision = str(mixed_precision).strip().lower()
        model_dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[mixed_precision]

        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.load_text_encoder = True
        self.model = instantiate(model_cfg, model_dtype=model_dtype, device=device)
        self.model.load_checkpoint(checkpoint_path)
        self.model = self.model.to(device).eval()

        processor_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train.processor, resolve=True))
        self.processor: FastWAMProcessor = instantiate(processor_cfg).eval()
        dataset_stats = load_dataset_stats_from_json(dataset_stats_path)
        self.processor.set_normalizer_from_stats(dataset_stats)

        self.action_horizon = int(cfg.data.train.num_frames) - 1
        self.num_video_frames = (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1
        if num_inference_steps is None:
            num_inference_steps = int(cfg.get("eval_num_inference_steps", 10))
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.compile_action_infer = bool(compile_action_infer)
        self.default_prompt = default_prompt
        self.device = device
        self.camera_shapes = {
            meta["key"]: tuple(int(v) for v in meta["shape"]) for meta in cfg.data.train.shape_meta.images
        }
        self.state_dim = int(cfg.data.train.processor.proprio_output_dim)
        self.action_dim = int(cfg.data.train.processor.action_output_dim)

        self.metadata = {
            "model_type": "fastwam",
            "state_history": 0,
            "time_stride": 1,
            "action_horizon": self.action_horizon,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "chunkwise_delta_ee": False,
        }
        logger.info(
            "Loaded FastWAM policy | ckpt=%s | stats=%s | horizon=%d | infer_steps=%d",
            checkpoint_path,
            dataset_stats_path,
            self.action_horizon,
            self.num_inference_steps,
        )

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.shape[0] != self.state_dim:
            raise ValueError(f"Expected state dim {self.state_dim}, got {state.shape[0]}")
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]
        state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")
        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")
        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    def _build_image_tensor(self, images: dict[str, Any]) -> torch.Tensor:
        frames = []
        for key in CAMERA_KEYS:
            if key not in images:
                raise KeyError(f"Observation missing image key {key!r}")
            frames.append(_as_hwc_uint8(images[key]))

        # Match RobotVideoDataset robotwin concat: head 256x320, wrists 128x160.
        head = _resize_rgb(frames[0], (320, 256))
        left = _resize_rgb(frames[1], (160, 128))
        right = _resize_rgb(frames[2], (160, 128))
        bottom = np.concatenate([left, right], axis=1)
        image = np.concatenate([head, bottom], axis=0)  # [384, 320, 3]

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        return image_tensor * (2.0 / 255.0) - 1.0

    def _resolve_prompt(self, obs: dict) -> str:
        prompt = obs.get("prompt")
        if prompt is None or str(prompt).strip() == "":
            prompt = self.default_prompt
        if prompt is None or str(prompt).strip() == "":
            raise ValueError("Observation is missing `prompt` and no --default-prompt was provided.")
        prompt = str(prompt)
        if prompt.startswith("A video recorded from a robot's point of view"):
            return prompt
        return DEFAULT_PROMPT.format(task=prompt)

    def warmup(self, num_iters: int = 3) -> None:
        """Run dummy inferences so torch.compile finishes before real requests arrive.

        The first call compiles; the following ones record and replay the CUDA graphs.
        """
        obs = {
            "images": {key: np.zeros(self.camera_shapes[key], dtype=np.uint8) for key in CAMERA_KEYS},
            "state": np.zeros(self.state_dim, dtype=np.float32),
            "prompt": self.default_prompt or "warmup",
        }
        logger.info("Warming up policy (compile=%s), this can take a few minutes...", self.compile_action_infer)
        for index in range(num_iters):
            start = time.perf_counter()
            actions = self.infer(obs)["actions"]
            logger.info(
                "Warmup %d/%d: %.2fs, actions shape=%s",
                index + 1,
                num_iters,
                time.perf_counter() - start,
                tuple(actions.shape),
            )

    @torch.no_grad()
    def infer(self, obs: dict) -> dict:
        images = obs.get("images")
        if not isinstance(images, dict):
            raise ValueError("Observation must contain `images` dict.")
        image_tensor = self._build_image_tensor(images)
        proprio = self._normalize_state(obs["state"])
        prompt = self._resolve_prompt(obs)

        infer_kwargs = {
            "prompt": prompt,
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": "",
            "text_cfg_scale": 1.0,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": "cpu",
            "tiled": False,
        }
        infer_signature = inspect.signature(self.model.infer_action).parameters
        if "num_video_frames" in infer_signature:
            infer_kwargs["num_video_frames"] = int(self.num_video_frames)
        if "compile_action_infer" in infer_signature:
            infer_kwargs["compile_action_infer"] = bool(self.compile_action_infer)

        pred = self.model.infer_action(**infer_kwargs)
        action_chunk = self._denormalize_action(pred["action"])[0]
        return {"actions": np.asarray(action_chunk, dtype=np.float32)}
