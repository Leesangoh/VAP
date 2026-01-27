# personalized_segmenter.py
# -*- coding: utf-8 -*-
"""
Personalized Grounded-SAM (HF-native) with Reference Voting — modular version.
- Open-vocab detection: Grounding DINO (HF Transformers)
- Reference disambiguation: (OpenCLIP | HF CLIP | DINOv2) cosine + majority vote
- Segmentation: SAM2 (if available) or SAM1 (HF Transformers)
- Returns an in-memory segmented image (overlay / cutout / mask)
"""

from __future__ import annotations
import os, io, glob, json, time
from typing import List, Tuple, Dict, Optional, Any, Union

import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F

# ------------------------------
# Optional / lazy deps
# ------------------------------
_HAS_TV = False
_HAS_OPENCLIP = False
_HAS_TF_CLIP = False
_HAS_SAM2 = False
_HAS_DINO = False

try:
    import torchvision
    from torchvision.ops import nms as tv_nms
    _HAS_TV = True
except Exception:
    _HAS_TV = False

try:
    import open_clip
    _HAS_OPENCLIP = True
except Exception:
    _HAS_OPENCLIP = False

try:
    from transformers import Dinov2Model, AutoImageProcessor as HFAutoImageProcessor
    _HAS_DINO = True
except Exception:
    _HAS_DINO = False

from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

try:
    from transformers import Sam2Model as SamModel, Sam2Processor as SamProcessor  # type: ignore
    _HAS_SAM2 = True
except Exception:
    from transformers import SamModel, SamProcessor  # type: ignore
    _HAS_SAM2 = False

try:
    from transformers import CLIPModel, AutoProcessor as HFCLIPProcessor
    _HAS_TF_CLIP = True
except Exception:
    _HAS_TF_CLIP = False


# ------------------------------
# Small utilities
# ------------------------------
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

def _ensure_mask_hw(mask_like, *, threshold: float = 0.0) -> np.ndarray:
    """
    SAM/SAM2/HF post_process_masks 결과 등 다양한 모양의 마스크를
    확실히 (H, W) uint8 {0,1}로 변환한다.
    허용 입력:
      - torch.Tensor / np.ndarray
      - (H,W), (1,H,W), (N,H,W), (1,1,H,W) 등의 케이스
    규칙:
      - 마지막 두 축을 공간축(H,W)로 보고, 그 앞 축들은 max()로 병합
      - threshold로 이진화
    """
    import numpy as np
    import torch

    if isinstance(mask_like, torch.Tensor):
        arr = mask_like.detach().to(torch.float32).cpu().numpy()
    else:
        arr = np.asarray(mask_like, dtype=np.float32)

    arr = np.squeeze(arr)

    if arr.ndim < 2:
        raise ValueError(f"mask must be at least 2D, got shape {arr.shape}")

    if arr.ndim == 2:
        logits = arr
    else:
        H, W = arr.shape[-2], arr.shape[-1]
        arr = arr.reshape((-1, H, W))     # (C, H, W)
        logits = arr.max(axis=0)          # (H, W)

    m01 = (logits > float(threshold)).astype(np.uint8)
    return m01

def _list_images(folder: str) -> List[str]:
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(files))

def _load_image_any(x: Union[str, Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    if isinstance(x, np.ndarray):
        if x.ndim == 3 and x.shape[2] in (3, 4):
            if x.shape[2] == 4:
                x = x[:, :, :3]
            return Image.fromarray(x.astype(np.uint8)).convert("RGB")
        raise ValueError("np.ndarray image must be HxWx3/4 uint8.")
    xs = str(x)
    if xs.startswith("http://") or xs.startswith("https://"):
        import requests
        return Image.open(requests.get(xs, stream=True).raw).convert("RGB")
    return Image.open(xs).convert("RGB")

def _draw_bboxes(
    img: Image.Image, boxes_xyxy: List[List[int]],
    color=(0, 0, 255), width=3, selected_index: Optional[int] = None
) -> Image.Image:
    im = img.copy()
    draw = ImageDraw.Draw(im)
    try:
        from PIL import ImageFont
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except Exception:
        font = None
    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        c = color if (selected_index is None or i != selected_index) else (0, 0, 255)
        w = width if (selected_index is None or i != selected_index) else max(width, 5)
        draw.rectangle([x1, y1, x2, y2], outline=c, width=w)
        tag = f"#{i}"
        tx, ty = x1 + 4, max(0, y1 - 22)
        if font is not None:
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                draw.text((tx+dx, ty+dy), tag, fill=(0,0,0), font=font)
            draw.text((tx, ty), tag, fill=c, font=font)
        else:
            draw.text((tx, ty), tag, fill=c)
    return im

def _overlay_mask_rgb(img: Image.Image, mask: np.ndarray, color=(0, 0, 255)) -> Image.Image:
    """
    RGB/RGBA 이미지 위에 2D 마스크(0/1)를 반투명 오버레이.
    - 마스크가 (1,H,W), (H,W,1), (N,H,W) 등이어도 안전하게 (H,W)로 정규화.
    - RGBA 입력이면 alpha 채널 보존.
    - 불리언 인덱싱 대신 브로드캐스팅으로 합성해 인덱싱 오류를 방지.
    """
    import numpy as np

    # 1) numpy 배열로 변환 (RGB 또는 RGBA 모두 허용)
    arr = np.asarray(img).astype(np.uint8)
    if arr.ndim == 2:
        # 그레이스케일 -> RGB로 확장
        arr = np.repeat(arr[..., None], 3, axis=2)
    keep_alpha = (arr.ndim == 3 and arr.shape[2] == 4)
    if keep_alpha:
        rgb = arr[..., :3].astype(np.float32)
        A   = arr[..., 3:4]  # (H,W,1)
    else:
        rgb = arr.astype(np.float32)

    H, W = rgb.shape[:2]

    # 2) 마스크 정규화: (H,W) bool 로 맞추기
    m = np.asarray(mask)
    # torch.Tensor 등도 처리
    if hasattr(m, "detach"):
        m = m.detach().cpu().numpy()
    # >0 을 True로
    m = (m > 0)

    # squeeze로 1짜리 차원 제거
    m = np.squeeze(m)

    # (N,H,W) 또는 (H,W,N) 같은 경우 첫 채널 사용
    if m.ndim == 3:
        if m.shape[-2:] == (H, W):   # (..., H, W)
            m = m.reshape(-1, H, W)[0]
        elif m.shape[0:2] == (H, W): # (H, W, ...)
            m = m[..., 0]
        else:
            # 가장 마지막 축을 우선 제거 (best-effort)
            m = m[..., 0]
    elif m.ndim == 1 and m.size == H * W:
        m = m.reshape(H, W)

    if m.ndim != 2 or m.shape != (H, W):
        raise ValueError(f"overlay: mask shape {m.shape} incompatible with image {(H, W)}")

    # 3) 브로드캐스팅으로 합성 (alpha=0.5)
    alpha = 0.5
    m3 = m.astype(np.float32)[..., None]       # (H,W,1)
    col = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    out_rgb = rgb * (1.0 - alpha * m3) + col * (alpha * m3)
    out_rgb = out_rgb.astype(np.uint8)

    if keep_alpha:
        out = np.concatenate([out_rgb, A], axis=-1)   # alpha 보존
        return Image.fromarray(out, mode="RGBA")
    else:
        return Image.fromarray(out_rgb, mode="RGB")

def _alpha_cutout(img: Image.Image, mask: np.ndarray) -> Image.Image:
    """Return RGBA with alpha=0 outside mask."""
    rgb = np.asarray(img).astype(np.uint8)
    a = (mask.astype(np.uint8) * 255).reshape(mask.shape[0], mask.shape[1], 1)
    if rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    rgba = np.concatenate([rgb, a], axis=-1)
    return Image.fromarray(rgba, mode="RGBA")


# ------------------------------
# Grounding DINO detection
# ------------------------------
@torch.no_grad()
def _detect_boxes_with_hf_gdino(
    image: Image.Image,
    text_query: str,
    gd_processor: AutoProcessor,
    gd_model: AutoModelForZeroShotObjectDetection,
    box_threshold: float = 0.25,
    text_threshold: float = 0.20,
    nms_iou: float = 0.50,
    max_boxes: int = 100,
) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    Returns: boxes_xyxy (N,4) int, scores (N,), labels (list[str])
    """
    device = next(gd_model.parameters()).device
    text_labels = [[text_query]]
    inputs = gd_processor(images=image, text=text_labels, return_tensors="pt").to(device)
    outputs = gd_model(**inputs)

    H, W = image.size[1], image.size[0]
    results = gd_processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids,
        #box_threshold=box_threshold, text_threshold=text_threshold,
        threshold=box_threshold,
        target_sizes=[(H, W)],
    )[0]

    boxes = results.get("boxes", [])
    scores = results.get("scores", [])
    labels = results.get("labels", [])

    if len(boxes) == 0:
        return np.zeros((0,4), dtype=np.int32), np.zeros((0,), dtype=np.float32), []

    boxes_xyxy = torch.stack([torch.tensor(b, dtype=torch.float32, device=device) for b in boxes], dim=0)
    scores_t = torch.tensor(scores, dtype=torch.float32, device=device)

    if _HAS_TV and boxes_xyxy.numel() > 0:
        keep = tv_nms(boxes_xyxy, scores_t, iou_threshold=nms_iou)
        boxes_xyxy, scores_t = boxes_xyxy[keep], scores_t[keep]
        labels = [labels[i] for i in keep.tolist()]

    if boxes_xyxy.shape[0] > max_boxes:
        topk = torch.topk(scores_t, k=max_boxes).indices
        boxes_xyxy, scores_t = boxes_xyxy[topk], scores_t[topk]
        labels = [labels[i] for i in topk.tolist()]

    return (
        boxes_xyxy.round().clamp(min=0).cpu().numpy().astype(np.int32),
        scores_t.cpu().numpy().astype(np.float32),
        labels,
    )


# ------------------------------
# Embedding backends
# ------------------------------
class _ImageEmbedder:
    def __init__(
        self,
        device: str = "cuda",
        backend: str = "open_clip",              # "open_clip" | "hf_clip" | "dinov2"
        openclip_model: str = "ViT-L-14",
        openclip_pretrained: str = "openai",
        batch_size: int = 32,
        use_amp: bool = True,
        dino_model_id: str = "facebook/dinov2-base",
        dino_pool: str = "cls",                  # "cls" | "mean"
    ):
        self.device = device
        self.batch_size = int(batch_size)
        self.use_amp = bool(use_amp)
        self.dino_pool = dino_pool

        if backend == "open_clip" and _HAS_OPENCLIP:
            self.backend = "open_clip"
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                openclip_model, pretrained=openclip_pretrained, device=device
            )
            self.model.eval()

        elif backend == "hf_clip" and _HAS_TF_CLIP:
            self.backend = "hf_clip"
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processor = HFCLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.model.to(device).eval()

        elif backend == "dinov2" and _HAS_DINO:
            self.backend = "dinov2"
            self.model = Dinov2Model.from_pretrained(dino_model_id)
            self.processor = HFAutoImageProcessor.from_pretrained(dino_model_id)
            self.model.to(device).eval()

        else:
            raise RuntimeError(
                "No valid embedder backend. Install open-clip-torch OR use backend in ['hf_clip', 'dinov2']."
            )

    @torch.no_grad()
    def embed_pils(self, images: List[Image.Image]) -> torch.Tensor:
        feats = []

        if self.backend == "open_clip":
            tensors = [self.preprocess(im).unsqueeze(0) for im in images]
            x = torch.cat(tensors, dim=0).to(self.device, non_blocking=True)
            for i in range(0, x.shape[0], self.batch_size):
                xb = x[i:i + self.batch_size]
                with torch.cuda.amp.autocast(enabled=self.use_amp and str(self.device).startswith("cuda")):
                    fb = self.model.encode_image(xb)
                feats.append(fb.float())

        elif self.backend == "hf_clip":
            for i in range(0, len(images), self.batch_size):
                batch = images[i:i + self.batch_size]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                with torch.cuda.amp.autocast(enabled=self.use_amp and str(self.device).startswith("cuda")):
                    fb = self.model.get_image_features(**inputs)
                feats.append(fb.float())

        else:  # dinov2
            for i in range(0, len(images), self.batch_size):
                batch = images[i:i + self.batch_size]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                with torch.cuda.amp.autocast(enabled=self.use_amp and str(self.device).startswith("cuda")):
                    out = self.model(**inputs)  # last_hidden_state: (B,N,D)
                tok = out.last_hidden_state
                fb = tok[:, 1:, :].mean(dim=1) if self.dino_pool == "mean" else tok[:, 0, :]
                feats.append(fb.float())

        feats = torch.cat(feats, dim=0)
        feats = F.normalize(feats, dim=-1)
        return feats


# ------------------------------
# SAM2 / SAM1 segmentation
# ------------------------------
@torch.no_grad()
def _segment_with_hf_sam(
    image: Image.Image,
    boxes_xyxy: np.ndarray,            # (K, 4)
    sam_model: SamModel,
    sam_processor: SamProcessor,
    device: str,
    multimask_output: bool = False
) -> np.ndarray:
    if boxes_xyxy.size == 0:
        W, H = image.size
        return np.zeros((0, H, W), dtype=np.uint8)

    inputs = sam_processor(
        images=image,
        input_boxes=[boxes_xyxy.tolist()],
        return_tensors="pt"
    ).to(device)

    outputs = sam_model(**inputs, multimask_output=multimask_output)

    masks = None
    try:
        processed = sam_processor.post_process_masks(outputs.pred_masks.detach().cpu(), inputs["original_sizes"])[0]
        masks = processed["masks"] if isinstance(processed, dict) and "masks" in processed else processed
    except Exception:
        processed_list = sam_processor.image_processor.post_process_masks(
            outputs.pred_masks.detach().cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu()
        )
        p0 = processed_list[0]
        masks = p0["masks"] if isinstance(p0, dict) and "masks" in p0 else p0

    if masks.ndim == 4:
        masks = masks[0]
    masks = (masks > 0.0).to(torch.uint8)
    return masks.numpy()


# ------------------------------
# Voting
# ------------------------------
def _majority_vote(sim_rxc: torch.Tensor, tie_break: bool = False) -> Tuple[int, Dict[str, Any]]:
    """
    sim_rxc: (R, C) cosine similarities; vote argmax per ref.
    Tie-breakers: if tie_break, use mean similarity among tied; else sum, then max.
    """
    R, C = sim_rxc.shape
    per_ref_best = sim_rxc.argmax(dim=1)                 # (R,)
    counts = torch.bincount(per_ref_best, minlength=C)   # (C,)
    winners = (counts == counts.max()).nonzero(as_tuple=True)[0].tolist()
    tie_break_used = False
    mean_scores = None

    if len(winners) == 1:
        selected = winners[0]
    else:
        if tie_break:
            tie_break_used = True
            mean_scores = sim_rxc.mean(dim=0)            # (C,)
            cand2 = [w for w in winners if mean_scores[w].item() == mean_scores[winners].max().item()]
            if len(cand2) == 1:
                selected = cand2[0]
            else:
                maxv = sim_rxc.max(dim=0).values
                selected = cand2[int(maxv[cand2].argmax().item())]
        else:
            sums = sim_rxc.sum(dim=0)                    # (C,)
            cand2 = [w for w in winners if sums[w].item() == sums[winners].max().item()]
            if len(cand2) == 1:
                selected = cand2[0]
            else:
                maxv = sim_rxc.max(dim=0).values
                selected = cand2[int(maxv[cand2].argmax().item())]

    info = {
        "per_ref_best_index": per_ref_best.detach().cpu().tolist(),
        "vote_counts": counts.detach().cpu().tolist(),
        "vote_winner_indices": winners,
        "sum_per_crop": sim_rxc.sum(dim=0).detach().cpu().tolist(),
        "max_per_crop": sim_rxc.max(dim=0).values.detach().cpu().tolist(),
        "tie_break_used": tie_break_used,
    }
    if mean_scores is not None:
        info["mean_per_crop"] = mean_scores.detach().cpu().tolist()
    return int(selected), info


# ------------------------------
# Public API
# ------------------------------
class PersonalizedSegmenter:
    """
    Keep models in memory; call segment() for each frame.
    """
    def __init__(
        self,
        device: Optional[str] = None,
        det_model_id: str = "IDEA-Research/grounding-dino-base",
        sam_model_id: Optional[str] = None,   # if None: pick SAM2 or SAM1 automatically
        embed_backend: str = "open_clip",     # "open_clip" | "hf_clip" | "dinov2"
        openclip_model: str = "ViT-L-14",
        openclip_pretrained: str = "openai",
        dino_model_id: str = "facebook/dinov2-base",
        dino_pool: str = "cls",
        embed_batch_size: int = 32,
        embed_amp: bool = True,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        nms_iou: float = 0.50,
        max_boxes: int = 100,
        crop_padding_ratio: float = 0.02,
        verbose: bool = False,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose

        # Grounding DINO
        self.gd_processor = AutoProcessor.from_pretrained(det_model_id)
        self.gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(det_model_id).to(self.device).eval()

        # SAM2 or SAM1
        chosen_sam_id = sam_model_id or ("facebook/sam2.1-hiera-large" if _HAS_SAM2 else "facebook/sam-vit-huge")
        self.sam_model = SamModel.from_pretrained(chosen_sam_id).to(self.device).eval()
        self.sam_processor = SamProcessor.from_pretrained(chosen_sam_id)
        self.using_sam2 = bool(_HAS_SAM2 and "sam2" in chosen_sam_id)

        # Embedder (generic; segment_using_embedded_reference는 항상 DINOv2 전용 임베더를 별도로 씁니다)
        self.embedder = _ImageEmbedder(
            device=self.device,
            backend=embed_backend,
            openclip_model=openclip_model,
            openclip_pretrained=openclip_pretrained,
            batch_size=embed_batch_size,
            use_amp=embed_amp and str(self.device).startswith("cuda"),
            dino_model_id=dino_model_id,
            dino_pool=dino_pool,
        )

        # Params
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.nms_iou = float(nms_iou)
        self.max_boxes = int(max_boxes)
        self.crop_padding_ratio = float(crop_padding_ratio)

        # cache for DINOv2 embedders keyed by (model_id, pool)
        self._dinov2_cache: Dict[Tuple[str, str], _ImageEmbedder] = {}

        # ---- NEW: in-memory reference embeddings ----
        # key -> {
        #   "backend": "dinov2",
        #   "dino_model_id": str,
        #   "dino_pool": "cls" | "mean",
        #   "paths": [list[str]],
        #   "features": torch.Tensor [R, D] (on self.device, L2-normalized),
        #   "normalized": True,
        #   "created": float,
        # }
        self.preembedded_references: Dict[str, Dict[str, Any]] = {}
        self._last_preembedded_key: Optional[str] = None

        # ---- NEW: SAM2 video tracking state ----
        self._rt_enabled = False
        self._rt_model = None              # Sam2VideoModel (lazy load)
        self._rt_processor = None          # Sam2VideoProcessor (lazy load)
        self._rt_session = None            # Sam2VideoInferenceSession
        self._rt_inited = False            # 첫 프레임 seed 여부
        self._rt_obj_id = 1                # 추적할 객체 ID
        self._rt_last_mask = None          # 최근 마스크 (HxW, uint8 in {0,1})
        self._rt_mask_threshold = 0.0      # logits threshold for binarize(False)
        self._rt_dtype = (torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32)

        ### Multi-Image Tracking

        self._rt_sessions = {}        # session_id -> inference_session
        self._rt_inited_map = {}      # session_id -> bool
        self._rt_last_mask_map = {}   # session_id -> np.ndarray or None
        self._rt_obj_id_map = {}      # session_id -> int

    def is_tracking(self, session_id: str = "default") -> bool:
        return bool(self._rt_inited_map.get(session_id, False))

    def reset_sam2_tracking(self, session_id: Optional[str] = None) -> None:
        if session_id is None:
            self._rt_sessions.clear()
            self._rt_inited_map.clear()
            self._rt_last_mask_map.clear()
            self._rt_obj_id_map.clear()
        else:
            self._rt_sessions.pop(session_id, None)
            self._rt_inited_map.pop(session_id, None)
            self._rt_last_mask_map.pop(session_id, None)
            self._rt_obj_id_map.pop(session_id, None)
        print("[SAM2 RT] reset tracking", f"({session_id})" if session_id else "(all)")

    def enable_sam2_tracking(
        self,
        model_id: str = "facebook/sam2.1-hiera-tiny",
        obj_id: int = 1,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        """
        SAM2 비디오(Streaming) 모델을 로드해 실시간 트래킹을 켠다.
        이후 start/realtime_track_step 호출 가능.
        """
        try:
            from transformers import Sam2VideoModel, Sam2VideoProcessor
        except Exception as e:
            raise ImportError(
                "SAM2 실시간 트래킹을 사용하려면 transformers>=4.57가 필요합니다. "
                f"Sam2VideoModel/Processor import 실패: {e}"
            )

        self._rt_processor = Sam2VideoProcessor.from_pretrained(model_id)
        self._rt_model = Sam2VideoModel.from_pretrained(model_id)
        use_dtype = dtype if dtype is not None else self._rt_dtype
        self._rt_model.to(self.device, dtype=use_dtype).eval()
        self._rt_obj_id = int(obj_id)
        self._rt_enabled = True
        self._rt_inited = False
        self._rt_session = None
        self._rt_last_mask = None
        # 세션은 start 때 생성 (streaming 용)
        print(f"[SAM2 RT] enabled with {model_id}, obj_id={self._rt_obj_id}, dtype={use_dtype}")

    # def reset_sam2_tracking(self) -> None:
    #     """실시간 트래킹 세션/메모리 초기화."""
    #     self._rt_session = None
    #     self._rt_inited = False
    #     self._rt_last_mask = None
    #     print("[SAM2 RT] reset tracking session")

    # def start_realtime_tracking_using_embedded_reference(
    #     self,
    #     query: str,
    #     image: Union[str, Image.Image, np.ndarray],
    #     key: Optional[str] = None,                  # preembed_reference(name=...)의 name
    #     mode: str = "overlay",                      # overlay | cutout | binary-mask | selected-box
    # ) -> Dict[str, Any]:
    #     """
    #     첫 프레임에서 기존 personalized voting으로 대상 선택(박스/마스크) → SAM2 streaming 세션 seed.
    #     반환값은 기존 segment()와 유사.
    #     """
    #     if not self._rt_enabled:
    #         raise RuntimeError("enable_sam2_tracking()을 먼저 호출하세요.")

    #     # 0) 첫 프레임을 PIL로
    #     pil = _load_image_any(image)

    #     # 1) 우리 파이프라인으로 '대상 박스'를 고름
    #     seg0 = self.segment_using_embedded_reference(
    #         query=query, image=pil, mode="overlay", return_debug=False, key=key
    #     )
    #     init_box = seg0.get("selected_box_xyxy", None)
    #     init_mask = seg0.get("mask", None)
    #     if init_box is None and (init_mask is None or not init_mask.any()):
    #         # 대상 없음 → 빈 결과 반환
    #         W, H = pil.size
    #         empty = np.zeros((H, W), dtype=np.uint8)
    #         return {
    #             "segmented_image": pil.copy(),
    #             "mask": empty,
    #             "selected_box_xyxy": None,
    #             "selected_index": None,
    #             "used_sam2_video": False,
    #             "stream_inited": False,
    #         }

    #     # 2) 세션 생성 (Streaming)  ─ *원문 예제 그대로*  [oai_citation:1‡Hugging Face](https://huggingface.co/docs/transformers/main/model_doc/sam2_video)
    #     self._rt_session = self._rt_processor.init_video_session(
    #         inference_device=self.device,
    #         dtype=self._rt_model.dtype,
    #     )

    #     # 3) 첫 프레임을 전처리해서 원본 크기 확보 (Streaming에서는 original_size 필요)  [oai_citation:2‡Hugging Face](https://huggingface.co/docs/transformers/main/model_doc/sam2_video)
    #     inputs = self._rt_processor(images=pil, device=self.device, return_tensors="pt")

    #     # 4) 박스 없고 마스크만 있으면 박스로 변환
    #     if init_box is None and init_mask is not None and init_mask.any():
    #         ys, xs = np.where(init_mask.astype(bool))
    #         x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    #         init_box = [x1, y1, x2, y2]

    #     # 5) 첫 프레임에 입력 프롬프트 추가(박스)  ─ points도 가능하지만 박스를 기본 사용  [oai_citation:3‡Hugging Face](https://huggingface.co/docs/transformers/main/model_doc/sam2_video)
    #     box_payload = [[[float(init_box[0]), float(init_box[1]),
    #                      float(init_box[2]), float(init_box[3])]]]
    #     self._rt_processor.add_inputs_to_inference_session(
    #         inference_session=self._rt_session,
    #         frame_idx=0,
    #         obj_ids=self._rt_obj_id,
    #         input_boxes=box_payload,
    #         original_size=inputs.original_sizes[0],  # streaming 모드에 필요
    #     )

    #     # 6) 첫 프레임 추론 + 마스크 후처리 (binarize=False → threshold 적용)  [oai_citation:4‡Hugging Face](https://huggingface.co/docs/transformers/main/model_doc/sam2_video)
    #     with torch.inference_mode():
    #         out = self._rt_model(inference_session=self._rt_session, frame=inputs.pixel_values[0])
    #     masks = self._rt_processor.post_process_masks(
    #         [out.pred_masks], original_sizes=inputs.original_sizes, binarize=False
    #     )[0]
    #     if isinstance(masks, torch.Tensor):
    #         #masks_np = masks.detach().cpu().numpy()
    #         # convert masks type from bfloat16 to float32 first to avoid error on some systems
    #         masks_np = masks.to(torch.float32).detach().cpu().numpy()
    #     else:
    #         masks_np = np.asarray(masks)
    #     # 단일 객체 기준 첫 채널 사용
    #     m = masks_np[0] if masks_np.ndim == 3 else masks_np
    #     m = (m > self._rt_mask_threshold).astype(np.uint8)
    #     self._rt_last_mask = m
    #     self._rt_inited = True

    #     # 7) 출력 구성 (기존과 동일 형식)
    #     if mode == "binary-mask":
    #         seg_im = Image.fromarray(m.astype(np.uint8) * 255, mode="L")
    #     elif mode == "cutout":
    #         seg_im = _alpha_cutout(pil, m)
    #     elif mode == "selected-box":
    #         seg_im = _draw_bboxes(pil, [init_box], selected_index=0)
    #     else:
    #         seg_im = _overlay_mask_rgb(pil, m, color=(0, 0, 255))

    #     return {
    #         "segmented_image": seg_im,
    #         "mask": m.astype(np.uint8),
    #         "selected_box_xyxy": init_box,
    #         "selected_index": 0,
    #         "used_sam2_video": True,
    #         "stream_inited": True,
    #     }

    def start_realtime_tracking_using_embedded_reference(
        self,
        query: str,
        image,
        key: Optional[str] = None,
        mode: str = "overlay",
        session_id: str = "default",
        obj_id: Optional[int] = None,
        tie_break: bool = False,
    ) -> Dict[str, Any]:
        if not self._rt_enabled:
            raise RuntimeError("enable_sam2_tracking()을 먼저 호출하세요.")

        pil = _load_image_any(image)
        seg0 = self.segment_using_embedded_reference(
            query=query, image=pil, mode="overlay", return_debug=False, key=key, tie_break=tie_break
        )
        init_box = seg0.get("selected_box_xyxy"); init_mask = seg0.get("mask")

        if init_box is None and (init_mask is None or not init_mask.any()):
            W, H = pil.size
            empty = np.zeros((H, W), dtype=np.uint8)
            return {"segmented_image": pil.copy(), "mask": empty,
                    "selected_box_xyxy": None, "selected_index": None,
                    "used_sam2_video": False, "stream_inited": False}

        # 세션 생성 및 session_id에 저장
        sess = self._rt_processor.init_video_session(
            inference_device=self.device, dtype=self._rt_model.dtype
        )
        self._rt_sessions[session_id] = sess
        self._rt_obj_id_map[session_id] = int(obj_id if obj_id is not None else self._rt_obj_id)

        inputs = self._rt_processor(images=pil, device=self.device, return_tensors="pt")
        if init_box is None and init_mask is not None and init_mask.any():
            ys, xs = np.where(init_mask.astype(bool))
            init_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

        self._rt_processor.add_inputs_to_inference_session(
            inference_session=sess,
            frame_idx=0,
            obj_ids=self._rt_obj_id_map[session_id],
            input_boxes=[[[float(init_box[0]), float(init_box[1]),
                        float(init_box[2]), float(init_box[3])]]],
            original_size=inputs.original_sizes[0],
        )

        with torch.inference_mode():
            out = self._rt_model(inference_session=sess, frame=inputs.pixel_values[0])
        masks = self._rt_processor.post_process_masks(
            [out.pred_masks], original_sizes=inputs.original_sizes, binarize=False
        )[0]
        if isinstance(masks, torch.Tensor):
            masks_np = masks.to(torch.float32).detach().cpu().numpy()
        else:
            masks_np = np.asarray(masks)
        m = _ensure_mask_hw(masks_np, threshold=self._rt_mask_threshold)

        self._rt_last_mask_map[session_id] = m
        self._rt_inited_map[session_id] = True

        seg_im = (_alpha_cutout(pil, m) if mode == "cutout"
                else Image.fromarray(m.astype(np.uint8)*255, "L") if mode == "binary-mask"
                else _draw_bboxes(pil, [init_box], selected_index=0) if mode == "selected-box"
                else _overlay_mask_rgb(pil, m, color=(0, 0, 255)))

        return {"segmented_image": seg_im, "mask": m.astype(np.uint8),
                "selected_box_xyxy": init_box, "selected_index": 0,
                "used_sam2_video": True, "stream_inited": True}

    # realtime_track_step(...) 시그니처/내용 변경
    @torch.no_grad()
    def realtime_track_step(
        self,
        image,
        mode: str = "overlay",
        session_id: str = "default",
    ) -> Dict[str, Any]:
        if not (self._rt_enabled and self._rt_inited_map.get(session_id, False)):
            raise RuntimeError(f"SAM2 streaming('{session_id}')이 초기화되지 않았습니다.")

        sess = self._rt_sessions[session_id]
        pil = _load_image_any(image)
        inputs = self._rt_processor(images=pil, device=self.device, return_tensors="pt")

        out = self._rt_model(inference_session=sess, frame=inputs.pixel_values[0])
        masks = self._rt_processor.post_process_masks(
            [out.pred_masks], original_sizes=inputs.original_sizes, binarize=False
        )[0]
        masks_np = masks.detach().to(torch.float32).cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks, dtype=np.float32)
        m = _ensure_mask_hw(masks_np, threshold=self._rt_mask_threshold)
        self._rt_last_mask_map[session_id] = m

        nz = np.argwhere(m > 0)
        box_xyxy = None
        if nz.size > 0:
            y1, x1 = nz.min(axis=0); y2, x2 = nz.max(axis=0)
            box_xyxy = [int(x1), int(y1), int(x2), int(y2)]

        seg_im = (_alpha_cutout(pil, m) if mode == "cutout"
                else Image.fromarray(m.astype(np.uint8)*255, "L") if mode == "binary-mask"
                else _draw_bboxes(pil, [box_xyxy] if box_xyxy else [], selected_index=0) if mode == "selected-box"
                else _overlay_mask_rgb(pil, m, color=(0, 0, 255)))

        return {"segmented_image": seg_im, "mask": m.astype(np.uint8),
                "selected_box_xyxy": box_xyxy, "selected_index": 0 if box_xyxy else None,
                "used_sam2_video": True, "stream_inited": True}

    # @torch.no_grad()
    # def realtime_track_step(
    #     self,
    #     image: Union[str, Image.Image, np.ndarray],
    #     mode: str = "overlay",
    # ) -> Dict[str, Any]:
    #     """
    #     (Streaming) 이미 start_realtime_tracking*으로 seed된 후,
    #     다음 프레임 한 장을 추적해서 마스크/오버레이를 반환.
    #     """
    #     if not (self._rt_enabled and self._rt_inited and self._rt_session is not None):
    #         raise RuntimeError("SAM2 streaming이 초기화되지 않았습니다. "
    #                            "start_realtime_tracking_using_embedded_reference()를 먼저 호출하세요.")

    #     pil = _load_image_any(image)
    #     inputs = self._rt_processor(images=pil, device=self.device, return_tensors="pt")

    #     out = self._rt_model(inference_session=self._rt_session, frame=inputs.pixel_values[0])
    #     masks = self._rt_processor.post_process_masks(
    #         [out.pred_masks], original_sizes=inputs.original_sizes, binarize=False
    #     )[0]

    #     if isinstance(masks, torch.Tensor):
    #         masks_np = masks.detach().to(torch.float32).cpu().numpy()
    #     else:
    #         masks_np = np.asarray(masks, dtype=np.float32)

    #     m = _ensure_mask_hw(masks_np, threshold=self._rt_mask_threshold)
    #     self._rt_last_mask = m

    #     # bbox도 원하면 마스크에서 추출
    #     box_xyxy = None
    #     nz = np.argwhere(m > 0)   # (N, 2) 형태
    #     if nz.size > 0:
    #         y1, x1 = nz.min(axis=0)
    #         y2, x2 = nz.max(axis=0)
    #         box_xyxy = [int(x1), int(y1), int(x2), int(y2)]

    #     if mode == "binary-mask":
    #         seg_im = Image.fromarray(m.astype(np.uint8) * 255, mode="L")
    #     elif mode == "cutout":
    #         seg_im = _alpha_cutout(pil, m)
    #     elif mode == "selected-box":
    #         seg_im = _draw_bboxes(pil, [box_xyxy] if box_xyxy else [], selected_index=0)
    #     else:
    #         seg_im = _overlay_mask_rgb(pil, m, color=(0, 0, 255))

    #     return {
    #         "segmented_image": seg_im,
    #         "mask": m.astype(np.uint8),
    #         "selected_box_xyxy": box_xyxy,
    #         "selected_index": 0 if box_xyxy is not None else None,
    #         "used_sam2_video": True,
    #         "stream_inited": True,
    #     }

    def _crop_padded(self, pil_img: Image.Image, boxes: np.ndarray) -> List[Image.Image]:
        W, H = pil_img.size
        crops = []
        for (x1, y1, x2, y2) in boxes:
            w, h = x2 - x1, y2 - y1
            pad_x = int(round(w * self.crop_padding_ratio))
            pad_y = int(round(h * self.crop_padding_ratio))
            xx1 = max(0, x1 - pad_x)
            yy1 = max(0, y1 - pad_y)
            xx2 = min(W, x2 + pad_x)
            yy2 = min(H, y2 + pad_y)
            crops.append(pil_img.crop((xx1, yy1, xx2, yy2)))
        return crops

    def _get_dinov2_embedder(self, dino_model_id: str, dino_pool: str) -> _ImageEmbedder:
        key = (dino_model_id, dino_pool)
        if key not in self._dinov2_cache:
            self._dinov2_cache[key] = _ImageEmbedder(
                device=self.device, backend="dinov2",
                dino_model_id=dino_model_id, dino_pool=dino_pool,
                batch_size=32, use_amp=True
            )
        return self._dinov2_cache[key]

    @torch.no_grad()
    def detect_open_vocab(
        self,
        query: str,
        image,
        mode: str = "selected-box",
        with_sam: bool = False,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        max_boxes: Optional[int] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        pil = _load_image_any(image)
        boxes_xyxy, scores, labels = _detect_boxes_with_hf_gdino(
            image=pil,
            text_query=query,
            gd_processor=self.gd_processor,
            gd_model=self.gd_model,
            box_threshold=self.box_threshold if box_threshold is None else float(box_threshold),
            text_threshold=self.text_threshold if text_threshold is None else float(text_threshold),
            nms_iou=self.nms_iou if nms_iou is None else float(nms_iou),
            max_boxes=self.max_boxes if max_boxes is None else int(max_boxes),
        )
        if boxes_xyxy.shape[0] == 0:
            return {
                "segmented_image": pil.copy(),
                "mask": None,
                "boxes_xyxy": boxes_xyxy,
                "scores": scores,
                "labels": labels,
                "selected_box_xyxy": None,
                "selected_index": None,
                "elapsed_sec": time.perf_counter() - t0,
            }
        selected_index = int(np.argmax(scores))
        selected_box = boxes_xyxy[selected_index].tolist()
        mask = None
        if with_sam:
            chosen_box = boxes_xyxy[[selected_index], :]
            masks = _segment_with_hf_sam(
                pil, chosen_box, self.sam_model, self.sam_processor, device=self.device
            )
            mask = _ensure_mask_hw(masks, threshold=0.0).astype(np.uint8)
        if mask is None and mode in ("binary-mask", "cutout", "overlay"):
            W, H = pil.size
            box_mask = np.zeros((H, W), dtype=np.uint8)
            x1, y1, x2, y2 = selected_box
            box_mask[max(0, y1): min(H, y2 + 1), max(0, x1): min(W, x2 + 1)] = 1
            mask = box_mask

        if mode == "binary-mask":
            seg_im = Image.fromarray(mask.astype(np.uint8) * 255, mode="L") if mask is not None else pil.copy()
        elif mode == "cutout":
            seg_im = _alpha_cutout(pil, mask) if mask is not None else pil.copy()
        elif mode == "selected-box":
            seg_im = _draw_bboxes(pil, boxes_xyxy.tolist(), selected_index=selected_index)
        elif mode == "overlay":
            seg_im = _overlay_mask_rgb(pil, mask, color=(0, 0, 255)) if mask is not None else pil.copy()
        else:
            seg_im = pil.copy()

        return {
            "segmented_image": seg_im,
            "mask": mask,
            "boxes_xyxy": boxes_xyxy,
            "scores": scores,
            "labels": labels,
            "selected_box_xyxy": selected_box,
            "selected_index": selected_index,
            "elapsed_sec": time.perf_counter() - t0,
        }

    # ------------------------------
    # NEW #1: Pre-embed references into self (DINOv2 only)
    # ------------------------------
    @torch.no_grad()
    def preembed_reference(
        self,
        ref_folder_path: str,
        name: Optional[str] = None,
        dino_model_id: str = "facebook/dinov2-base",
        dino_pool: str = "cls",
        overwrite: bool = True,
    ) -> Dict[str, Any]:
        """
        DINOv2로 레퍼런스 이미지를 미리 임베딩하고 self.preembedded_references[name]에 저장합니다.
        Args:
            ref_folder_path: 참조 이미지 폴더
            name: 저장 키 (None이면 절대경로를 키로 사용)
            dino_model_id, dino_pool: 임베딩 기준 (항상 DINOv2)
            overwrite: 같은 키가 존재하면 덮어쓸지 여부
        Returns:
            저장된 엔트리 dict (features는 torch.Tensor, device 상)
        """
        t0 = time.perf_counter()
        key = name or os.path.abspath(ref_folder_path)

        if (not overwrite) and key in self.preembedded_references:
            print(f"[preembed_reference] Reusing existing key='{key}' (R={self.preembedded_references[key]['features'].shape[0]})")
            return self.preembedded_references[key]

        t1 = time.perf_counter()
        ref_paths = _list_images(ref_folder_path)
        if len(ref_paths) == 0:
            raise RuntimeError(f"No reference images found in: {ref_folder_path}")
        t2 = time.perf_counter()
        ref_pils = [_load_image_any(p) for p in ref_paths]
        t3 = time.perf_counter()

        embedder = self._get_dinov2_embedder(dino_model_id, dino_pool)
        feats = embedder.embed_pils(ref_pils)  # (R,D) on device
        # 안전상 재정규화 (이미 normalize 되어있지만 보수적으로)
        feats = F.normalize(feats, dim=-1)
        t4 = time.perf_counter()

        entry = {
            "backend": "dinov2",
            "dino_model_id": dino_model_id,
            "dino_pool": dino_pool,
            "paths": ref_paths,
            "features": feats,          # torch.Tensor on self.device
            "normalized": True,
            "created": time.time(),
        }
        self.preembedded_references[key] = entry
        self._last_preembedded_key = key

        # 시간 로그
        print(
            f"[Time][preembed_reference] "
            f"key='{key}', list_images: {t2 - t1:.3f}s, load_pil: {t3 - t2:.3f}s, "
            f"embed_refs(DINOv2): {t4 - t3:.3f}s, total: {t4 - t0:.3f}s (R={feats.shape[0]})"
        )
        return entry

    def _resolve_preembedded(self, key: Optional[str]) -> Dict[str, Any]:
        """키 우선, 없으면 마지막 키, 단일 키만 있으면 그 키."""
        if key is not None:
            if key not in self.preembedded_references:
                raise KeyError(f"preembedded key '{key}' not found. Available: {list(self.preembedded_references.keys())}")
            return self.preembedded_references[key]
        # key가 없으면 마지막 사용 키 우선
        if self._last_preembedded_key and self._last_preembedded_key in self.preembedded_references:
            return self.preembedded_references[self._last_preembedded_key]
        # 마지막 키도 없으면, 엔트리 수에 따라 결정
        if len(self.preembedded_references) == 1:
            return next(iter(self.preembedded_references.values()))
        raise RuntimeError("No preembedded references available or multiple exist. Provide 'key' explicitly.")

    # ------------------------------
    # NEW #2: Segment using pre-embedded references in self (DINOv2 only)
    # ------------------------------
    @torch.no_grad()
    def segment_using_embedded_reference(
        self,
        query: str,
        image: Union[str, Image.Image, np.ndarray],
        mode: str = "overlay",     # "overlay" | "cutout" | "binary-mask" | "selected-box"
        return_debug: bool = False,
        debug_save_dir: Optional[str] = None,
        key: Optional[str] = None,  # preembed_reference에서 지정한 name (없으면 자동 해석)
        tie_break: bool = False,
    ) -> Dict[str, Any]:
        """
        self.preembedded_references에 저장된 DINOv2 참조 임베딩을 사용해 추론합니다.
        Args:
            query: Grounding DINO 텍스트 쿼리
            image, mode, return_debug, debug_save_dir: segment()와 동일
            key: 사용할 preembedded 키 (None이면 마지막 키 또는 유일 키 사용)
        """
        # ---- preembedded 로딩/검증 ----
        pem = self._resolve_preembedded(key)
        if pem.get("backend") != "dinov2":
            raise ValueError("preembedded features must be computed with DINOv2 (backend='dinov2').")

        dino_model_id = pem.get("dino_model_id", "facebook/dinov2-base")
        dino_pool = pem.get("dino_pool", "cls")
        ref_feats = pem["features"]  # torch.Tensor on device, normalized

        # ---- 파이프라인 시작 ----
        t0 = time.perf_counter()

        # 0) 입력
        pil = _load_image_any(image)

        # 1) Detection
        t1s = time.perf_counter()
        boxes_xyxy, dino_scores, dino_labels = _detect_boxes_with_hf_gdino(
            pil, query, self.gd_processor, self.gd_model,
            box_threshold=self.box_threshold, text_threshold=self.text_threshold,
            nms_iou=self.nms_iou, max_boxes=self.max_boxes
        )
        t1e = time.perf_counter()
        print(f"[Time][segment_using_embedded_reference] detection: {t1e - t1s:.3f}s (boxes={len(boxes_xyxy)})")

        if boxes_xyxy.shape[0] == 0:
            W, H = pil.size
            empty = np.zeros((H, W), dtype=np.uint8)
            total = time.perf_counter() - t0
            print(f"[Time][segment_using_embedded_reference] total: {total:.3f}s (no boxes)")
            return {
                "segmented_image": pil.copy(),
                "mask": empty,
                "selected_box_xyxy": None,
                "selected_index": None,
                "vote_info": None,
                "dino_scores": dino_scores.tolist() if len(dino_scores) else [],
                "dino_labels": dino_labels,
                "elapsed_sec": total,
                "used_sam2": self.using_sam2,
            }

        # 2) Crops
        t2s = time.perf_counter()
        crops = self._crop_padded(pil, boxes_xyxy)
        t2e = time.perf_counter()
        print(f"[Time][segment_using_embedded_reference] cropping: {t2e - t2s:.3f}s (C={len(crops)})")

        # 3) Embed crops with DINOv2 (same config as preembedded)
        t3s = time.perf_counter()
        dinov2_embedder = self._get_dinov2_embedder(dino_model_id, dino_pool)
        crop_feats = dinov2_embedder.embed_pils(crops)  # (C, D) on device
        t3e = time.perf_counter()
        print(f"[Time][segment_using_embedded_reference] embed_crops(DINOv2): {t3e - t3s:.3f}s")

        # 4) Voting
        t4s = time.perf_counter()
        sim = ref_feats @ crop_feats.t()                 # (R, C)
        selected_j, vote_info = _majority_vote(sim, tie_break=tie_break)
        t4e = time.perf_counter()
        print(f"[Time][segment_using_embedded_reference] voting: {t4e - t4s:.3f}s (winner={selected_j})")

        # 5) SAM segmentation
        t5s = time.perf_counter()
        chosen_box = boxes_xyxy[[selected_j], :]
        masks = _segment_with_hf_sam(
            pil, chosen_box, self.sam_model, self.sam_processor,
            device=self.device, multimask_output=False
        )
        mask = masks[0] if masks.ndim == 3 else masks
        t5e = time.perf_counter()
        print(f"[Time][segment_using_embedded_reference] SAM: {t5e - t5s:.3f}s")

        # 6) Compose final image
        t6s = time.perf_counter()
        if mode == "binary-mask":
            seg_im = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
        elif mode == "cutout":
            seg_im = _alpha_cutout(pil, mask)
        elif mode == "selected-box":
            seg_im = _draw_bboxes(pil, boxes_xyxy.tolist(), selected_index=selected_j)
        else:
            seg_im = _overlay_mask_rgb(pil, mask, color=(0, 0, 255))
        t6e = time.perf_counter()
        print(f"[Time][segment_using_embedded_reference] compose: {t6e - t6s:.3f}s")

        if debug_save_dir:
            os.makedirs(debug_save_dir, exist_ok=True)
            _draw_bboxes(pil, boxes_xyxy.tolist(), selected_index=selected_j)\
                .save(os.path.join(debug_save_dir, "selected_box.png"))
            seg_im.save(os.path.join(debug_save_dir, f"segmented_{mode}.png"))
            with open(os.path.join(debug_save_dir, "vote_info.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "query": query,
                    "ref_images": pem.get("paths", []),
                    "vote_info": vote_info,
                    "boxes_xyxy": boxes_xyxy.tolist(),
                    "dino_scores": dino_scores.tolist(),
                    "dino_labels": dino_labels,
                    "dino_model_id": dino_model_id,
                    "dino_pool": dino_pool,
                    "preembed_key": key or self._last_preembedded_key,
                }, f, ensure_ascii=False, indent=2)

        total = time.perf_counter() - t0
        print(f"[Time][segment_using_embedded_reference] total: {total:.3f}s")

        return {
            "segmented_image": seg_im,
            "mask": mask.astype(np.uint8),
            "selected_box_xyxy": boxes_xyxy[selected_j].tolist(),
            "selected_index": int(selected_j),
            "vote_info": vote_info if return_debug else None,
            "dino_scores": dino_scores.tolist(),
            "dino_labels": dino_labels,
            "elapsed_sec": total,
            "used_sam2": self.using_sam2,
        }

    @torch.no_grad()
    def segment(
        self,
        query: str,
        ref_folder_path: str,
        image: Union[str, Image.Image, np.ndarray],
        mode: str = "overlay",     # "overlay" | "cutout" | "binary-mask" | "selected-box"
        return_debug: bool = False,
        debug_save_dir: Optional[str] = None,
        tie_break: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            query: open-vocab text prompt (e.g., "owl figurine" or personalized token)
            ref_folder_path: folder containing reference images of the target object
            image: PIL / np.ndarray (H,W,3/4 uint8) / path / url
            mode:   "overlay"      -> RGB with colored overlay on mask
                    "cutout"       -> RGBA, alpha=0 outside mask
                    "binary-mask"  -> single-channel 0/255 PIL image
                    "selected-box" -> RGB with only the selected box marked (no SAM)
            return_debug: include boxes, scores, vote info, etc.
            debug_save_dir: if set, saves a few aids (selected box vis, etc.)
        Returns:
            {
              "segmented_image": PIL.Image (RGB or RGBA),
              "mask": np.ndarray (H,W) uint8 in {0,1},
              "selected_box_xyxy": [x1,y1,x2,y2],
              "selected_index": int,
              "vote_info": dict,
              "dino_scores": list[float],
              "dino_labels": list[str],
              ...
            }
        """
        t0 = time.perf_counter()

        # 0) Inputs
        pil = _load_image_any(image)
        ref_paths = _list_images(ref_folder_path)
        if len(ref_paths) == 0:
            raise RuntimeError(f"No reference images found in: {ref_folder_path}")

        # 1) Detect
        t1s = time.perf_counter()
        boxes_xyxy, dino_scores, dino_labels = _detect_boxes_with_hf_gdino(
            pil, query, self.gd_processor, self.gd_model,
            box_threshold=self.box_threshold, text_threshold=self.text_threshold,
            nms_iou=self.nms_iou, max_boxes=self.max_boxes
        )
        t1e = time.perf_counter()
        print(f"[Time][segment] detection: {t1e - t1s:.3f}s (boxes={len(boxes_xyxy)})")
        if self.verbose:
            print(f"[Detect] boxes={len(boxes_xyxy)}")

        if boxes_xyxy.shape[0] == 0:
            W, H = pil.size
            empty = np.zeros((H, W), dtype=np.uint8)
            print(f"[Time][segment] total: {time.perf_counter() - t0:.3f}s (no boxes)")
            return {
                "segmented_image": pil.copy(),
                "mask": empty,
                "selected_box_xyxy": None,
                "selected_index": None,
                "vote_info": None,
                "dino_scores": dino_scores.tolist() if len(dino_scores) else [],
                "dino_labels": dino_labels,
                "elapsed_sec": time.perf_counter() - t0,
                "used_sam2": self.using_sam2,
            }

        # 2) Crops (for voting)
        t2s = time.perf_counter()
        crops = self._crop_padded(pil, boxes_xyxy)
        t2e = time.perf_counter()
        print(f"[Time][segment] cropping: {t2e - t2s:.3f}s (C={len(crops)})")

        # 3) Embed references & crops (주의: 여기서는 self.embedder 사용; backend는 생성 시 설정됨)
        t3s = time.perf_counter()
        ref_pils = [_load_image_any(p) for p in ref_paths]
        ref_feats = self.embedder.embed_pils(ref_pils)    # (R,D)
        t3e = time.perf_counter()
        print(f"[Time][segment] embed_refs: {t3e - t3s:.3f}s")

        t4s = time.perf_counter()
        crop_feats = self.embedder.embed_pils(crops)      # (C,D)
        t4e = time.perf_counter()
        print(f"[Time][segment] embed_crops: {t4e - t4s:.3f}s")

        # 4) Similarity + majority voting
        t5s = time.perf_counter()
        sim = ref_feats @ crop_feats.t()                  # (R,C)
        selected_j, vote_info = _majority_vote(sim, tie_break=tie_break)
        t5e = time.perf_counter()
        print(f"[Time][segment] voting: {t5e - t5s:.3f}s (winner={selected_j})")

        # 5) Selected box visualization (optional)
        if debug_save_dir:
            os.makedirs(debug_save_dir, exist_ok=True)
            _draw_bboxes(pil, boxes_xyxy.tolist(), selected_index=selected_j)\
                .save(os.path.join(debug_save_dir, "selected_box.png"))

        # 6) Segmentation (SAM) for the winning box
        t6s = time.perf_counter()
        chosen_box = boxes_xyxy[[selected_j], :]  # (1, 4)
        masks = _segment_with_hf_sam(
            pil, chosen_box, self.sam_model, self.sam_processor,
            device=self.device, multimask_output=False
        )
        mask = masks[0] if masks.ndim == 3 else masks   # (H,W) uint8 in {0,1}
        t6e = time.perf_counter()
        print(f"[Time][segment] SAM: {t6e - t6s:.3f}s")

        # 7) Compose final image
        t7s = time.perf_counter()
        if mode == "binary-mask":
            seg_im = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
        elif mode == "cutout":
            seg_im = _alpha_cutout(pil, mask)
        elif mode == "selected-box":
            seg_im = _draw_bboxes(pil, boxes_xyxy.tolist(), selected_index=selected_j)
        else:  # "overlay"
            seg_im = _overlay_mask_rgb(pil, mask, color=(0, 0, 255))
        t7e = time.perf_counter()
        print(f"[Time][segment] compose: {t7e - t7s:.3f}s")

        out = {
            "segmented_image": seg_im,
            "mask": mask.astype(np.uint8),
            "selected_box_xyxy": boxes_xyxy[selected_j].tolist(),
            "selected_index": int(selected_j),
            "vote_info": vote_info if return_debug else None,
            "dino_scores": dino_scores.tolist(),
            "dino_labels": dino_labels,
            "elapsed_sec": time.perf_counter() - t0,
            "used_sam2": self.using_sam2,
        }

        # optional dumps
        if debug_save_dir:
            seg_im.save(os.path.join(debug_save_dir, f"segmented_{mode}.png"))
            with open(os.path.join(debug_save_dir, "vote_info.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "query": query,
                    "ref_images": ref_paths,
                    "vote_info": vote_info,
                    "boxes_xyxy": boxes_xyxy.tolist(),
                    "dino_scores": dino_scores.tolist(),
                    "dino_labels": dino_labels,
                }, f, ensure_ascii=False, indent=2)

        print(f"[Time][segment] total: {out['elapsed_sec']:.3f}s")
        return out

_GLOBAL_SEGMENTER: Optional[PersonalizedSegmenter] = None

def get_personalized_segmenter(**kwargs) -> PersonalizedSegmenter:
    """
    Create or reuse a global segmenter instance so we don't reload models every frame.
    Pass kwargs on first call; subsequent calls reuse the same instance.
    """
    global _GLOBAL_SEGMENTER
    if _GLOBAL_SEGMENTER is None:
        _GLOBAL_SEGMENTER = PersonalizedSegmenter(**kwargs)
    return _GLOBAL_SEGMENTER
