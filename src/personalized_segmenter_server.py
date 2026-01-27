import os
import sys
import json
import time
import argparse
import asyncio
import logging
import traceback
import msgpack
import numpy as np
from typing import Any, Dict, Optional, List
import websockets
from websockets.server import WebSocketServerProtocol
from PIL import Image
from personalized_segmenter import get_personalized_segmenter, PersonalizedSegmenter

def get_logger(name: str = "segserver") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(h)
    logger.setLevel(logging.INFO)
    return logger

LOGGER = get_logger("segserver")
DEBUG = os.environ.get("SEG_SERVER_DEBUG", "0") not in ("0", "", "false", "False")
if DEBUG:
    LOGGER.setLevel(logging.DEBUG)

def _pack_array(obj):
    if (isinstance(obj, (np.ndarray, np.generic))) and getattr(obj, "dtype", None) is not None:
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype for msgpack: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj

def _unpack_array(obj):
    if isinstance(obj, dict) and b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=tuple(obj[b"shape"]))
    if isinstance(obj, dict) and b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj

MPACK = dict(default=_pack_array, use_bin_type=True)
MUNPACK = dict(object_hook=_unpack_array, raw=False)

class SegRPC:
    def __init__(self, seg: PersonalizedSegmenter):
        self.seg = seg
        self.lock = asyncio.Lock()
        self.tokens = set()
        self.session_token = {}

    def hello(self) -> Dict[str, Any]:
        ref_keys = list(self.seg.preembedded_references.keys())
        d = {
            "type": "hello",
            "server": "personalized_segmenter",
            "version": "1.1.0",
            "pid": os.getpid(),
            "device": getattr(self.seg, "device", "cpu"),
            "using_sam2": bool(getattr(self.seg, "using_sam2", False)),
            "preembedded_keys": ref_keys,
            "registered_tokens": sorted(list(self.tokens)),
            "time": time.time(),
        }
        return d

    def _match_unique_token(self, prompt: str) -> Optional[str]:
        p = prompt.lower()
        matches = {t: p.count(t.lower()) for t in self.tokens if t.lower() in p}
        if not matches:
            return None
        total = sum(matches.values())
        if total != 1:
            raise ValueError(f"Ambiguous personal tokens in prompt; matches={matches}")
        return next(iter(matches.keys()))

    async def _register_with_images(self, token: str, images: List[np.ndarray], dino_model_id: str, dino_pool: str):
        embedder = self.seg._get_dinov2_embedder(dino_model_id, dino_pool)
        pils = []
        for im in images:
            a = np.asarray(im)
            if a.ndim == 3 and a.shape[2] in (3, 4):
                if a.shape[2] == 4:
                    a = a[:, :, :3]
                pils.append(Image.fromarray(a.astype(np.uint8), mode="RGB"))
        feats = embedder.embed_pils(pils)
        entry = {
            "backend": "dinov2",
            "dino_model_id": dino_model_id,
            "dino_pool": dino_pool,
            "paths": [],
            "features": feats,
            "normalized": True,
            "created": time.time(),
        }
        self.seg.preembedded_references[token] = entry
        self.seg._last_preembedded_key = token
        self.tokens.add(token)
        return {"token": token, "R": int(feats.shape[0])}

    async def dispatch(self, req: Dict[str, Any]) -> Dict[str, Any]:
        op = req.get("op", "")
        rid = req.get("id", None)
        try:
            if op == "health":
                out = {"status": "ok", "time": time.time()}

            elif op == "preembed_reference":
                kw = {
                    "ref_folder_path": req["ref_img_path"],
                    "name": req.get("name"),
                    "dino_model_id": req.get("dino_model_id", "facebook/dinov2-base"),
                    "dino_pool": req.get("dino_pool", "cls"),
                    "overwrite": bool(req.get("overwrite", True)),
                }
                async with self.lock:
                    entry = self.seg.preembed_reference(**kw)
                if kw["name"]:
                    self.tokens.add(kw["name"])
                out = {
                    "key": req.get("name") or kw["ref_folder_path"],
                    "R": int(entry["features"].shape[0]),
                    "dino_model_id": entry.get("dino_model_id"),
                    "dino_pool": entry.get("dino_pool"),
                }

            elif op == "register_personal_object":
                token = str(req["token"])
                dino_model_id = req.get("dino_model_id", "facebook/dinov2-base")
                dino_pool = req.get("dino_pool", "cls")
                if "images" in req and isinstance(req["images"], list) and len(req["images"]) > 0:
                    imgs = req["images"]
                    async with self.lock:
                        out = await self._register_with_images(token, imgs, dino_model_id, dino_pool)
                else:
                    ref_path = req.get("ref_img_path", "")
                    async with self.lock:
                        entry = self.seg.preembed_reference(ref_folder_path=ref_path, name=token, dino_model_id=dino_model_id, dino_pool=dino_pool, overwrite=True)
                    self.tokens.add(token)
                    out = {"token": token, "R": int(entry["features"].shape[0])}

            elif op == "list_personal_objects":
                out = {"tokens": sorted(list(self.tokens))}

            elif op == "enable_sam2_tracking":
                model_id = req.get("model_id", "facebook/sam2.1-hiera-tiny")
                obj_id = int(req.get("obj_id", 1))
                async with self.lock:
                    self.seg.enable_sam2_tracking(model_id=model_id, obj_id=obj_id)
                out = {"using_sam2": True, "model_id": model_id, "obj_id": obj_id}

            elif op == "reset_sam2_tracking":
                session_id = req.get("session_id", None)
                async with self.lock:
                    self.seg.reset_sam2_tracking(session_id=session_id)
                if session_id is None:
                    self.session_token.clear()
                else:
                    self.session_token.pop(session_id, None)
                out = {"reset": True, "session_id": session_id}

            elif op == "segment":
                img = req["image"]
                query = req.get("query", "object")
                ref_path = req["ref_img_path"]
                mode = req.get("mode", "overlay")
                pil = Image.fromarray(img.astype(np.uint8), mode="RGB")
                async with self.lock:
                    r = self.seg.segment(query=query, ref_folder_path=ref_path, image=pil, mode=mode, return_debug=False)
                seg_np = np.array(r["segmented_image"])
                out = {
                    "segmented_image": seg_np,
                    "mask": r.get("mask"),
                    "selected_box_xyxy": r.get("selected_box_xyxy"),
                    "selected_index": r.get("selected_index"),
                    "used_sam2": r.get("used_sam2", False),
                    "elapsed_sec": r.get("elapsed_sec", None),
                }

            elif op == "segment_using_embedded_reference":
                img = req["image"]
                query = req.get("query", "object")
                key = req.get("key", None)
                mode = req.get("mode", "overlay")
                pil = Image.fromarray(img.astype(np.uint8), mode="RGB")
                async with self.lock:
                    r = self.seg.segment_using_embedded_reference(query=query, image=pil, mode=mode, return_debug=False, key=key)
                seg_np = np.array(r["segmented_image"])
                out = {
                    "segmented_image": seg_np,
                    "mask": r.get("mask"),
                    "selected_box_xyxy": r.get("selected_box_xyxy"),
                    "selected_index": r.get("selected_index"),
                    "used_sam2": r.get("used_sam2", False),
                    "elapsed_sec": r.get("elapsed_sec", None),
                }

            elif op == "start_realtime_tracking_using_embedded_reference":
                img = req["image"]
                query = req.get("query", "object")
                key = req.get("key", None)
                session_id = req.get("session_id", "default")
                mode = req.get("mode", "overlay")
                obj_id = req.get("obj_id", None)
                pil = Image.fromarray(img.astype(np.uint8), mode="RGB")
                async with self.lock:
                    r = self.seg.start_realtime_tracking_using_embedded_reference(query=query, image=pil, key=key, mode=mode, session_id=session_id, obj_id=obj_id)
                seg_np = np.array(r["segmented_image"])
                out = {
                    "segmented_image": seg_np,
                    "mask": r.get("mask"),
                    "selected_box_xyxy": r.get("selected_box_xyxy"),
                    "selected_index": r.get("selected_index"),
                    "used_sam2_video": r.get("used_sam2_video", True),
                    "stream_inited": r.get("stream_inited", True),
                }

            elif op == "realtime_track_step":
                img = req["image"]
                session_id = req.get("session_id", "default")
                mode = req.get("mode", "overlay")
                pil = Image.fromarray(img.astype(np.uint8), mode="RGB")
                start_time = time.time()
                async with self.lock:
                    r = self.seg.realtime_track_step(image=pil, mode=mode, session_id=session_id)
                
                print(f"Real-time segmentation tracking step time: {time.time() - start_time:.3f}s")
                seg_np = np.array(r["segmented_image"])
                tok = self.session_token.get(session_id, None)
                out = {
                    "segmented_image": seg_np,
                    "mask": r.get("mask"),
                    "selected_box_xyxy": r.get("selected_box_xyxy"),
                    "selected_index": r.get("selected_index"),
                    "used_sam2_video": r.get("used_sam2_video", True),
                    "stream_inited": r.get("stream_inited", True),
                    "used_token": tok,
                }

            elif op == "start_prompt_tracking":
                img = req["image"]
                prompt = req.get("prompt", "")
                gd_query = req.get("gd_query", "object")
                session_id = req.get("session_id", "default")
                mode = req.get("mode", "overlay")
                tok = self._match_unique_token(prompt)
                if tok is None:
                    seg_np = img
                    out = {"segmented_image": seg_np, "used_token": None, "stream_inited": False}
                else:
                    pil = Image.fromarray(img.astype(np.uint8), mode="RGB")
                    async with self.lock:
                        r = self.seg.start_realtime_tracking_using_embedded_reference(
                            query=gd_query, image=pil, key=tok, mode=mode, session_id=session_id, obj_id=None
                        )
                    seg_np = np.array(r["segmented_image"])
                    self.session_token[session_id] = tok
                    out = {
                        "segmented_image": seg_np,
                        "mask": r.get("mask"),
                        "selected_box_xyxy": r.get("selected_box_xyxy"),
                        "selected_index": r.get("selected_index"),
                        "used_sam2_video": r.get("used_sam2_video", True),
                        "stream_inited": r.get("stream_inited", True),
                        "used_token": tok,
                    }

            elif op == "prompt_track_step":
                img = req["image"]
                session_id = req.get("session_id", "default")
                mode = req.get("mode", "overlay")
                pil = Image.fromarray(img.astype(np.uint8), mode="RGB")
                async with self.lock:
                    r = self.seg.realtime_track_step(image=pil, mode=mode, session_id=session_id)
                seg_np = np.array(r["segmented_image"])
                tok = self.session_token.get(session_id, None)
                out = {
                    "segmented_image": seg_np,
                    "mask": r.get("mask"),
                    "selected_box_xyxy": r.get("selected_box_xyxy"),
                    "selected_index": r.get("selected_index"),
                    "used_sam2_video": r.get("used_sam2_video", True),
                    "stream_inited": r.get("stream_inited", True),
                    "used_token": tok,
                }

            elif op == "open_vocab_detect":
                img = req["image"]
                query = req.get("query", "object")
                mode = req.get("mode", "selected-box")
                with_sam = bool(req.get("with_sam", False))
                kw = {
                    "box_threshold": req.get("box_threshold", None),
                    "text_threshold": req.get("text_threshold", None),
                    "nms_iou": req.get("nms_iou", None),
                    "max_boxes": req.get("max_boxes", None),
                }
                pil = Image.fromarray(img.astype(np.uint8), mode="RGB")
                async with self.lock:
                    r = self.seg.detect_open_vocab(
                        query=query,
                        image=pil,
                        mode=mode,
                        with_sam=with_sam,
                        **kw,
                    )
                seg_np = np.array(r["segmented_image"])
                out = {
                    "segmented_image": seg_np,
                    "mask": r.get("mask"),
                    "boxes_xyxy": r.get("boxes_xyxy"),
                    "scores": r.get("scores"),
                    "labels": r.get("labels"),
                    "selected_box_xyxy": r.get("selected_box_xyxy"),
                    "selected_index": r.get("selected_index"),
                    "elapsed_sec": r.get("elapsed_sec"),
                }

            else:
                raise ValueError(f"Unknown op: {op}")

            return {"ok": True, "id": rid, "result": out}
        except Exception as e:
            tb = traceback.format_exc()
            LOGGER.error("RPC error on op=%s: %s\n%s", op, e, tb)
            return {"ok": False, "id": rid, "error": f"{type(e).__name__}: {e}", "traceback": tb}

class SegServer:
    def __init__(self, seg: PersonalizedSegmenter, ping_interval: int, ping_timeout: int):
        self.rpc = SegRPC(seg)
        self.ping_interval = ping_interval
        self.ping_timeout = ping_timeout

    async def handler(self, ws: WebSocketServerProtocol):
        hello = self.rpc.hello()
        await ws.send(msgpack.packb(hello, **MPACK))
        LOGGER.info("Client connected: %s", ws.remote_address)
        try:
            async for msg in ws:
                if isinstance(msg, str):
                    if msg.strip().lower() == "ping":
                        await ws.send("pong")
                        continue
                    resp = {"ok": False, "error": "Expected binary msgpack payload"}
                    await ws.send(msgpack.packb(resp, **MPACK))
                    continue
                req = msgpack.unpackb(msg, **MUNPACK)
                if DEBUG:
                    LOGGER.debug("REQ: %s", {k: (v if k != "image" else f"<ndarray {v.shape} {v.dtype}>") for k, v in req.items()})
                resp = await self.rpc.dispatch(req)
                await ws.send(msgpack.packb(resp, **MPACK))
        finally:
            LOGGER.info("Client disconnected: %s", ws.remote_address)

def build_segmenter_from_args(args) -> PersonalizedSegmenter:
    seg = get_personalized_segmenter(
        device=args.device,
        det_model_id=args.det_model_id,
        sam_model_id=args.sam_model_id,
        embed_backend=args.embed_backend,
        dino_model_id=args.dino_model_id,
        dino_pool=args.dino_pool,
        embed_batch_size=args.embed_batch_size,
        embed_amp=not args.no_amp,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        nms_iou=args.nms_iou,
        max_boxes=args.max_boxes,
        crop_padding_ratio=args.crop_padding_ratio,
        verbose=args.verbose,
    )
    if args.enable_sam2:
        seg.enable_sam2_tracking(model_id=args.sam_model_id, obj_id=args.obj_id)
    return seg

def parse_args():
    p = argparse.ArgumentParser("PersonalizedSegmenter WebSocket Server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8012)
    p.add_argument("--device", default="cuda" if (os.environ.get("CUDA_VISIBLE_DEVICES") is not None) else "cpu")
    p.add_argument("--det-model-id", default="IDEA-Research/grounding-dino-tiny")
    p.add_argument("--sam-model-id", default="facebook/sam2.1-hiera-tiny")
    p.add_argument("--embed-backend", default="dinov2", choices=["dinov2", "open_clip", "hf_clip"])
    p.add_argument("--dino-model-id", default="facebook/dinov2-base")
    p.add_argument("--dino-pool", default="cls", choices=["cls", "mean"])
    p.add_argument("--embed-batch-size", type=int, default=32)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--box-threshold", type=float, default=0.25)
    p.add_argument("--text-threshold", type=float, default=0.20)
    p.add_argument("--nms-iou", type=float, default=0.50)
    p.add_argument("--max-boxes", type=int, default=100)
    p.add_argument("--crop-padding-ratio", type=float, default=0.02)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--enable-sam2", action="store_true")
    p.add_argument("--obj-id", type=int, default=1)
    p.add_argument("--preembed-ref", default="")
    p.add_argument("--preembed-name", default="")
    p.add_argument("--register-token", default="")
    p.add_argument("--register-ref", default="")
    p.add_argument("--register-config", default="")
    p.add_argument("--ping-interval", type=int, default=60)
    p.add_argument("--ping-timeout", type=int, default=300)
    return p.parse_args()

async def amain():
    args = parse_args()
    seg = build_segmenter_from_args(args)
    server = SegServer(seg, ping_interval=args.ping_interval, ping_timeout=args.ping_timeout)
    if args.preembed_ref and args.preembed_name:
        try:
            entry = seg.preembed_reference(ref_folder_path=args.preembed_ref, name=args.preembed_name, dino_model_id=args.dino_model_id, dino_pool=args.dino_pool, overwrite=True)
            server.rpc.tokens.add(args.preembed_name)
        except Exception:
            pass
    if args.register_token and args.register_ref:
        try:
            entry = seg.preembed_reference(ref_folder_path=args.register_ref, name=args.register_token, dino_model_id=args.dino_model_id, dino_pool=args.dino_pool, overwrite=True)
            server.rpc.tokens.add(args.register_token)
        except Exception:
            pass
    if args.register_config and os.path.isfile(args.register_config):
        LOGGER.info(f"Register Configuration {args.register_config}")
        try:
            with open(args.register_config, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            LOGGER.info(f"cfg: {cfg}")
            if isinstance(cfg, list):
                for item in cfg:
                    tok = str(item["name"])
                    path = str(item["reference_image_path"])
                    try:
                        LOGGER.info(f"Preembed on {item}")
                        entry = seg.preembed_reference(
                            ref_folder_path=path, name=tok,
                            dino_model_id=args.dino_model_id, dino_pool=args.dino_pool, overwrite=True
                        )
                        server.rpc.tokens.add(tok)
                    except Exception:
                        LOGGER.exception("Wrong preembedding")
            elif isinstance(cfg, dict):
                for tok, path in cfg.items():
                    try:
                        entry = seg.preembed_reference(
                            ref_folder_path=str(path), name=str(tok),
                            dino_model_id=args.dino_model_id, dino_pool=args.dino_pool, overwrite=True
                        )
                        server.rpc.tokens.add(str(tok))
                    except Exception:
                        pass
            else:
                LOGGER.warning("register_config ignored: unsupported JSON shape")
        except Exception:
            LOGGER.exception("Couldn't read or parse register_config JSON")

    async with websockets.serve(server.handler, args.host, args.port, compression=None, max_size=None, ping_interval=args.ping_interval, ping_timeout=args.ping_timeout):
        LOGGER.info("Segmentation server listening on ws://%s:%d", args.host, args.port)
        await asyncio.Future()

if __name__ == "__main__":
    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        LOGGER.info("Server stopped.")
