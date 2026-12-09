"""Shared frozen DINOv2 encoder. No object shape or task assumptions."""
from collections import OrderedDict
from hashlib import sha256
from threading import Lock
import numpy as np

PATCH = 14


def load_encoder(assets):
    import torch
    from safetensors import SafetensorError, safe_open

    repo = assets / "torch/hub/facebookresearch_dinov2_main"
    with torch.device("meta"):
        encoder = torch.hub.load(str(repo), "dinov2_vitg14", source="local", pretrained=False)
    encoder.blocks = encoder.blocks[:24]
    encoder.norm = torch.nn.Identity()
    prefix = "encoder.model."
    try:
        with safe_open(assets / "map-verified.safetensors", framework="pt") as weights:
            state = {key.removeprefix(prefix): weights.get_tensor(key)
                     for key in weights.keys() if key.startswith(prefix)}
    except SafetensorError as exc:
        raise RuntimeError(f"Could not read the local DINOv2 weights: {exc}") from exc
    loaded = encoder.load_state_dict(state, strict=False, assign=True)
    if set(loaded.missing_keys) != {"mask_token"} or loaded.unexpected_keys:
        raise RuntimeError(f"Unexpected DINOv2 checkpoint keys: {loaded}")
    # This unmasked inference path never reads mask_token. Materialize the sole
    # missing meta parameter so the encoder can safely move to a GPU.
    encoder.mask_token = torch.nn.Parameter(torch.zeros(encoder.mask_token.shape), requires_grad=False)
    return encoder.eval()


def encode(encoder, rgb):
    import torch
    import torch.nn.functional as F

    h, w = rgb.shape[:2]
    device = next(encoder.parameters()).device
    with torch.inference_mode():
        pixels = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).float().div(255).permute(2, 0, 1)[None]
        pixels = F.pad(pixels, (0, -w % PATCH, 0, -h % PATCH), mode="replicate")
        mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
        std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
        tokens = encoder.forward_features((pixels - mean) / std)["x_prenorm"][0, 1:]
        features = F.normalize(tokens)
        rr, cc = np.mgrid[PATCH // 2:pixels.shape[-2]:PATCH, PATCH // 2:pixels.shape[-1]:PATCH]
        rc = np.column_stack((rr.ravel(), cc.ravel()))
        inside = (rc[:, 0] < h) & (rc[:, 1] < w)
        return rc[inside], features[inside]


class Dinov2Features:
    def __init__(self, assets, *, device="cpu"):
        self.assets = assets
        self.device = device
        self.encoder = None
        self.frames = OrderedDict()
        self.lock = Lock()

    def frame_features(self, rgb):
        rgb = np.ascontiguousarray(rgb)
        key = (rgb.shape, sha256(rgb).digest())
        with self.lock:
            if key not in self.frames:
                if self.encoder is None:
                    self.encoder = load_encoder(self.assets).to(self.device)
                self.frames[key] = encode(self.encoder, rgb)
            self.frames.move_to_end(key)
            if len(self.frames) > 3:
                self.frames.popitem(last=False)
            return self.frames[key]


    def region_features(self, rgb, mask):
        """Normalize selected-region scale without introducing an object template."""
        import cv2
        points = np.argwhere(mask)
        if not len(points):
            return self.frame_features(rgb)
        low, high = points.min(axis=0), points.max(axis=0)+1
        padding = np.maximum(8, (high-low)//4)
        low, high = np.maximum(0, low-padding), np.minimum(rgb.shape[:2], high+padding)
        crop = rgb[low[0]:high[0], low[1]:high[1]]
        scale = min(4., 224/max(crop.shape[:2]))
        height, width = np.maximum(14, np.rint(np.array(crop.shape[:2])*scale).astype(int))
        resized = cv2.resize(crop, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)
        rc, tokens = self.frame_features(resized)
        factors = np.array([height, width])/np.array(crop.shape[:2])
        # OpenCV resize maps pixel centers, not pixel edges.
        return (rc+.5)/factors-.5+low, tokens
