"""Extract frozen image features. No image label enters the backbone."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .data import COUNTS, Dataset

MODELS = {
    "dino": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
             "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"),
    "siglip": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
               "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b"),
}


def model_for(name, folder):
    from transformers import Dinov2Model, SiglipVisionModel
    repo, rev, expected = MODELS[name]
    if folder is None:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(repo, revision=rev, allow_patterns=["config.json", "model.safetensors"]))
    else:
        path = folder / repo
    with (path / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Weight mismatch: {repo} @ {rev}")
    cls = Dinov2Model if name == "dino" else SiglipVisionModel
    return cls.from_pretrained(path, local_files_only=True, use_safetensors=True,
                               torch_dtype=torch.bfloat16).cuda().eval()


def pixels(path, size):
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_CUBIC)


@torch.inference_mode()
def extract(model, name, data, out):
    # Both models see the full image and its flip. Use model-specific normalization.
    dino = name == "dino"
    size = 336 if dino else 224
    mean, std = ((.485, .456, .406), (.229, .224, .225)) if dino else ((.5,) * 3, (.5,) * 3)
    mean, std = torch.tensor([mean, std], device="cuda")
    result = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i in range(0, len(data.paths), 64):
            batch = np.stack(list(pool.map(lambda p: pixels(p, size), data.paths[i:i+64])))
            x = torch.from_numpy(batch).cuda()
            x = ((x / 255. - mean) / std).permute(0, 3, 1, 2).bfloat16()
            out_model = model(torch.cat((x, x.flip(3))))
            pooled = out_model.pooler_output.float()
            parts = out_model.last_hidden_state[:, int(dino):].float().mean(1)
            features = torch.cat([F.normalize(pooled), F.normalize(parts)], dim=1)
            left, right = features.chunk(2)
            result.append(F.normalize(left + right).cpu().half().numpy())
            if i % 2048 == 0:
                print(name, data.name, i, len(data.y), flush=True)
    dest = out / "transfer" / data.name
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / f"{name}.npz", x=np.vstack(result), row=np.arange(len(data.y)))
    print(name, data.name, "done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weights", type=Path, help="Optional directory with owner/model subfolders")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for key in args.models:
        net = model_for(key, args.weights)
        for ds in COUNTS:
            extract(net, key, Dataset(ds, args.data), args.out)
        del net
