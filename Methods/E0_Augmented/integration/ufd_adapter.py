"""UFD score adapter. Heavy dependencies are imported only when needed."""

import hashlib
import importlib
import math
from pathlib import Path
import sys

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def baseline_preprocess():
    # Intentionally NO Resize and NO EXIF transpose. Do not use CLIP's default transform.
    from torchvision import transforms
    return transforms.Compose([
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


class UFDAdapter:
    def __init__(self, model, *, threshold, preprocess=None, device="cpu", model_metadata=None):
        import torch
        if isinstance(threshold, bool) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be finite and in [0, 1]")
        self.threshold = float(threshold)
        self.device = str(device)
        self.model = model.to(device).eval()
        self.preprocess = baseline_preprocess() if preprocess is None else preprocess
        self.metadata = dict(model_metadata or {"model_kind": "injected/mock"})
        self.metadata.update({"device": str(device), "threshold": self.threshold,
                              "prediction_rule": "score_fake > threshold",
                              "preprocessing": "RGB -> perturbation -> CenterCrop(224) -> ToTensor -> CLIP Normalize",
                              "clip_mean": MEAN, "clip_std": STD,
                              "preprocess_kind": "baseline_torchvision" if preprocess is None else "injected"})

    @classmethod
    def from_ufd(cls, ufd_root, checkpoint, *, threshold, device="cpu"):
        import torch
        root = Path(ufd_root).resolve(strict=True)
        checkpoint = Path(checkpoint).resolve(strict=True)
        if not (root / "models" / "__init__.py").is_file():
            raise ValueError("ufd_root must contain the complete UFD models/ package")
        if "models" in sys.modules:
            origin = getattr(sys.modules["models"], "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(root):
                raise RuntimeError("A different models package is already imported; use a fresh process")
        old_flag = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(root))
        try:
            models = importlib.import_module("models")
            if not Path(models.__file__).resolve().is_relative_to(root):
                raise RuntimeError("models did not resolve inside ufd_root")
            model = models.get_model("CLIP:ViT-L/14")
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.fc.load_state_dict(state, strict=True)
        finally:
            sys.path.pop(0)
            sys.dont_write_bytecode = old_flag
        metadata = {"model_kind": "UFD CLIP:ViT-L/14", "ufd_root": str(root),
                    "models_init_sha256": sha256(root / "models" / "__init__.py"),
                    "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint)}
        return cls(model, threshold=threshold, device=device, model_metadata=metadata)

    def predict(self, rgb_image):
        """One image, one output logit; no precision/autocast changes or calibration."""
        import torch
        if rgb_image.mode != "RGB":
            raise ValueError("Adapter expects an RGB image after perturbation")
        tensor = self.preprocess(rgb_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(tensor)
            if output.numel() != 1:
                raise ValueError("Expected exactly one logit per image")
            logit = float(output.flatten()[0].item())
            score = float(output.sigmoid().flatten()[0].item())
        if not math.isfinite(logit) or not math.isfinite(score):
            raise ValueError("Model returned a non-finite prediction")
        return {"logit": logit, "score_fake": score,
                "y_pred": int(score > self.threshold)}
