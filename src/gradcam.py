import base64
import cv2
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def explain(model, tensor, pil_img, class_idx=None) -> str:
    """Return a base64 PNG of the Grad-CAM overlay for the given class."""
    targets = [ClassifierOutputTarget(class_idx)] if class_idx is not None else None
    with GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        heat = cam(input_tensor=tensor, targets=targets)[0]
    rgb = np.array(pil_img.convert("RGB").resize((224, 224))).astype(np.float32) / 255.0
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    _, buf = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode()
