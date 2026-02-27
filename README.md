# PyTorch-Grad-CAM

A flexible, modular library implementing many Class Activation Map (CAM) methods in PyTorch for visualizing and interpreting deep neural networks. Supports classification, segmentation, object detection, and more, with a focus on research and practical applications.

## Features
- **Multiple CAM Methods:** GradCAM, GradCAM++, ScoreCAM, AblationCAM, EigenCAM, LayerCAM, FullGrad, FinerCAM, ShapleyCAM, XGradCAM, KPCA-CAM, RandomCAM, and more.
- **Model Support:** Works with CNNs, Vision Transformers (ViT, Swin), CLIP, and custom PyTorch models.
- **Flexible Targeting:** Supports multi-layer, multi-target, and custom target definitions.
- **Metrics & Evaluation:** Includes perturbation-based metrics and confidence change analysis.
- **Visualization Utilities:** Overlay CAMs on images, preprocess and deprocess images, and more.
- **Extensive Examples & Tutorials:** Usage scripts for popular models, Jupyter tutorials, and test coverage.

## Installation

```bash
pip install torch torchvision
pip install -r requirements.txt
```

Or install from source:

```bash
git clone https://github.com/jacobgil/pytorch-grad-cam.git
cd pytorch-grad-cam
pip install .
```

## Quick Start Example

```python
import torch
import torchvision.models as models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import preprocess_image, show_cam_on_image

model = models.resnet18(pretrained=True)
target_layers = [model.layer4[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

# Prepare input image (numpy array, float32, range [0, 1])
input_tensor = preprocess_image(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# Generate CAM
grayscale_cam = cam(input_tensor=input_tensor)
cam_image = show_cam_on_image(img, grayscale_cam[0, :])
```

## Usage Examples
- See `usage_examples/` for scripts on ViT, Swin Transformer, CLIP, and more.
- See `tutorials/` for Jupyter notebooks on advanced topics and metrics.

## Supported CAM Methods
- GradCAM, GradCAM++, ScoreCAM, AblationCAM, EigenCAM, LayerCAM, FullGrad, FinerCAM, ShapleyCAM, XGradCAM, KPCA-CAM, RandomCAM, and others.

## Advanced Topics
- **Custom Targets:** Define your own target functions for flexible attribution.
- **Multi-layer Aggregation:** Aggregate CAMs from multiple layers.
- **Metrics:** Evaluate CAM quality with perturbation and confidence metrics.

## Testing

Run all tests with:

```bash
pytest tests/
```

## License

MIT License. See [LICENSE](LICENSE).

## References
- [Original Grad-CAM Paper](https://arxiv.org/abs/1610.02391)
- [Project GitHub](https://github.com/jacobgil/pytorch-grad-cam)

---

For more details, see the code, examples, and tutorials in this repository.
