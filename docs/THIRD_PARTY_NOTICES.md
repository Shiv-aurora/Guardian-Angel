# Third-party notices and model/data terms

Guardian Angel's [MIT license](../LICENSE) applies to original Guardian Angel code only. It does not
relicense datasets, images, pretrained parameters, third-party packages, exported runtime
artifacts, or transitive dependencies. This document is a practical provenance index, not legal
advice or a substitute for the license files shipped by each dependency.

## DVS-PedX source data

- Source: [DVS-PedX version 2026](https://doi.org/10.5281/zenodo.18226882)
- Data descriptor: [Scientific Data 13, 614 (2026)](https://doi.org/10.1038/s41597-026-06969-y)
- License reported by Zenodo: CC BY 4.0
- Guardian Angel component: full synthetic CARLA RGB JPEG sequences and their current-frame filename
  labels

The source archive and extracted JPEGs are local-only and Git-ignored. Anyone redistributing the
data must independently satisfy the dataset's attribution and redistribution requirements. The
frozen archive identity and Guardian Angel category mapping are recorded in
[data/crossing-v1/SOURCES.md](../data/crossing-v1/SOURCES.md).

## MobileNetV3 Small implementation and initialization

The crossing classifier uses:

```text
torchvision.models.mobilenet_v3_small
MobileNet_V3_Small_Weights.IMAGENET1K_V1
```

The exact enum and upstream preprocessing metadata are documented by the official
[torchvision MobileNetV3 Small documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_small.html).
Torchvision source is distributed under its
[BSD 3-Clause license](https://github.com/pytorch/vision/blob/main/LICENSE).

The torchvision project separately warns that pretrained models may have their own licenses or
terms derived from training data and makes permission assessment the user's responsibility; see
its official [pretrained-model license notice](https://github.com/pytorch/vision#pre-trained-model-license).
The selected parameter enum is identified as ImageNet-1K V1. ImageNet states that it does not own
the copyright in the indexed images and provides access under its own
[terms and conditions](https://www.image-net.org/download.php).

Consequently, Guardian Angel does not claim that its MIT license grants rights to the pretrained
parameters. Locally trained checkpoints and exported artifacts retain the recorded upstream model
identity and should be reviewed before redistribution or commercial use.

## Python packages

The base installation currently depends on the projects below. Follow the license files included
in the exact installed wheels and review transitive native dependencies as well.

| Component | Role | Upstream license/reference |
|---|---|---|
| PyTorch | training and eager CPU inference | [official license](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| torchvision | MobileNetV3 implementation and pretrained enum | [BSD 3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE) |
| NumPy | arrays and numerical processing | [official license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| OpenCV | JPEG decode, color conversion, resize | [official license](https://github.com/opencv/opencv/blob/4.x/LICENSE) |
| psutil | sampled process RSS and CPU metadata | [BSD 3-Clause](https://github.com/giampaolo/psutil/blob/master/LICENSE) |

Development-only packages such as pytest, pytest-cov, and Ruff retain their own licenses and are
not covered by Guardian Angel's MIT grant.

## Optional runtimes and reporting

Optional extras are not silently installed or selected:

| Component | Role | Upstream license/reference |
|---|---|---|
| ONNX | optional model exchange/export | [Apache 2.0](https://github.com/onnx/onnx/blob/main/LICENSE) |
| ONNX Runtime | optional CPU runtime | [MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| Matplotlib | optional evidence SVG plots | [official license](https://matplotlib.org/stable/project/license.html) |
| ExecuTorch | optional edge runtime/export | [official license](https://github.com/pytorch/executorch/blob/main/LICENSE) |
| XNNPACK | optional delegated CPU kernels | [official license](https://github.com/google/XNNPACK/blob/master/LICENSE) |

Availability, successful export, operator coverage, delegation, numerical agreement, and quality
preservation are separate technical questions. Listing an optional component here is not a claim
that a final benchmark used it or that its license is compatible with every deployment.

For reproducibility, the current ExecuTorch smoke work requires an isolated PyTorch 2.12,
torchvision 0.27, ExecuTorch 1.3 environment and ExecuTorch's bundled `flatc` on `PATH`. Real
checkpoint FP32 and PT2E INT8 XNNPACK smoke tests passed in that environment. ExecuTorch 1.3
failed to load in the main PyTorch 2.13 environment with a `libc10` ABI symbol mismatch. These are
compatibility observations only, not performance, quality, delegation-coverage, or selection
claims.
