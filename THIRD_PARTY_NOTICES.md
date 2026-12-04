# External resources

The MIT license in this repository covers the PreFeR implementation. Downloaded datasets, features, annotations and model weights remain subject to their original terms; they are not distributed in this repository.

- [OpenAI CLIP](https://github.com/openai/CLIP): frozen CLIP features and the text projection from ViT-B/32. CLIP is distributed under the [MIT license, copyright 2021 OpenAI](https://github.com/openai/CLIP/blob/main/LICENSE). The preparation script downloads the upstream weights; no CLIP source or weights are bundled.
- [MSC-PRVR](https://github.com/admins97/MSC_PRVR): public PRVR feature packages and the text-correlation preservation objective used by PreFeR. The release implements the distance and angle relations directly, with chunked angle evaluation; it does not bundle the MSC model or training framework.
- [QVHighlights / Moment-DETR](https://github.com/jayleicn/moment_detr): query annotations downloaded during preparation. The annotations use [CC BY-NC-SA 4.0](https://github.com/jayleicn/moment_detr/blob/main/data/LICENSE), independently of this repository's code license.
- [CG-DETR](https://github.com/wjun0830/CGDETR): download entry for the QVHighlights CLIP feature archive. No CG-DETR source is bundled.
- PyTorch, Triton, NumPy, h5py and PyYAML are installed as dependencies and retain their respective licenses.
