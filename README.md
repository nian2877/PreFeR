<h1 align="center"><img src="assets/prefer-wordmark-bold.svg" width="112" height="32" alt="PreFeR">:<br>Preservation-aware Feature Refinement<br>for Partially Relevant Video Retrieval</h1>

<p align="center">
  Qihao Lv<sup>1,*</sup>,   Mingyang Gao<sup>1,*</sup>,   Zhi Gao<sup>1</sup>,   Wei Wu<sup>1</sup>,<br>
  Xiaomeng Fan<sup>1</sup>,   Yuwei Wu<sup>1</sup>,   Yunde Jia<sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>Beijing Institute of Technology<br>
  <sup>2</sup>Shenzhen MSU-BIT University<br>
  <sup>*</sup>Equal contribution
</p>

<p align="center">
  <a href="#overview">Overview</a>   ·  
  <a href="#results">Results</a>   ·  
  <a href="#quick-start">Quick start</a>   ·  
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <b>Preserve visual details. Learn temporal context. Retrieve relevant videos.</b><br>
  <img src="assets/prefer-wordmark.svg" height="16" alt="PreFeR"> combines pretrained frame semantics and complementary temporal representations<br>
  to retrieve untrimmed videos from natural-language queries.
</p>

---

## Overview

<p align="center">
  <a href="assets/teaser.png"><img src="assets/teaser.png" width="100%" alt="PreFeR motivation, preservation-aware adaptation, and in-domain and cross-domain retrieval comparisons"></a>
</p>

<p align="center"><em>Preserving fine-grained visual evidence while learning temporal relations for robust video retrieval.</em></p>

<details>
<summary><b>Abstract</b></summary>

Partially relevant video retrieval (PRVR) aims to retrieve untrimmed videos that contain a moment matching a text query. Existing methods built on CLIP frame features face a granularity mismatch: CLIP aligns one image with one caption, whereas a PRVR query describes a moment that unfolds across frames. However, conventional temporal modeling matches queries solely against adapted features, causing video-level supervision to distort original frame-level semantics and weaken cross-domain generalization versus frozen CLIP. To bridge this mismatch, we propose <img src="assets/prefer-wordmark.svg" height="16" alt="PreFeR">, which injects temporal context into pretrained frame features while retaining them for final similarity scoring. Specifically, a detail-preserving branch refines frame features with local temporal context via a bounded residual update to align with token-pooled content queries. Meanwhile, complementary temporal branches capture context at frame and clip scales for sentence-level query matching. We further introduce a balanced contrastive objective to decouple multiple positive queries and equalize negative video weights. Experiments on four benchmarks demonstrate competitive in-domain retrieval performance and strong cross-domain transfer, with substantial gains over baseline methods in limited-data settings.

</details>

### Method

<p align="center">
  <a href="assets/architecture.png"><img src="assets/architecture.png" width="100%" alt="PreFeR architecture with detail-preserving, frame-context, and clip-context branches"></a>
</p>

<p align="center"><em>Three complementary matching branches connect visual details and temporal context to the query.</em></p>

1. **Preserve frame-level details.** Local temporal attention and a bounded residual update refine frozen CLIP features while keeping pretrained semantics available for matching with content queries.
2. **Learn complementary temporal context.** Residual frame-context and clip-context branches capture relations at different temporal scales and match the sentence query.
3. **Balance the training signal.** Balanced independent-positive contrast (BPC) avoids competition among positive descriptions and balances negative videos, alongside text-relation regularization and hard-negative ranking.

## Results

Recall is measured in percent. **SumR = R@1 + R@5 + R@10 + R@100**. In-domain results for <img src="assets/prefer-wordmark.svg" height="16" alt="PreFeR"> are averaged over three independent runs; each metric is rounded to one decimal place.

### In-domain retrieval

<img src="assets/prefer-wordmark.svg" height="16" alt="PreFeR"> achieves the highest SumR among the compared fixed-feature methods on **ActivityNet Captions, Charades-STA, and QVHighlights**.

Selected comparisons from Table 2 (SumR ↑):

<div align="center">
<table align="center">
<thead><tr>
<th>Method</th>
<th>Setting</th>
<th>ActivityNet</th>
<th>Charades-STA</th>
<th>TVR</th>
<th>QVHighlights</th>
</tr></thead>
<tbody>
<tr>
<td align="left">Frozen CLIP</td>
<td align="left">Frozen baseline</td>
<td align="right">173.0</td>
<td align="right">73.3</td>
<td align="right">164.9</td>
<td align="right">249.6</td>
</tr>
<tr>
<td align="left">GMMFormer v2</td>
<td align="left">Fixed features</td>
<td align="right">196.9</td>
<td align="right">94.2</td>
<td align="right">258.1</td>
<td align="right">225.2</td>
</tr>
<tr>
<td align="left">ProPy</td>
<td align="left">Encoder adaptation</td>
<td align="right">180.0</td>
<td align="right">76.5</td>
<td align="right">212.8</td>
<td align="right">275.5</td>
</tr>
<tr>
<td align="left">ITA</td>
<td align="left">Encoder adaptation</td>
<td align="right">201.4</td>
<td align="right">87.4</td>
<td align="right">224.7</td>
<td align="right">281.9</td>
</tr>
<tr>
<td align="left">HLFormer</td>
<td align="left">Fixed features</td>
<td align="right">198.5</td>
<td align="right">95.1</td>
<td align="right">256.9</td>
<td align="right">---</td>
</tr>
<tr>
<td align="left">Holmes</td>
<td align="left">Fixed features</td>
<td align="right">199.5</td>
<td align="right">97.3</td>
<td align="right">258.5</td>
<td align="right">---</td>
</tr>
<tr>
<td align="left">MSC</td>
<td align="left">Fixed features</td>
<td align="right">202.1</td>
<td align="right">99.7</td>
<td align="right">263.1</td>
<td align="right">234.6</td>
</tr>
<tr>
<td align="left"><strong><img src="assets/prefer-wordmark-bold.svg" height="16" alt="PreFeR"></strong></td>
<td align="left">Fixed features</td>
<td align="right"><strong>217.5</strong></td>
<td align="right"><strong>104.0</strong></td>
<td align="right"><strong>255.7</strong></td>
<td align="right"><strong>292.5</strong></td>
</tr>
</tbody>
</table>
</div>

HLFormer and Holmes are reproduced in this work. “---” denotes unreported results. <img src="assets/prefer-wordmark.svg" height="16" alt="PreFeR"> uses CLIP ViT-L/14 on ActivityNet, Charades-STA, and TVR, and CLIP ViT-B/32 on QVHighlights.

<details>
<summary><b>Full <img src="assets/prefer-wordmark-bold.svg" height="16" alt="PreFeR"> recall metrics</b></summary>

<div align="center">
<table align="center">
<thead><tr>
<th>Dataset</th>
<th>R@1</th>
<th>R@5</th>
<th>R@10</th>
<th>R@100</th>
<th>SumR</th>
</tr></thead>
<tbody>
<tr>
<td align="left">ActivityNet Captions</td>
<td align="right">22.7</td>
<td align="right">46.9</td>
<td align="right">59.5</td>
<td align="right">88.4</td>
<td align="right">217.5</td>
</tr>
<tr>
<td align="left">Charades-STA</td>
<td align="right">4.2</td>
<td align="right">13.4</td>
<td align="right">20.9</td>
<td align="right">65.4</td>
<td align="right">104.0</td>
</tr>
<tr>
<td align="left">TVR</td>
<td align="right">34.3</td>
<td align="right">59.2</td>
<td align="right">68.4</td>
<td align="right">93.8</td>
<td align="right">255.7</td>
</tr>
<tr>
<td align="left">QVHighlights</td>
<td align="right">42.8</td>
<td align="right">71.5</td>
<td align="right">80.1</td>
<td align="right">98.0</td>
<td align="right">292.5</td>
</tr>
</tbody>
</table>
</div>

</details>

### Cross-domain generalization

Train on the source dataset and evaluate directly on the target, keeping the model and score weights fixed. <img src="assets/prefer-wordmark.svg" height="16" alt="PreFeR"> leads the compared training-based methods across all six directions in both R@1 and SumR.

Selected comparisons from Table 1 (SumR ↑, Charades denotes Charades-STA):

<div align="center">
<table align="center">
<thead><tr>
<th>Source → Target</th>
<th>Frozen CLIP</th>
<th>GMMFormer v2</th>
<th>MSC</th>
<th><img src="assets/prefer-wordmark-bold.svg" height="16" alt="PreFeR"></th>
</tr></thead>
<tbody>
<tr>
<td align="left">TVR → ActivityNet</td>
<td align="right">173.0</td>
<td align="right">123.7</td>
<td align="right">123.8</td>
<td align="right"><strong>169.5</strong></td>
</tr>
<tr>
<td align="left">Charades → ActivityNet</td>
<td align="right">173.0</td>
<td align="right">27.6</td>
<td align="right">28.1</td>
<td align="right"><strong>181.5</strong></td>
</tr>
<tr>
<td align="left">ActivityNet → TVR</td>
<td align="right">164.9</td>
<td align="right">75.6</td>
<td align="right">77.4</td>
<td align="right"><strong>175.5</strong></td>
</tr>
<tr>
<td align="left">Charades → TVR</td>
<td align="right">164.9</td>
<td align="right">24.9</td>
<td align="right">25.6</td>
<td align="right"><strong>169.4</strong></td>
</tr>
<tr>
<td align="left">ActivityNet → Charades</td>
<td align="right">73.3</td>
<td align="right">45.8</td>
<td align="right">47.7</td>
<td align="right"><strong>77.0</strong></td>
</tr>
<tr>
<td align="left">TVR → Charades</td>
<td align="right">73.3</td>
<td align="right">44.2</td>
<td align="right">47.4</td>
<td align="right"><strong>78.0</strong></td>
</tr>
</tbody>
</table>
</div>

### Learning with limited supervision

<p align="center">
  <a href="assets/data_efficiency.png"><img src="assets/data_efficiency.png" width="760" alt="SumR versus training-data fraction for PreFeR and MSC on four datasets"></a>
</p>

<p align="center"><em>Retrieval with 10–100% of training videos. Dashed lines show frozen CLIP.</em></p>

<img src="assets/prefer-wordmark.svg" height="16" alt="PreFeR"> consistently outperforms MSC across the evaluated training fractions on ActivityNet, Charades-STA, and QVHighlights, with gains on TVR concentrated in the limited-data setting.

### Fine-grained retrieval

<p align="center">
  <a href="assets/qualitative.png"><img src="assets/qualitative.png" width="100%" alt="Correct and distractor QVHighlights videos with sentence and content-query similarity curves"></a>
</p>

<p align="center"><em>Detail matching strengthens evidence for the target moment and ranks the correct video above a distractor.</em></p>

### Efficiency

<img src="assets/prefer-wordmark.svg" height="16" alt="PreFeR"> has **9.054M trainable parameters**. Table 4 reports the following measurements on one NVIDIA L40 with a training batch size of 128:

<div align="center">
<table align="center">
<thead><tr>
<th>Dataset</th>
<th>Training / epoch (s)</th>
<th>Gallery indexing (s)</th>
<th>Query latency (ms)</th>
<th>Peak training memory (GB)</th>
</tr></thead>
<tbody>
<tr>
<td align="left">ActivityNet Captions</td>
<td align="right">86.50</td>
<td align="right">10.742</td>
<td align="right">1.348</td>
<td align="right">2.079</td>
</tr>
<tr>
<td align="left">TVR</td>
<td align="right">163.53</td>
<td align="right">4.423</td>
<td align="right">0.767</td>
<td align="right">2.145</td>
</tr>
</tbody>
</table>
</div>

## Quick start

### Installation

Linux, Python 3.11 and an NVIDIA GPU are required. Run these commands from the repository root. The pinned environment uses PyTorch 2.0.1 with CUDA 11.8 and Triton 2.0.0. The CUDA driver must support CUDA 11.8.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Data preparation

Download the CLIP feature packages from the [MSC-PRVR data release](https://github.com/admins97/MSC_PRVR#-datasets-clip-features): [ActivityNet](https://drive.google.com/file/d/1WAhc_HUkapy6pAU3QywLHQX0hQ5KX9E3/view), [TVR](https://drive.google.com/file/d/1noQ5XkefygBr9Yq4b5E3AJ0b2wpCdPCI/view), [Charades](https://drive.google.com/file/d/1GxedM5ycq9X__HlFdCwgBe6pNDnaN8T9/view), and [QVHighlights merged video features](https://drive.google.com/file/d/1H6wtB2pkco4jtRy1gnn-PcfVyZDmojzQ/view). QVHighlights additionally needs [QVHighlight.zip](https://drive.google.com/file/d/1LXsZZBsv6Xbg_MmNQOezw0QYKccjcOkP/view), provided by [CG-DETR](https://github.com/wjun0830/CGDETR#-datasets), for its `clip_text/*.npz` features.

Extract `.egg` archives with an EGG-compatible extractor before preparation. ZIP files placed directly inside each dataset directory are extracted automatically. Preserve the feature-package directory names. Extra wrapper directories are allowed.

```text
data/
  activitynet/
    FeatureData/activitynet_clip_L14.h5
    TextData/activitynet_clip_L14.h5
    TextData/activitynettrain.caption.txt
    TextData/activitynetval.caption.txt
  tvr/          # same layout, replacing activitynet with tvr
  charades/     # same layout, replacing activitynet with charades
  qvhighlights/
    real_slowfast_clip.h5
    QVHighlight.zip
```

```bash
for dataset in activitynet tvr charades qvhighlights
do
  python prepare_data.py --dataset "$dataset" --data-root ./data
done
```

Preparation checks split sizes and feature dimensions, and creates portable manifests under `data/<dataset>/prepared/`. QVHighlights preparation downloads the official train/val annotations and frozen CLIP-B/32 weights once, projects the text features, and uses only the 512-dimensional CLIP video channels, padded to 768 dimensions. It merges segment IDs into source-video IDs. For data stored elsewhere, add `--source-dir /path/to/dataset`.

### Training

```bash
python train.py --config configs/activitynet.yaml --data-root ./data --output-dir outputs/activitynet
python train.py --config configs/tvr.yaml --data-root ./data --output-dir outputs/tvr
python train.py --config configs/charades.yaml --data-root ./data --output-dir outputs/charades
python train.py --config configs/qvhighlights.yaml --data-root ./data --output-dir outputs/qvhighlights
```

Each run saves `best.pt` and `last.pt`.

Use `--seed 2` or `--seed 3` with a new output directory for another training seed. To pause after an epoch, add `--stop-after-epoch 3`. Resume with the same configuration:

```bash
python train.py --config configs/activitynet.yaml --data-root ./data --output-dir outputs/activitynet --resume outputs/activitynet/last.pt
```

### Evaluation

```bash
for dataset in activitynet tvr charades qvhighlights
do
  python eval.py --checkpoint "outputs/$dataset/best.pt" --data-root ./data
done
```

Evaluation loads the model configuration from the checkpoint and defaults to the accelerated `coarse25` backend. Add `--backend exact` for exact full-gallery evaluation. Metrics and per-query ranks are saved to `evaluation.json` beside the checkpoint; use `--output` to specify a different path.

## Citation

If you use <img src="assets/prefer-wordmark.svg" height="16" alt="PreFeR"> in your research, please cite the manuscript:

```bibtex
@unpublished{lv2026prefer,
  title  = {{PreFeR}: Preservation-aware Feature Refinement for Partially Relevant Video Retrieval},
  author = {Qihao Lv and Mingyang Gao and Zhi Gao and Wei Wu and Xiaomeng Fan and Yuwei Wu and Yunde Jia},
  year   = {2026},
  note   = {Manuscript}
}
```
