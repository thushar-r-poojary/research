# Dual-Image Super-Resolution & Agentic Blind Quality Assessment
### Multi-Frame Spectral and Transposed Cross-Attention Fusion Networks for Satellite Remote Sensing

[![PyTorch](https://img.shields.io/badge/PyTorch-2.8+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-000000.svg?style=flat&logo=flask)](https://flask.palletsprojects.com/)
[![Dataset](https://img.shields.io/badge/Dataset-ESA%20PROBA--V-003399.svg?style=flat)](https://kelvins.esa.int/proba-v-super-resolution/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end deep learning and autonomous evaluation framework for **Multi-Frame Satellite Image Super-Resolution**. Designed for real-world sub-pixel shifted satellite imagery (such as the European Space Agency's PROBA-V mission), featuring **Transposed Cross-Attention Fusion (TCAF)**, **Residual Channel Attention Blocks (RCAB)**, an interactive **Web UI**, and a **Rule-Based Multi-Agent Blind Image Quality Assessment (Agentic-BIQA)** system.

---

## 📌 Key Highlights

- **ADAT (Agentic Dual-Attention Transformer):** Fuses two co-registered, sub-pixel shifted low-resolution (LR) satellite captures into a high-resolution (HR) scene via channel-wise cross-attention.
- **AMST (Agentic Multi-Frame Spectral Transformer):** Reconstructs 9-frame temporal satellite sequences using residual fusion and PixelShuffle upsampling.
- **TCAF (Transposed Cross-Attention Fusion):** Implemented in [models/fusion.py](models/fusion.py). Computes cross-attention across channels rather than spatial coordinates ($\mathcal{O}(C^2)$ vs $\mathcal{O}(N^2)$), keeping spatial complexity linear.
- **Agentic-BIQA (Heuristic Prototype):** Rule-based reference-free evaluation prototype in [evaluation/agentic_eval.py](evaluation/agentic_eval.py) (Distortion Analyst, Quality Estimator, and Decision Summarizer). *Not yet validated against human raters or a trained BIQA baseline.*
- **Interactive Web Application:** Built with Flask, featuring drag-and-drop dual-feed upload, scene compatibility validation, dynamic split-slider comparison, and live heuristic evaluation reports.

---

## 🏗️ System Architecture

![System Architecture](system_architecture.png)

```
Dual-Image Pipeline (ADAT):
  LR1 ──[Shared RCAB Encoder]──> F1 ──┐
                                      ├──[Transposed Cross-Attention (TCAF)]──> Refine ──[PixelShuffle]──(+)──> HR Output
  LR2 ──[Shared RCAB Encoder]──> F2 ──┘                                                                   ▲
  LR1 ──────────────────────────────[Bicubic Upsample Anchor]─────────────────────────────────────────────┘
```

---

## 📊 Benchmark Results (Pending Re-Evaluation on Official ESA PROBA-V)

> **Status Notice:** Earlier draft benchmark numbers (37.40 dB, 37.77 dB, 96.5% agreement, and baseline rows) were placeholders without matching logs or scripts in this repository and have been removed. Reproducible results will be posted here after training and evaluating all models with [make_split.py](make_split.py) and [evaluate_probav.py](evaluate_probav.py) on the official **ESA PROBA-V** dataset.

| Method | Architecture Type | Input Configuration | cPSNR (dB) | Masked PSNR (dB) | Masked SSIM | Params |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Bicubic Interpolation | Baseline | Single Image | Pending | Pending | Pending | 0 |
| **ADAT** | **RCAB + TCAF** | **Dual-Image Attention** | Pending | Pending | Pending | 1,095,345 *(default 64/8)* / 41,031 *(current ckpt)* |
| **AMST** | **Deep Residual Fusion** | **9-Frame Sequence** | Pending | Pending | Pending | 305,865 *(default 64/4)* |

---

## 🖼️ Visual Results

*(Regenerate visual comparison grids once trained on the official ESA PROBA-V split.)*

---

## 🤖 Agentic Blind Quality Assessment (Rule-BIQA Heuristic Prototype)

In real orbital missions, ground-truth high-resolution images are unavailable. [evaluation/agentic_eval.py](evaluation/agentic_eval.py) provides a three-stage **heuristic prototype** (not a pretrained VLM and not yet validated against human raters):

1. **Distortion Analyst:** Checks global output tensor variance ($\sigma^2$) against heuristic bounds (`< 0.015` blur, `> 0.5` noise/artifact).
2. **Quality Estimator:** Computes variance-based heuristic proxies (`BRISQUE_Est`, `Estimated_PSNR`, `Estimated_SSIM`).
3. **Decision Summarizer:** Applies deterministic threshold checks (`Estimated_PSNR >= 37.0` and `Estimated_SSIM >= 0.95`) to emit `READY FOR DOWNSTREAM` vs `SUB-OPTIMAL`.

---

## 🚀 Quickstart & Usage

### 1. Installation

Clone the repository and install requirements:
```bash
git clone https://github.com/thushar-r-poojary/research.git
cd research
pip install -r requirements.txt
```

### 2. Run the Interactive Web UI

Launch the Flask web server:
```bash
python app.py
```
Open **`http://127.0.0.1:5050`** in your browser (or customize with `PORT=5000 python app.py`).
- Click **"Load Sample Images"** to load pre-registered satellite captures.
- Click **"Super-Resolve"** to run inference, view the split-slider before/after comparison, and inspect the Agentic Evaluation report.

### 3. Command-Line Inference

Run super-resolution and blind evaluation directly from the terminal:
```bash
python inference.py --lr1 sample_lr1.png --lr2 sample_lr2.png --output output_hr.png
```

### 4. Training on PROBA-V Dataset

Download or prepare the dataset using:
```bash
python download_probav.py
```

Train ADAT (Dual-Image) or AMST (9-frame):
```bash
# Train ADAT
python train.py --model adat --epochs 15 --batch_size 8

# Train AMST
python train.py --model amst --epochs 15 --batch_size 8
```

Fine-tune with MSE loss to maximize PSNR:
```bash
python finetune_psnr.py
```

### 5. Quantitative Evaluation (Fixed Split + Official cPSNR)

Create a fixed, seeded, disjoint train/val split (never evaluate on `train`):
```bash
python make_split.py --root_dir data/probav --band RED --val_ratio 0.15 --seed 42 --output splits/probav_red_split.json
```

Evaluate models and the Bicubic baseline on the exact same validation split (logs per-scene CSV + JSON summary with official shift/bias-compensated `cPSNR`, plain masked PSNR, and windowed masked SSIM):
```bash
python evaluate_probav.py --model bicubic --split_file splits/probav_red_split.json --subset val
python evaluate_probav.py --model adat --split_file splits/probav_red_split.json --subset val --weights weights/adat_best.pth
```

---

## 📂 Project Structure

```
.
├── models/
│   ├── adat.py              # ADAT: Shared RCAB Encoder + TCAF + PixelShuffle
│   ├── fusion.py            # Transposed Cross-Attention Fusion (TCAF)
│   ├── encoder.py           # Deep 16-block residual feature extractor
│   └── multi_image.py       # AMST: 9-frame temporal fusion network
├── evaluation/
│   ├── __init__.py
│   └── agentic_eval.py      # Multi-Agent Blind Quality Assessment System
├── weights/
│   ├── config.json          # Model hyperparameters
│   ├── adat_best.pth        # Best checkpoint for ADAT (3x scale)
│   ├── adat_latest.pth      # Latest training checkpoint
│   └── adat_best_2x.pth     # 2x scale checkpoint
├── templates/
│   └── index.html           # Modern dark-mode web application interface
├── app.py                   # Flask web server & prediction endpoints
├── dataset.py               # PROBA-V dataset loader with 16-bit normalization
├── download_probav.py       # Automated dataset fetcher and fallback tile generator
├── enhancer.py              # SatelliteEnhancer: Percentile stretch, CIELAB CLAHE, Unsharp mask
├── eval_all.py              # Comprehensive evaluation suite
├── eval_psnr.py             # PSNR & SSIM benchmarking script
├── finetune_psnr.py         # Fine-tuning script with pure MSE loss
├── inference.py             # Standalone CLI inference & evaluation runner
├── train.py                 # Training pipeline with Masked Progressive Loss
├── system_architecture.png  # Architectural diagram
├── benchmark.png            # Model benchmark chart
├── visual_results.png       # Visual quality comparison grid
└── requirements.txt         # Python dependencies
```

---

## 📜 Citation & Academic Reference

If you use this codebase or architecture in your research, please cite:
```bibtex
@article{poojary2026dualimagesr,
  title={Multi-Frame Spectral and Transposed Cross-Attention Fusion Networks for Satellite Image Super-Resolution with Rule-Based Expert Blind Quality Assessment},
  author={Poojary, Thushar R.},
  journal={Remote Sensing & Computational Vision Research},
  year={2026}
}
```

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
