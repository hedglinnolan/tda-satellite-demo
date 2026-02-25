# TDA for Satellite Imagery — Interactive Demo

Interactive Jupyter notebook implementing the pipeline from:

**"A Primer on Topological Data Analysis to Support Image Analysis Tasks in Environmental Science"**  
*Ver Hoef, Adams, King, Ebert-Uphoff — AIES / arXiv:2207.10552*

The demo uses **superlevelset persistent homology** on grayscale image patches (MODIS-style sugar vs. flower cloud patterns), then **persistence landscapes** for fixed-length vectors and **PCA + SVM** classification.

---

## Quick start

### 1. Clone the repo

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/tda-satellite-demo.git
cd tda-satellite-demo
```
(Replace `<YOUR_GITHUB_USERNAME>` with your GitHub username after you create the repo.)

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements_tda.txt
```

**Note:** [GUDHI](https://gudhi.inria.fr/) is required for persistent homology. If installation fails, see [GUDHI installation](https://gudhi.inria.fr/doc/latest/installation.html).

### 4. Run the notebook

```bash
jupyter notebook TDA_Pipeline_Interactive.ipynb
```

Or open the notebook in **Jupyter Lab** or **VS Code**. Run all cells in order (Section 1 → 2 → …).

---

## What the notebook does

1. **Setup** — Imports and project path.
2. **Data** — Loads MODIS-style patches (sugar vs. flower) from the [sugar-flower-fish-or-gravel](https://github.com/raspstephan/sugar-flower-fish-or-gravel) dataset (downloads example images if needed).
3. **Pipeline steps** — For sample images:
   - Superlevelset persistence (H₀ and H₁) via GUDHI cubical complex.
   - Persistence barcodes and landscapes.
   - Vectorization into 2000-d landscape vectors.
4. **Classification** — PCA to 3D + linear SVM; 3D plot with separating plane.

---

## Project layout

| Item | Description |
|------|-------------|
| `TDA_Pipeline_Interactive.ipynb` | Main demo notebook — run this. |
| `tda_satellite/` | Python package: persistence, landscapes, pipeline, classification, viz, data. |
| `requirements_tda.txt` | Dependencies (numpy, scipy, matplotlib, scikit-learn, gudhi, Pillow). |
| `modis_examples/` | Example images (Sugar, Flower, Fish, Gravel). Created on first run if missing. |

---

## Requirements

- **Python** 3.8 or higher  
- **pip** install from `requirements_tda.txt`  
- **Jupyter** (e.g. `pip install jupyter`)

---

## References

- Paper: [arXiv:2207.10552](https://arxiv.org/abs/2207.10552)  
- Dataset: [sugar-flower-fish-or-gravel](https://github.com/raspstephan/sugar-flower-fish-or-gravel)
