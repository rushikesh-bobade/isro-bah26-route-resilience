# Route Resilience: Occlusion-Robust Road Extraction & Graph-Theoretic Criticality Analysis

**Bharatiya Antariksh Hackathon 2026 (ISRO) — Problem Statement 4**

## Overview
This project solves the "spectral blindness" problem in urban satellite imagery (Bengaluru). It features a two-part pipeline:
1. **Vertical A (Computer Vision):** A context-aware Deep Learning model (U-Net/SegFormer) trained to "see through" occlusions like tree canopies, building shadows, and clouds to extract continuous road networks.
2. **Vertical B (Graph Theory):** Mathematical graph-healing logic to close topological gaps, followed by centrality analysis and simulated stress-tests of the road network to identify urban bottlenecks (gatekeepers).

## Architecture
```
[Satellite Imagery] -> (Data Pipeline) -> [Occlusion-Augmented Tiles]
                                                  |
                                                  v
                                      [U-Net / SegFormer Model]
                                                  |
                                                  v
                                           [Binary Mask]
                                                  |
                                                  v
                          (Skeletonize & Graph-Heal: Dot Product Logic)
                                                  |
                                                  v
                                         [Connected Graph]
                                                  |
                                                  v
                          (Betweenness Centrality & Stress Test Sim)
                                                  |
                                                  v
                                   [Streamlit + Folium Dashboard]
```

## Data Sources & Substitutions
- **Primary Inference:** Sentinel-2 L2A (10m resolution) via Planetary Computer. *Note: Cartosat-3/ResourceSat are restricted, so Sentinel-2 is used for demonstration.*
- **Training Labels:** DeepGlobe Road Extraction Dataset + OSMnx (OpenStreetMap).

## Tech Stack
| Component | Technology |
|---|---|
| Deep Learning | PyTorch, `segmentation-models-pytorch`, Albumentations |
| Geospatial Data | `rasterio`, `geopandas`, `osmnx`, `pystac-client` |
| Graph Analysis | `networkx`, `sknw`, `scikit-image` |
| Dashboard | Streamlit, `streamlit-folium` |

## Setup & Run Instructions

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Execution Phases

**Phase 1: Data Pipeline**
```bash
python -m data_pipeline.download_imagery --date_range "2023-01-01/2023-12-31"
python -m data_pipeline.download_labels
python -m data_pipeline.tiling --images_dir data/raw/images --masks_dir data/raw/masks
```

**Phase 2: Segmentation Training & Inference**
```bash
python -m segmentation.train --data_dir data/tiles --epochs 50 --batch_size 8 --lr 1e-4 --model_type unet
python -m segmentation.infer --model_path data/models/unet_best.pth --input_image data/raw/bengaluru.tif --output_image data/predictions/bengaluru_mask.tif
```

**Phase 3: Graph Healing & Analysis**
```bash
python -m graph_healing.skeletonize --mask_path data/predictions/bengaluru_mask.tif
python -m graph_healing.mask_to_graph --skeleton_path data/graphs/skeleton.png
python -m graph_healing.vector_healing --graph_path data/graphs/raw_graph.graphml
python -m graph_analysis.centrality --graph_path data/graphs/healed_graph.graphml
python -m graph_analysis.gatekeeper_detection --graph_path data/graphs/healed_graph.graphml
```

**Phase 4: Dashboard**
```bash
streamlit run dashboard/app.py
```
*(Includes a Demo Mode that synthesizes data if no models/predictions are present)*

For dashboard usage details, real-data artifact requirements, and stress-test examples, see [`docs/DASHBOARD_GUIDE.md`](docs/DASHBOARD_GUIDE.md).

### Quick Real-Mode Prep (One Command)
To generate dashboard-ready real-data artifacts (`pred_mask` + `healed_mask`) in one run:
```bash
python -m segmentation.prepare_dashboard_data --model_path data/models/unet_best.pth --input_image data/raw/bengaluru.tif --model_type unet
```
Then launch dashboard and turn off Demo Mode:
```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Expected real-mode files are written under `data/predictions/`:
- `pred_mask.npy` and a viewable image such as `pred_mask.png` or `pred_mask.tif`
- `healed_mask.npy` and a viewable image such as `healed_mask.png`
- Optional: `eval_metrics.npy` for the dashboard metrics tab

### Stress-Test CLI Examples
Run a synthetic node-failure demo:
```bash
python -m stress_test.simulate_failure --demo
```

Run a named disaster scenario on a demo graph:
```bash
python -m stress_test.scenario_presets --demo --scenario "KR Puram"
```

Run all preset scenarios on a generated or saved graph:
```bash
python -m stress_test.scenario_presets --graph data/graphs/healed_graph.graphml
```

## Databricks Training
A standalone notebook script is provided at `notebooks/train_on_databricks.py` for cloud execution.

## Evaluation Metrics
| Metric | Description |
|---|---|
| IoU (Intersection over Union) | Pixel-level overlap of predicted vs actual road masks |
| Dice Coefficient / F1 Score | Harmonic mean of precision and recall for road pixels |
| Connectivity Ratio | Fraction of total graph nodes reachable within the largest component |
| Topological Accuracy | Comparison of junction precision/recall and degree distribution |
| Average Path Length Error | Mean absolute error of shortest paths between randomly sampled nodes |

## Known Limitations
- Sentinel-2's 10m resolution cannot resolve small service roads or dense residential lanes.
- Transformer models (SegFormer) require significant compute and are included as a stretch goal.
