"""
Route Resilience — Interactive Dashboard (Module 6b)
=====================================================
Streamlit + Folium multi-tab dashboard for visualising
road-extraction results, criticality analysis, and stress tests.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
import random
from pathlib import Path

import numpy as np
import networkx as nx
import streamlit as st
import folium
import branca.colormap as cm
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from streamlit_folium import st_folium

# ---------------------------------------------------------------------------
# Resolve project root so sibling-module imports work when running with
#   streamlit run dashboard/app.py
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config  # noqa: E402  (after sys.path fix)
from dashboard.metrics import (  # noqa: E402
    compute_iou, compute_dice, compute_connectivity_ratio,
    compute_topological_accuracy, compute_avg_path_length_error,
    compute_all_metrics, format_metrics_report,
)

# ---------------------------------------------------------------------------
# Optional imports — graceful fallback so the dashboard never crashes
# ---------------------------------------------------------------------------
try:
    from graph_analysis.centrality import compute_betweenness_centrality
except ImportError:
    compute_betweenness_centrality = None

try:
    from graph_analysis.gatekeeper_detection import detect_gatekeepers
except ImportError:
    detect_gatekeepers = None

try:
    from stress_test.simulate_failure import simulate_node_failure, simulate_edge_failure
except ImportError:
    simulate_node_failure = None
    simulate_edge_failure = None

try:
    from stress_test.scenario_presets import SCENARIO_PRESETS
except ImportError:
    SCENARIO_PRESETS = None


# ╔══════════════════════════════════════════════════════════════╗
# ║                   SYNTHETIC / DEMO DATA                      ║
# ╚══════════════════════════════════════════════════════════════╝

def _generate_demo_graph(
    n_rows: int = 10,
    n_cols: int = 10,
    seed: int = 42,
) -> nx.Graph:
    """Create a geo-referenced grid graph centred on Bengaluru AOI.

    Each node gets a ``pos`` attribute ``(lon, lat)`` and edges receive
    a ``length`` weight.  A few random edges are removed to make the
    topology realistic.
    """
    rng = random.Random(seed)
    lat_min, lat_max = config.AOI["south"], config.AOI["north"]
    lon_min, lon_max = config.AOI["west"], config.AOI["east"]

    G = nx.grid_2d_graph(n_rows, n_cols)

    mapping: dict = {}
    node_id = 0
    for r in range(n_rows):
        for c in range(n_cols):
            lat = lat_min + (lat_max - lat_min) * r / (n_rows - 1)
            lon = lon_min + (lon_max - lon_min) * c / (n_cols - 1)
            mapping[(r, c)] = node_id
            node_id += 1
    G = nx.relabel_nodes(G, mapping)

    # Assign geographic positions
    node_id = 0
    for r in range(n_rows):
        for c in range(n_cols):
            lat = lat_min + (lat_max - lat_min) * r / (n_rows - 1)
            lon = lon_min + (lon_max - lon_min) * c / (n_cols - 1)
            G.nodes[node_id]["pos"] = (lon, lat)
            G.nodes[node_id]["lat"] = lat
            G.nodes[node_id]["lon"] = lon
            node_id += 1

    # Edge lengths (Euclidean approximation)
    for u, v in G.edges():
        pos_u = G.nodes[u]["pos"]
        pos_v = G.nodes[v]["pos"]
        dist = ((pos_u[0] - pos_v[0]) ** 2 + (pos_u[1] - pos_v[1]) ** 2) ** 0.5
        G.edges[u, v]["length"] = dist

    # Remove ~10% of edges randomly for realism
    edges = list(G.edges())
    n_remove = max(1, len(edges) // 10)
    for e in rng.sample(edges, n_remove):
        G.remove_edge(*e)

    # Ensure the graph stays connected by keeping only the largest component
    if not nx.is_connected(G):
        largest = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest).copy()

    return G


def _generate_demo_mask(h: int = 256, w: int = 256, seed: int = 42) -> np.ndarray:
    """Create a synthetic binary road mask with road-like lines."""
    rng = np.random.RandomState(seed)
    mask = np.zeros((h, w), dtype=np.uint8)
    # Horizontal roads
    for y in range(20, h, 40):
        thickness = rng.randint(2, 5)
        mask[max(0, y - thickness):y + thickness, :] = 1
    # Vertical roads
    for x in range(20, w, 50):
        thickness = rng.randint(2, 4)
        mask[:, max(0, x - thickness):x + thickness] = 1
    # Add some noise for "raw" vs "healed" difference
    return mask


def _generate_demo_centrality(G: nx.Graph) -> dict:
    """Compute or mock betweenness centrality for every node."""
    if compute_betweenness_centrality is not None:
        try:
            return compute_betweenness_centrality(G)
        except Exception:
            pass
    return nx.betweenness_centrality(G)


def _get_default_scenario_presets() -> dict:
    """Built-in disaster scenarios when stress_test module is unavailable."""
    return {
        "🌊 Monsoon Flood — Silk Board Junction": {
            "description": "Severe waterlogging cuts off Silk Board Junction and surrounding nodes.",
            "remove_nodes": [42, 43, 52, 53],
            "landmark": config.LANDMARKS.get("silk_board_junction", {}),
        },
        "🌉 Bridge Collapse — KR Puram": {
            "description": "KR Puram Railway Bridge collapse severs east-west corridor.",
            "remove_nodes": [67, 68, 77, 78],
            "landmark": config.LANDMARKS.get("kr_puram_bridge", {}),
        },
        "🚧 Landslide — Hebbal Flyover": {
            "description": "Debris blocks the Hebbal Flyover interchange.",
            "remove_nodes": [7, 8, 17, 18],
            "landmark": config.LANDMARKS.get("hebbal_flyover", {}),
        },
        "💥 Multi-Point Failure — ORR Cascade": {
            "description": "Simultaneous failures at ORR-Sarjapur, Yeshwanthpur, and Silk Board.",
            "remove_nodes": [42, 43, 10, 11, 52, 53, 20, 21],
            "landmark": config.LANDMARKS.get("outer_ring_road_junction", {}),
        },
    }


def _first_existing_path(paths: list[Path]) -> Path | None:
    """Return first existing path from a preference-ordered list."""
    for p in paths:
        if p.exists():
            return p
    return None


def _load_binary_mask(mask_path: Path) -> np.ndarray:
    """Load a road mask from .npy or image formats and return binary uint8 array."""
    suffix = mask_path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(str(mask_path))
    elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        arr = np.array(Image.open(mask_path).convert("L"))
    else:
        raise ValueError(f"Unsupported mask format: {suffix}")

    if arr.ndim == 3:
        arr = arr[..., 0]

    return (arr > 0).astype(np.uint8)


# ╔══════════════════════════════════════════════════════════════╗
# ║                     PAGE CONFIGURATION                       ║
# ╚══════════════════════════════════════════════════════════════╝

st.set_page_config(
    page_title=config.STREAMLIT_PAGE_TITLE,
    page_icon=config.STREAMLIT_PAGE_ICON,
    layout=config.STREAMLIT_LAYOUT,
)

# Custom CSS for polished look
st.markdown("""
<style>
    /* Main header gradient */
    .main-header {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 1.8rem;
        margin: 0;
        font-weight: 700;
    }
    .main-header p {
        color: #b0d4f1;
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
    }

    /* Metric card styling */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }
    div[data-testid="stMetric"] label {
        color: #7ec8e3 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 700;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
        font-weight: 600;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2027 0%, #203a43 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown {
        color: #b0d4f1;
    }

    /* Demo mode banner */
    .demo-banner {
        background: linear-gradient(90deg, #ff9a56, #ff6b6b);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        text-align: center;
        font-weight: 600;
        margin-bottom: 1rem;
    }

    /* Info cards */
    .info-card {
        background: #1a1a2e;
        border-left: 4px solid #e94560;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════════╗
# ║                        SIDEBAR                               ║
# ╚══════════════════════════════════════════════════════════════╝

with st.sidebar:
    st.markdown("## 🛰️ Route Resilience")
    st.markdown("**ISRO BAH 2026**")
    st.markdown("---")

    demo_mode = st.toggle("🔬 Demo Mode", value=True, help="Use synthetic data when real data is unavailable")

    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown(
        "This dashboard visualises road-network criticality analysis "
        "for **Bengaluru, India**. It combines satellite-image segmentation "
        "with graph-theoretic analysis to identify vulnerable road segments."
    )
    st.markdown("---")
    st.markdown("### 📊 Data Sources")
    st.markdown("""
    - **Satellite**: Sentinel-2 L2A (10m)
    - **Road Labels**: DeepGlobe + OSM
    - **Graph**: OSMnx road network
    - **AOI**: Bengaluru (12.90°N–13.05°N)
    """)
    st.markdown("---")
    st.markdown("### 🧭 Navigation")
    st.markdown("""
    1. 🗺️ Raw vs. Healed Mask
    2. 🔥 Criticality Heatmap
    3. ⚡ Stress Test Simulator
    4. 📈 Metrics Report
    """)
    st.markdown("---")
    st.caption("Route Resilience v1.0 · Dashboard")


# ╔══════════════════════════════════════════════════════════════╗
# ║                    SESSION STATE INIT                        ║
# ╚══════════════════════════════════════════════════════════════╝

if "demo_graph" not in st.session_state:
    st.session_state.demo_graph = _generate_demo_graph()

if "centrality" not in st.session_state:
    st.session_state.centrality = _generate_demo_centrality(st.session_state.demo_graph)

if "demo_raw_mask" not in st.session_state:
    st.session_state.demo_raw_mask = _generate_demo_mask(seed=42)

if "demo_healed_mask" not in st.session_state:
    # "Healed" mask = raw mask with small gaps filled (simulated)
    healed = _generate_demo_mask(seed=42).copy()
    from scipy.ndimage import binary_dilation, binary_closing
    healed = binary_closing(healed, iterations=2).astype(np.uint8)
    st.session_state.demo_healed_mask = healed


# ╔══════════════════════════════════════════════════════════════╗
# ║                       MAIN HEADER                            ║
# ╚══════════════════════════════════════════════════════════════╝

st.markdown("""
<div class="main-header">
    <h1>🛰️ Route Resilience — Urban Mobility Criticality Dashboard</h1>
    <p>Occlusion-Robust Road Extraction & Graph-Theoretic Network Analysis · Bengaluru, India</p>
</div>
""", unsafe_allow_html=True)

if demo_mode:
    st.markdown("""
    <div class="demo-banner">
        🔬 DEMO MODE — Showing synthetic data for demonstration. Toggle off in sidebar when real data is available.
    </div>
    """, unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════════╗
# ║                          TABS                                ║
# ╚══════════════════════════════════════════════════════════════╝

tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Raw vs. Healed Mask",
    "🔥 Criticality Heatmap",
    "⚡ Stress Test Simulator",
    "📈 Metrics Report",
])


# ============================================================
# TAB 1 — Raw vs. Healed Mask
# ============================================================
with tab1:
    st.markdown("### 🗺️ Satellite View with Road-Mask Overlay")
    st.markdown(
        "Compare the raw segmentation output (noisy, with gaps) against "
        "the healed mask (cleaned, topologically connected)."
    )

    if demo_mode:
        col_raw, col_healed = st.columns(2)

        with col_raw:
            st.markdown("#### Raw Segmentation Output")
            raw_mask = st.session_state.demo_raw_mask

            # Create Folium map with ESRI imagery
            m_raw = folium.Map(
                location=[config.AOI["center_lat"], config.AOI["center_lon"]],
                zoom_start=config.MAP_ZOOM_START,
                tiles=config.ESRI_TILES,
                attr="Esri World Imagery",
            )

            # Overlay the mask as a semi-transparent image
            bounds = [
                [config.AOI["south"], config.AOI["west"]],
                [config.AOI["north"], config.AOI["east"]],
            ]

            # Create a coloured overlay from the mask
            overlay_raw = np.zeros((*raw_mask.shape, 4), dtype=np.uint8)
            overlay_raw[raw_mask == 1] = [255, 80, 80, 160]  # red roads

            from PIL import Image
            import io, base64
            img_raw = Image.fromarray(overlay_raw, "RGBA")
            buf = io.BytesIO()
            img_raw.save(buf, format="PNG")
            img_b64 = base64.b64encode(buf.getvalue()).decode()
            img_url = f"data:image/png;base64,{img_b64}"

            folium.raster_layers.ImageOverlay(
                image=img_url,
                bounds=bounds,
                opacity=0.6,
                name="Raw Mask",
            ).add_to(m_raw)
            folium.LayerControl().add_to(m_raw)
            st_folium(m_raw, height=450, use_container_width=True, key="map_raw")

            st.caption("⚠️ Demo data — synthetic road mask on satellite basemap")

        with col_healed:
            st.markdown("#### Healed (Post-Processing) Mask")
            healed_mask = st.session_state.demo_healed_mask

            m_healed = folium.Map(
                location=[config.AOI["center_lat"], config.AOI["center_lon"]],
                zoom_start=config.MAP_ZOOM_START,
                tiles=config.ESRI_TILES,
                attr="Esri World Imagery",
            )

            overlay_healed = np.zeros((*healed_mask.shape, 4), dtype=np.uint8)
            overlay_healed[healed_mask == 1] = [80, 200, 120, 160]  # green roads

            img_healed = Image.fromarray(overlay_healed, "RGBA")
            buf2 = io.BytesIO()
            img_healed.save(buf2, format="PNG")
            img_b64_h = base64.b64encode(buf2.getvalue()).decode()
            img_url_h = f"data:image/png;base64,{img_b64_h}"

            folium.raster_layers.ImageOverlay(
                image=img_url_h,
                bounds=bounds,
                opacity=0.6,
                name="Healed Mask",
            ).add_to(m_healed)
            folium.LayerControl().add_to(m_healed)
            st_folium(m_healed, height=450, use_container_width=True, key="map_healed")

            st.caption("✅ Demo data — healed mask (gaps filled, noise removed)")

        # Metrics comparison
        st.markdown("---")
        st.markdown("#### 📊 Mask Comparison Metrics")
        iou_val = compute_iou(raw_mask, healed_mask)
        dice_val = compute_dice(raw_mask, healed_mask)
        raw_pixels = int(raw_mask.sum())
        healed_pixels = int(healed_mask.sum())

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("IoU (Raw↔Healed)", f"{iou_val:.4f}")
        mc2.metric("Dice (Raw↔Healed)", f"{dice_val:.4f}")
        mc3.metric("Road Pixels (Raw)", f"{raw_pixels:,}")
        mc4.metric("Road Pixels (Healed)", f"{healed_pixels:,}", delta=f"+{healed_pixels - raw_pixels:,}")

    else:
        # Try to load real data
        pred_candidates = [
            config.PREDICTIONS_DIR / "pred_mask.npy",
            config.PREDICTIONS_DIR / "pred_mask.tif",
            config.PREDICTIONS_DIR / "pred_mask.tiff",
            config.PREDICTIONS_DIR / "pred_mask.png",
        ]
        healed_candidates = [
            config.PREDICTIONS_DIR / "healed_mask.npy",
            config.PREDICTIONS_DIR / "healed_mask.tif",
            config.PREDICTIONS_DIR / "healed_mask.tiff",
            config.PREDICTIONS_DIR / "healed_mask.png",
        ]

        pred_mask_path = _first_existing_path(pred_candidates)
        healed_mask_path = _first_existing_path(healed_candidates)

        if pred_mask_path is not None and healed_mask_path is not None:
            st.info("Loading real prediction data...")
            try:
                raw_mask = _load_binary_mask(pred_mask_path)
                healed_mask = _load_binary_mask(healed_mask_path)
                st.success(
                    f"Data loaded successfully from {pred_mask_path.name} and {healed_mask_path.name}."
                )
            except Exception as exc:
                st.error(f"Failed loading real data: {exc}")
        else:
            st.warning(
                "Real data not found in data/predictions. Expected one of: "
                "pred_mask.(npy|tif|tiff|png) and healed_mask.(npy|tif|tiff|png). "
                "Enable Demo Mode in the sidebar to see synthetic data, or run segmentation + healing first."
            )


# ============================================================
# TAB 2 — Criticality Heatmap
# ============================================================
with tab2:
    st.markdown("### 🔥 Road Network Criticality Heatmap")
    st.markdown(
        "Edges and nodes are color-coded by **betweenness centrality** — "
        "higher values indicate more critical road segments. "
        "⭐ **Gatekeeper nodes** are potential single points of failure."
    )

    G = st.session_state.demo_graph
    cent = st.session_state.centrality

    if not cent:
        st.warning("No centrality data available.")
    else:
        cent_values = list(cent.values())
        cent_min = min(cent_values) if cent_values else 0
        cent_max = max(cent_values) if cent_values else 1

        # Identify gatekeeper nodes (top percentile)
        threshold = np.percentile(cent_values, config.GATEKEEPER_PERCENTILE)
        gatekeeper_nodes = [n for n, c in cent.items() if c >= threshold]

        # Build Folium map
        m_crit = folium.Map(
            location=[config.AOI["center_lat"], config.AOI["center_lon"]],
            zoom_start=config.MAP_ZOOM_START,
            tiles=config.ESRI_TILES,
            attr="Esri World Imagery",
        )

        # Colormap
        colormap = cm.LinearColormap(
            ["#2ecc71", "#f39c12", "#e74c3c", "#8e44ad"],
            vmin=cent_min, vmax=cent_max,
            caption="Betweenness Centrality",
        )
        colormap.add_to(m_crit)

        # Draw edges
        edge_group = folium.FeatureGroup(name="Road Edges")
        for u, v in G.edges():
            pos_u = G.nodes[u].get("pos", (0, 0))
            pos_v = G.nodes[v].get("pos", (0, 0))
            # Edge criticality = average of endpoint centralities
            edge_cent = (cent.get(u, 0) + cent.get(v, 0)) / 2
            color = colormap(edge_cent)
            folium.PolyLine(
                locations=[(pos_u[1], pos_u[0]), (pos_v[1], pos_v[0])],
                color=color,
                weight=3,
                opacity=0.8,
                tooltip=f"Edge {u}↔{v} | Centrality: {edge_cent:.4f}",
            ).add_to(edge_group)
        edge_group.add_to(m_crit)

        # Draw all nodes (small circles)
        node_group = folium.FeatureGroup(name="Network Nodes")
        for n in G.nodes():
            pos = G.nodes[n].get("pos", (0, 0))
            c = cent.get(n, 0)
            color = colormap(c)
            folium.CircleMarker(
                location=[pos[1], pos[0]],
                radius=4,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.8,
                tooltip=f"Node {n} | BC: {c:.4f}",
            ).add_to(node_group)
        node_group.add_to(m_crit)

        # Gatekeeper markers (stars)
        gk_group = folium.FeatureGroup(name="⭐ Gatekeeper Nodes")
        for n in gatekeeper_nodes:
            pos = G.nodes[n].get("pos", (0, 0))
            c = cent.get(n, 0)
            folium.Marker(
                location=[pos[1], pos[0]],
                icon=folium.Icon(color="red", icon="star", prefix="fa"),
                tooltip=f"⭐ GATEKEEPER Node {n} | BC: {c:.4f}",
                popup=f"<b>Gatekeeper Node {n}</b><br>Centrality: {c:.4f}<br>Degree: {G.degree(n)}",
            ).add_to(gk_group)
        gk_group.add_to(m_crit)

        folium.LayerControl().add_to(m_crit)
        st_folium(m_crit, height=550, use_container_width=True, key="map_crit")

        # Summary metrics
        st.markdown("---")
        st.markdown("#### 📋 Criticality Summary")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Nodes", len(G.nodes()))
        s2.metric("Total Edges", len(G.edges()))
        s3.metric("Gatekeeper Nodes", len(gatekeeper_nodes))
        s4.metric("Max Centrality", f"{cent_max:.4f}")

        # Show top gatekeepers table
        if gatekeeper_nodes:
            st.markdown("#### ⭐ Top Gatekeeper Nodes")
            gk_data = []
            for n in sorted(gatekeeper_nodes, key=lambda x: cent.get(x, 0), reverse=True):
                pos = G.nodes[n].get("pos", (0, 0))
                gk_data.append({
                    "Node": n,
                    "Centrality": round(cent.get(n, 0), 4),
                    "Degree": G.degree(n),
                    "Latitude": round(pos[1], 4),
                    "Longitude": round(pos[0], 4),
                })
            st.dataframe(pd.DataFrame(gk_data), use_container_width=True, hide_index=True)


# ============================================================
# TAB 3 — Stress Test Simulator
# ============================================================
with tab3:
    st.markdown("### ⚡ Network Stress Test Simulator")
    st.markdown(
        "Simulate disaster scenarios by removing nodes from the road network "
        "and observe the impact on connectivity and reachability."
    )

    G_original = st.session_state.demo_graph
    cent = st.session_state.centrality

    # Load scenario presets
    scenarios = SCENARIO_PRESETS if SCENARIO_PRESETS else _get_default_scenario_presets()

    col_ctrl, col_info = st.columns([1, 2])

    with col_ctrl:
        st.markdown("#### 🎯 Select Scenario")
        scenario_name = st.selectbox(
            "Disaster Scenario",
            list(scenarios.keys()),
            index=0,
            label_visibility="collapsed",
        )
        scenario = scenarios[scenario_name]
        st.markdown(f"**Description:** {scenario.get('description', 'N/A')}")

        if scenario.get("landmark"):
            lm = scenario["landmark"]
            st.markdown(f"📍 **Location:** {lm.get('name', 'Unknown')} ({lm.get('lat', '?')}°N, {lm.get('lon', '?')}°E)")

        run_btn = st.button("🚀 Run Simulation", type="primary", use_container_width=True)

    with col_info:
        st.markdown("#### 🖱️ Custom Node Removal")
        st.markdown("Click on the map below to select a node for removal:")

        # Small map for clicking
        m_click = folium.Map(
            location=[config.AOI["center_lat"], config.AOI["center_lon"]],
            zoom_start=config.MAP_ZOOM_START,
            tiles=config.ESRI_TILES,
            attr="Esri World Imagery",
        )
        for n in G_original.nodes():
            pos = G_original.nodes[n].get("pos", (0, 0))
            folium.CircleMarker(
                location=[pos[1], pos[0]], radius=4,
                color="#3498db", fill=True, fill_opacity=0.7,
                tooltip=f"Node {n}",
            ).add_to(m_click)

        click_result = st_folium(m_click, height=300, use_container_width=True, key="click_map")

        custom_node = None
        if click_result and click_result.get("last_clicked"):
            clicked = click_result["last_clicked"]
            click_lat, click_lon = clicked["lat"], clicked["lng"]
            # Find nearest node
            min_dist = float("inf")
            for n in G_original.nodes():
                pos = G_original.nodes[n].get("pos", (0, 0))
                dist = (pos[1] - click_lat) ** 2 + (pos[0] - click_lon) ** 2
                if dist < min_dist:
                    min_dist = dist
                    custom_node = n
            if custom_node is not None:
                st.info(f"Selected Node **{custom_node}** (nearest to click)")

    # Run simulation
    if run_btn or custom_node is not None:
        st.markdown("---")
        st.markdown("#### 📊 Simulation Results")

        # Determine which nodes to remove
        if custom_node is not None and not run_btn:
            remove_nodes = [custom_node]
            sim_name = f"Custom: Remove Node {custom_node}"
        else:
            remove_nodes = scenario.get("remove_nodes", [])
            sim_name = scenario_name

        # Filter to nodes that actually exist in the graph
        remove_nodes = [n for n in remove_nodes if n in G_original.nodes()]

        if not remove_nodes:
            st.warning("No valid nodes to remove from the current graph.")
        else:
            # Before metrics
            cr_before = compute_connectivity_ratio(G_original)
            cc_before = nx.number_connected_components(G_original)
            try:
                apl_before = nx.average_shortest_path_length(G_original)
            except nx.NetworkXError:
                # Not connected — compute for largest CC
                largest_cc = max(nx.connected_components(G_original), key=len)
                sub = G_original.subgraph(largest_cc)
                apl_before = nx.average_shortest_path_length(sub)

            # Apply failure
            G_failed = G_original.copy()
            G_failed.remove_nodes_from(remove_nodes)

            # After metrics
            cr_after = compute_connectivity_ratio(G_failed)
            cc_after = nx.number_connected_components(G_failed)
            if len(G_failed) > 0:
                try:
                    apl_after = nx.average_shortest_path_length(G_failed)
                except nx.NetworkXError:
                    largest_cc_f = max(nx.connected_components(G_failed), key=len)
                    sub_f = G_failed.subgraph(largest_cc_f)
                    apl_after = nx.average_shortest_path_length(sub_f) if len(sub_f) > 1 else 0
            else:
                apl_after = float("inf")

            # Hospital reachability
            hospital_ref = config.REFERENCE_HUB
            # Find node nearest to hospital
            hospital_node = None
            min_dist = float("inf")
            for n in G_original.nodes():
                pos = G_original.nodes[n].get("pos", (0, 0))
                dist = (pos[1] - hospital_ref["lat"]) ** 2 + (pos[0] - hospital_ref["lon"]) ** 2
                if dist < min_dist:
                    min_dist = dist
                    hospital_node = n

            unreachable_before = 0
            unreachable_after = 0
            if hospital_node is not None and hospital_node in G_original.nodes():
                reachable_before = nx.node_connected_component(G_original, hospital_node)
                unreachable_before = len(G_original) - len(reachable_before)

            if hospital_node is not None and hospital_node in G_failed.nodes():
                reachable_after = nx.node_connected_component(G_failed, hospital_node)
                unreachable_after = len(G_failed) - len(reachable_after)
            elif hospital_node is not None:
                unreachable_after = len(G_failed)  # hospital node was removed

            # Display results
            st.markdown(f"**Scenario:** {sim_name}")
            st.markdown(f"**Nodes Removed:** {remove_nodes}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Connectivity Ratio",
                f"{cr_after:.4f}",
                delta=f"{cr_after - cr_before:+.4f}",
                delta_color="inverse",
            )
            m2.metric(
                "Connected Components",
                cc_after,
                delta=f"{cc_after - cc_before:+d}",
                delta_color="inverse",
            )
            m3.metric(
                "Avg Path Length",
                f"{apl_after:.2f}",
                delta=f"{apl_after - apl_before:+.2f}",
                delta_color="inverse",
            )
            m4.metric(
                "Unreachable from Hospital",
                unreachable_after,
                delta=f"{unreachable_after - unreachable_before:+d}",
                delta_color="inverse",
            )

            # Before / After maps
            st.markdown("---")
            st.markdown("#### 🗺️ Before vs. After Network")
            map_b, map_a = st.columns(2)

            with map_b:
                st.markdown("**Before Failure**")
                m_before = folium.Map(
                    location=[config.AOI["center_lat"], config.AOI["center_lon"]],
                    zoom_start=config.MAP_ZOOM_START + 1,
                    tiles=config.ESRI_TILES,
                    attr="Esri",
                )
                for u, v in G_original.edges():
                    pu = G_original.nodes[u].get("pos", (0, 0))
                    pv = G_original.nodes[v].get("pos", (0, 0))
                    folium.PolyLine(
                        [(pu[1], pu[0]), (pv[1], pv[0])],
                        color="#2ecc71", weight=2, opacity=0.8,
                    ).add_to(m_before)
                # Highlight nodes to be removed
                for n in remove_nodes:
                    if n in G_original.nodes():
                        pos = G_original.nodes[n].get("pos", (0, 0))
                        folium.CircleMarker(
                            [pos[1], pos[0]], radius=8,
                            color="red", fill=True, fill_color="red",
                            tooltip=f"Node {n} — WILL BE REMOVED",
                        ).add_to(m_before)
                st_folium(m_before, height=400, use_container_width=True, key="map_before")

            with map_a:
                st.markdown("**After Failure**")
                m_after = folium.Map(
                    location=[config.AOI["center_lat"], config.AOI["center_lon"]],
                    zoom_start=config.MAP_ZOOM_START + 1,
                    tiles=config.ESRI_TILES,
                    attr="Esri",
                )
                for u, v in G_failed.edges():
                    pu = G_failed.nodes[u].get("pos", (0, 0))
                    pv = G_failed.nodes[v].get("pos", (0, 0))
                    folium.PolyLine(
                        [(pu[1], pu[0]), (pv[1], pv[0])],
                        color="#e74c3c", weight=2, opacity=0.8,
                    ).add_to(m_after)
                # Show disconnected components in different colors
                component_colors = ["#3498db", "#9b59b6", "#f39c12", "#1abc9c", "#e67e22"]
                for i, comp in enumerate(nx.connected_components(G_failed)):
                    color = component_colors[i % len(component_colors)]
                    for n in comp:
                        pos = G_failed.nodes[n].get("pos", (0, 0))
                        folium.CircleMarker(
                            [pos[1], pos[0]], radius=4,
                            color=color, fill=True, fill_color=color,
                            tooltip=f"Node {n} — Component {i + 1}",
                        ).add_to(m_after)
                st_folium(m_after, height=400, use_container_width=True, key="map_after")


# ============================================================
# TAB 4 — Metrics Report
# ============================================================
with tab4:
    st.markdown("### 📈 Evaluation Metrics Report")

    if demo_mode:
        st.markdown("""
        <div class="demo-banner">
            🔬 Demo metrics — these are computed on synthetic data for demonstration purposes.
        </div>
        """, unsafe_allow_html=True)

        # Compute demo metrics
        raw_mask = st.session_state.demo_raw_mask
        healed_mask = st.session_state.demo_healed_mask
        G = st.session_state.demo_graph

        # Create a slightly perturbed graph as "ground truth"
        G_gt = G.copy()
        # Add a few extra edges to simulate GT differences
        nodes = list(G_gt.nodes())
        rng = random.Random(123)
        for _ in range(5):
            u, v = rng.sample(nodes, 2)
            if not G_gt.has_edge(u, v):
                G_gt.add_edge(u, v)

        metrics = compute_all_metrics(raw_mask, healed_mask, G, G_gt)

        # Display as metric cards
        st.markdown("#### 🎯 Pixel-Level Metrics")
        p1, p2 = st.columns(2)
        p1.metric("IoU (Intersection over Union)", f"{metrics['iou']:.4f}")
        p2.metric("Dice / F1 Score", f"{metrics['dice']:.4f}")

        st.markdown("#### 🔗 Graph-Level Metrics")
        g1, g2, g3 = st.columns(3)
        g1.metric("Connectivity (Pred)", f"{metrics['connectivity_ratio_pred']:.4f}")
        g2.metric("Connectivity (GT)", f"{metrics['connectivity_ratio_gt']:.4f}")
        g3.metric("Avg Path Error", f"{metrics['avg_path_length_error']:.4f}")

        st.markdown("#### 🏗️ Topological Metrics")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Degree-Dist Similarity", f"{metrics['topo_degree_distribution_similarity']:.4f}")
        t2.metric("Junction Precision", f"{metrics['topo_junction_precision']:.4f}")
        t3.metric("Junction Recall", f"{metrics['topo_junction_recall']:.4f}")
        t4.metric("Junction F1", f"{metrics['topo_junction_f1']:.4f}")

        # Bar chart comparison
        st.markdown("---")
        st.markdown("#### 📊 Visual Comparison")

        chart_data = {
            "Metric": ["IoU", "Dice", "Conn. Pred", "Conn. GT", "Deg-Dist Sim", "Junc. F1"],
            "Score": [
                metrics["iou"], metrics["dice"],
                metrics["connectivity_ratio_pred"], metrics["connectivity_ratio_gt"],
                metrics["topo_degree_distribution_similarity"], metrics["topo_junction_f1"],
            ],
        }
        df_chart = pd.DataFrame(chart_data)

        fig, ax = plt.subplots(figsize=(10, 4))
        colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6", "#1abc9c"]
        bars = ax.barh(df_chart["Metric"], df_chart["Score"], color=colors, edgecolor="white", linewidth=0.5)
        ax.set_xlim(0, 1.1)
        ax.set_xlabel("Score", fontweight="bold")
        ax.set_title("Evaluation Metrics Overview", fontweight="bold", fontsize=14)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Value labels on bars
        for bar, val in zip(bars, df_chart["Score"]):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontweight="bold")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Markdown report
        st.markdown("---")
        st.markdown("#### 📝 Full Report")
        report = format_metrics_report(metrics)
        st.markdown(report)

        # Interpretation
        st.markdown("---")
        st.markdown("#### 💡 Interpretation")
        st.markdown("""
        <div class="info-card">
        <b>Summary:</b> The metrics above are computed on <em>synthetic demo data</em>.
        In a real evaluation:
        <ul>
            <li><b>IoU > 0.6</b> and <b>Dice > 0.7</b> indicate good road segmentation</li>
            <li><b>Connectivity Ratio = 1.0</b> means the road graph is fully connected</li>
            <li><b>Degree-Distribution Similarity</b> close to 1.0 shows matching topology</li>
            <li><b>Junction F1</b> measures accuracy at road intersections</li>
            <li><b>Avg Path-Length Error</b> close to 0 means routing distances are preserved</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    else:
        # Try to load real test results
        results_path = config.PREDICTIONS_DIR / "eval_metrics.npy"
        if results_path.exists():
            metrics = np.load(str(results_path), allow_pickle=True).item()
            report = format_metrics_report(metrics)
            st.markdown(report)
        else:
            st.warning(
                f"No evaluation results found at `{results_path}`. "
                "Enable **Demo Mode** or run the evaluation pipeline first."
            )


# ╔══════════════════════════════════════════════════════════════╗
# ║                        FOOTER                                ║
# ╚══════════════════════════════════════════════════════════════╝

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #7f8c8d; padding: 1rem;'>"
    "🛰️ <b>Route Resilience</b> · ISRO BAH 2026 · "
    "Occlusion-Robust Road Extraction & Graph-Theoretic Criticality Analysis"
    "</div>",
    unsafe_allow_html=True,
)
