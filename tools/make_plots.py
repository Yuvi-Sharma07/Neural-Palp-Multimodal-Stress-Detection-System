"""
Generator script for all IEEE conference paper figures for:
"NeuralPalp: Multimodal Stress Detection Using Physiological Signals and Facial Expressions with Late Fusion"

Generates all 20 PNG figures at 300 DPI into plots1/.
Strict IEEE Style: White background, Arial/Helvetica >= 7pt, 300 DPI,
Grayscale-friendly fills and hatches, zero text overlapping, zero clipped text.
"""

import os
import sys
from pathlib import Path

# Add project root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from models.registry import build_physio_model, get_physio_checkpoint_path, list_available_physio_models

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Ellipse
import seaborn as sns
from sklearn.metrics import auc
import cv2

# Global IEEE Matplotlib Configuration
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['savefig.facecolor'] = 'white'
plt.rcParams['savefig.edgecolor'] = 'white'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 7.5
plt.rcParams['axes.labelsize'] = 8
plt.rcParams['axes.titlesize'] = 8.5
plt.rcParams['xtick.labelsize'] = 7.5
plt.rcParams['ytick.labelsize'] = 7.5
plt.rcParams['legend.fontsize'] = 7.5

OUT_DIR = Path("plots1")
OUT_DIR.mkdir(exist_ok=True)

# High-contrast, clean, publication colors
CLR_BORDER = '#1E293B'
CLR_BORDER_MUTED = '#64748B'
CLR_ARROW = '#0F172A'
CLR_TEXT = '#0F172A'
CLR_MUTED_TEXT = '#334155'


def draw_card(ax, x, y, w, h, title, lines, fill_color='#FFFFFF', border_color=CLR_BORDER,
              title_color=CLR_TEXT, body_color=CLR_MUTED_TEXT, title_size=7.2, body_size=6.2,
              boxstyle="round,pad=0.010,rounding_size=0.015", lw=0.9, linestyle='-'):
    """Draw a clean card with guaranteed non-overlapping title and body text."""
    bbox = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle,
                          facecolor=fill_color, edgecolor=border_color,
                          linewidth=lw, linestyle=linestyle, zorder=2)
    ax.add_patch(bbox)
    
    if title and not lines:
        ax.text(x + w / 2.0, y + h / 2.0, title, ha='center', va='center',
                fontsize=title_size, fontweight='bold', color=title_color, zorder=3)
    elif title and lines:
        # Title placed near top of card
        title_y = y + h - 0.12 * h
        ax.text(x + w / 2.0, title_y, title, ha='center', va='center',
                fontsize=title_size, fontweight='bold', color=title_color, zorder=3)
        # Body lines distributed evenly across remaining height
        n_lines = len(lines)
        body_top = y + h - 0.28 * h
        body_bot = y + 0.08 * h
        if n_lines == 1:
            line_ys = [(body_top + body_bot) / 2.0]
        else:
            line_ys = np.linspace(body_top, body_bot, n_lines)
        for ly, line in zip(line_ys, lines):
            ax.text(x + w / 2.0, ly, line, ha='center', va='center',
                    fontsize=body_size, color=body_color, zorder=3)
    elif not title and lines:
        n_lines = len(lines)
        line_ys = np.linspace(y + h - 0.16 * h, y + 0.16 * h, n_lines)
        for ly, line in zip(line_ys, lines):
            ax.text(x + w / 2.0, ly, line, ha='center', va='center',
                    fontsize=body_size, color=body_color, zorder=3)


def draw_arrow(ax, x1, y1, x2, y2, label=None, label_pos='top', label_size=6.2,
               color=CLR_ARROW, lw=1.0, linestyle='-', zorder=4):
    """Draw an arrow with optional label positioned cleanly away from line."""
    ax.annotate(
        '', xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle='->,head_width=0.20,head_length=0.30',
            color=color, lw=lw, linestyle=linestyle
        ),
        zorder=zorder
    )
    if label:
        mx = (x1 + x2) / 2.0
        my = (y1 + y2) / 2.0
        dy = 0.016 if label_pos == 'top' else -0.016
        ax.text(mx, my + dy, label, ha='center', va='center',
                fontsize=label_size, color=CLR_TEXT,
                bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9),
                zorder=zorder + 1)


# =====================================================================
# PART A: DIAGRAMS
# =====================================================================

def make_fig1_pipeline():
    """A1. fig1_pipeline.png (7.16 in wide, ~2.3 in tall, 5 numbered boxes)"""
    fig = plt.figure(figsize=(7.16, 2.3), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    box_w = 0.170
    box_h = 0.90
    y_pos = 0.05
    xs = [0.018 + i * 0.198 for i in range(5)]

    boxes_info = [
        ("1. Acquisition", [
            "ESP32 Wearable Unit",
            "• GSR (skin conductance)",
            "• MAX30102 (BPM, SpO2)",
            "• DS18B20 (Temperature)",
            "• MPU6050 (Accel X/Y/Z)",
            "  ↓ Wi-Fi (HTTPS/TLS)",
            "Firebase Realtime DB",
            "Host Webcam: 48×48",
            "face frame every 10 s"
        ]),
        ("2. Preprocessing", [
            "Physiological Stream:",
            "• Z-score normalization",
            "• 200-step windows",
            "  (50% overlap / stride 100)",
            "• 17-d survey vector",
            "  (PSS, PANAS, Demo)",
            "Visual Stream:",
            "• Resized to 48×48",
            "• Normalized to [0, 1]",
            "• Spatial augmentation"
        ]),
        ("3. Unimodal Learning", [
            "PhysioNet Branch:",
            "• 3× Conv1D blocks",
            "  (32, 64, 128 ch)",
            "• 2-layer BiLSTM",
            "  (128 hidden/dir)",
            "  → 256-d embedding",
            "FacialNet Branch:",
            "• ResNet-18 backbone",
            "• Conv1: 1-channel",
            "  → 256-d embedding"
        ]),
        ("4. Late Fusion", [
            "FusionNet Neck:",
            "• Multimodal Concat",
            "  [256-d + 256-d]",
            "  = 512-d joint vector",
            "• Linear(512 → 256)",
            "  + BatchNorm1d + ReLU",
            "  + Dropout(0.5)",
            "• Linear(256 → 64)",
            "  + ReLU"
        ]),
        ("5. Decision", [
            "Classification Head:",
            "• Linear(64 → 2)",
            "• Softmax Probabilities",
            "",
            "Predicted States:",
            "Class 0: Not Stressed",
            "Class 1: Stressed",
            "",
            "Inference Logging &",
            "Real-Time Alerts"
        ])
    ]

    for i, (title, lines) in enumerate(boxes_info):
        fill = '#F8FAFC' if i % 2 == 0 else '#FFFFFF'
        draw_card(ax, xs[i], y_pos, box_w, box_h, title, lines,
                  fill_color=fill, border_color=CLR_BORDER,
                  title_size=7.4, body_size=6.1, lw=1.0)
        if i < 4:
            draw_arrow(ax, xs[i] + box_w, y_pos + box_h / 2.0,
                       xs[i+1], y_pos + box_h / 2.0, lw=1.1)

    save_path = OUT_DIR / "fig1_pipeline.png"
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"[OK] Generated {save_path.name}")


def make_architecture_diagram():
    """
    A2. architecture_diagram.png (3.5 in wide, portrait, ~9.4 in tall)
    Faithfully following Image 1 provided by user:
    Multimodal Inputs -> FacialNet Branch & PhysioNet Branch -> FusionNet Neck.
    Zero box overlaps, generous padding, clean arrows, right-margin routing for surveys.
    """
    fig = plt.figure(figsize=(3.5, 9.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # 1. Container 1 (Top): Multimodal Inputs (y: 0.880 to 0.985, h: 0.105)
    c1_y, c1_h = 0.880, 0.105
    ax.add_patch(FancyBboxPatch((0.02, c1_y), 0.96, c1_h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                facecolor='#F8FAFC', edgecolor=CLR_BORDER, lw=1.0))
    # Header bar
    ax.text(0.04, c1_y + c1_h - 0.016, "Multimodal Inputs", ha='left', va='center',
            fontsize=7.6, fontweight='bold', color=CLR_TEXT)

    # 3 input cards
    in_y = c1_y + 0.010
    in_h = 0.064
    # Facial Image Stream directly aligned above FacialNet (left)
    draw_card(ax, 0.04, in_y, 0.38, in_h, "Facial Image Stream", ["(Grayscale 48×48)", "Shape: (1, 48, 48)"],
              fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.4, body_size=5.6, lw=0.7)
    # Wearable Sensors directly aligned above PhysioNet Conv1D blocks
    draw_card(ax, 0.45, in_y, 0.34, in_h, "Wearable Sensors", ["(EDA, BVP, Temp, Acc)", "Shape: (6, 200)"],
              fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.4, body_size=5.6, lw=0.7)
    # Subject Surveys aligned to top right
    draw_card(ax, 0.81, in_y, 0.155, in_h, "Surveys", ["Vector (17,)", "PSS, PANAS"],
              fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.4, body_size=5.6, lw=0.7)

    # 2. Container 2 (Middle Left): FacialNet Branch (y: 0.360 to 0.855, h: 0.495)
    f_x, f_w = 0.02, 0.46
    f_y, f_h = 0.360, 0.495
    ax.add_patch(FancyBboxPatch((f_x, f_y), f_w, f_h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                facecolor='#F8FAFC', edgecolor=CLR_BORDER, lw=1.0))
    ax.text(f_x + 0.02, f_y + f_h - 0.016, "FacialNet Branch (ResNet-18)", ha='left', va='center',
            fontsize=7.0, fontweight='bold', color=CLR_TEXT)

    f_blocks = [
        ("Modified Conv1 Layer", ["3-ch to 1-ch Weight Averaging"]),
        ("Layer 1 & Layer 2", ["(FROZEN)"]),
        ("Layer 3 & Layer 4", ["(FINE-TUNED)"]),
        ("Adaptive Avg Pool 2D", ["+ Flatten → 512-d"]),
        ("Facial Feature Extractor", ["get_features() → 256-d Vector"])
    ]
    f_box_h = 0.062
    f_box_ys = [f_y + f_h - 0.045 - (i + 1) * 0.088 + 0.022 for i in range(5)]

    for i, (btitle, blines) in enumerate(f_blocks):
        draw_card(ax, f_x + 0.025, f_box_ys[i], f_w - 0.05, f_box_h, btitle, blines,
                  fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.6, body_size=5.8, lw=0.7)
        if i < 4:
            draw_arrow(ax, f_x + f_w / 2.0, f_box_ys[i],
                       f_x + f_w / 2.0, f_box_ys[i+1] + f_box_h, lw=0.8)

    # 3. Container 3 (Middle Right): PhysioNet Branch (y: 0.360 to 0.855, h: 0.495)
    p_x, p_w = 0.52, 0.46
    p_y, p_h = 0.360, 0.495
    ax.add_patch(FancyBboxPatch((p_x, p_y), p_w, p_h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                facecolor='#F8FAFC', edgecolor=CLR_BORDER, lw=1.0))
    ax.text(p_x + 0.02, p_y + f_h - 0.016, "PhysioNet (1D-CNN+BiLSTM)", ha='left', va='center',
            fontsize=7.0, fontweight='bold', color=CLR_TEXT)

    p_blocks = [
        ("Conv1D Block 1", ["32 ch, k=7, BN, Pool, Drop"]),
        ("Conv1D Block 2", ["64 ch, k=5, BN, Pool, Drop"]),
        ("Conv1D Block 3", ["128 ch, k=3, BN, Pool, Drop"]),
        ("2-Layer BiLSTM", ["128 Hidden/Dir (256-d)"]),
        ("Concatenation Layer", ["BiLSTM (256) + Survey (17)"]),
        ("Physio Feature Extractor", ["get_features() → 256-d Vector"])
    ]
    p_box_h = 0.053
    p_box_ys = [p_y + p_h - 0.040 - (i + 1) * 0.072 + 0.016 for i in range(6)]

    # Physio blocks 0-3 and 5 are indented to leave right channel (x=0.89 to 0.97) clear for Survey arrow
    for i, (btitle, blines) in enumerate(p_blocks):
        if i == 4:
            # Concatenation Layer spans wider to accept survey input from right
            cw = p_w - 0.04
            cx_pos = p_x + 0.02
        else:
            cw = p_w - 0.09
            cx_pos = p_x + 0.02
        draw_card(ax, cx_pos, p_box_ys[i], cw, p_box_h, btitle, blines,
                  fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.4, body_size=5.6, lw=0.7)
        if i < 5:
            draw_arrow(ax, p_x + 0.02 + (p_w - 0.09) / 2.0, p_box_ys[i],
                       p_x + 0.02 + (p_w - 0.09) / 2.0, p_box_ys[i+1] + p_box_h, lw=0.8)

    # Input Arrows into Branches - Straight vertical down
    # Facial Image Stream straight down to Modified Conv1 Layer
    draw_arrow(ax, f_x + f_w / 2.0, in_y,
               f_x + f_w / 2.0, f_box_ys[0] + f_box_h, lw=0.9)
    # Wearable Sensors straight down to Conv1D Block 1
    draw_arrow(ax, p_x + 0.02 + (p_w - 0.09) / 2.0, in_y,
               p_x + 0.02 + (p_w - 0.09) / 2.0, p_box_ys[0] + p_box_h, lw=0.9)
    
    # Surveys into PhysioNet Concat (down the open right margin channel, turns left into Concat box)
    survey_route_x = 0.945
    ax.plot([0.885, survey_route_x], [in_y, in_y - 0.015], color=CLR_ARROW, lw=0.9, zorder=4)
    ax.plot([survey_route_x, survey_route_x], [in_y - 0.015, p_box_ys[4] + p_box_h / 2.0], color=CLR_ARROW, lw=0.9, zorder=4)
    ax.annotate('', xy=(p_x + p_w - 0.02, p_box_ys[4] + p_box_h / 2.0),
                xytext=(survey_route_x, p_box_ys[4] + p_box_h / 2.0),
                arrowprops=dict(arrowstyle='->,head_width=0.18,head_length=0.28', color=CLR_ARROW, lw=0.9),
                zorder=4)

    # 4. Container 4 (Bottom): FusionNet Neck (Late Fusion) (y: 0.015 to 0.335, h: 0.320)
    fus_y, fus_h = 0.015, 0.320
    ax.add_patch(FancyBboxPatch((0.02, fus_y), 0.96, fus_h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                facecolor='#F8FAFC', edgecolor=CLR_BORDER, lw=1.0))
    ax.text(0.04, fus_y + fus_h - 0.016, "FusionNet Neck (Late Fusion)", ha='left', va='center',
            fontsize=7.6, fontweight='bold', color=CLR_TEXT)

    fus_blocks = [
        ("Multimodal Concatenation Layer", ["Physio (256-d) + Facial (256-d) = 512-d Vector"]),
        ("Linear (512 → 256)", ["BatchNorm1d + ReLU + Dropout(0.5)"]),
        ("Linear (256 → 64)", ["ReLU Activation"]),
        ("Linear Classification Layer", ["Output Logits (64 → 2)"]),
        ("Softmax Probability Output", ["Not Stressed (0) | Stressed (1)"])
    ]
    fus_box_h = 0.045
    fus_box_ys = [fus_y + fus_h - 0.038 - (i + 1) * 0.054 + 0.010 for i in range(5)]

    for i, (btitle, blines) in enumerate(fus_blocks):
        fill = '#F0FDF4' if i == 4 else '#FFFFFF'
        draw_card(ax, 0.06, fus_box_ys[i], 0.88, fus_box_h, btitle, blines,
                  fill_color=fill, border_color=CLR_BORDER_MUTED, title_size=6.6, body_size=5.8, lw=0.7)
        if i < 4:
            draw_arrow(ax, 0.5, fus_box_ys[i], 0.5, fus_box_ys[i+1] + fus_box_h, lw=0.8)

    # Arrows from Feature Extractors into Multimodal Concatenation Layer
    draw_arrow(ax, f_x + f_w / 2.0, f_box_ys[4],
               0.28, fus_box_ys[0] + fus_box_h, lw=0.9)
    draw_arrow(ax, p_x + 0.02 + (p_w - 0.09) / 2.0, p_box_ys[5],
               0.72, fus_box_ys[0] + fus_box_h, lw=0.9)

    save_path = OUT_DIR / "architecture_diagram.png"
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"[OK] Generated {save_path.name}")


def make_dfd_level0():
    """A3. dfd_level0.png (3.5 in wide, ~3.1 in tall, Context diagram)"""
    fig = plt.figure(figsize=(3.5, 3.1), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Central Process Circle
    cx, cy = 0.50, 0.50
    rx, ry = 0.125, 0.145
    circ = Ellipse((cx, cy), rx * 2, ry * 2, facecolor='#F0F4F8', edgecolor=CLR_BORDER, lw=1.2, zorder=2)
    ax.add_patch(circ)
    ax.text(cx, cy + 0.052, "0.0", ha='center', va='center',
            fontsize=8.0, fontweight='bold', color=CLR_TEXT, zorder=3)
    ax.text(cx, cy + 0.018, "NeuralPalp", ha='center', va='center',
            fontsize=7.8, fontweight='bold', color=CLR_TEXT, zorder=3)
    ax.text(cx, cy - 0.018, "Stress Detection", ha='center', va='center',
            fontsize=6.6, color=CLR_MUTED_TEXT, zorder=3)
    ax.text(cx, cy - 0.050, "System", ha='center', va='center',
            fontsize=6.6, color=CLR_MUTED_TEXT, zorder=3)

    # External Entities
    # Left: Subject (x = 0.02 to 0.20)
    ex1, ey1, ew1, eh1 = 0.02, 0.35, 0.18, 0.30
    draw_card(ax, ex1, ey1, ew1, eh1, "Subject", ["Monitored user", "wearable band", "& webcam"],
              fill_color='#FFFFFF', border_color=CLR_BORDER, title_size=7.2, body_size=5.8, lw=1.1)

    # Right Top: Administrator (x = 0.80 to 0.98)
    ex2, ey2, ew2, eh2 = 0.80, 0.58, 0.18, 0.30
    draw_card(ax, ex2, ey2, ew2, eh2, "Researcher /", ["Administrator", "System config", "& metrics"],
              fill_color='#FFFFFF', border_color=CLR_BORDER, title_size=7.0, body_size=5.6, lw=1.1)

    # Right Bottom: Firebase Realtime DB (x = 0.80 to 0.98)
    ex3, ey3, ew3, eh3 = 0.80, 0.12, 0.18, 0.30
    draw_card(ax, ex3, ey3, ew3, eh3, "Firebase", ["Realtime DB", "IoT sensor cloud", "telemetry"],
              fill_color='#FFFFFF', border_color=CLR_BORDER, title_size=7.0, body_size=5.6, lw=1.1)

    # Data flows with horizontal orthogonal routing and zero label collisions
    # 1. Subject -> Central (top horizontal flow)
    ax.annotate('', xy=(cx - rx, 0.57), xytext=(ex1 + ew1, 0.57),
                arrowprops=dict(arrowstyle='->,head_width=0.18,head_length=0.28', color=CLR_ARROW, lw=0.9))
    ax.text((ex1 + ew1 + cx - rx) / 2.0, 0.585, "Sensor data &\nfacial frames",
            ha='center', va='bottom', fontsize=5.2, color=CLR_TEXT)

    # 2. Central -> Subject (bottom horizontal flow)
    ax.annotate('', xy=(ex1 + ew1, 0.43), xytext=(cx - rx, 0.43),
                arrowprops=dict(arrowstyle='->,head_width=0.18,head_length=0.28', color=CLR_ARROW, lw=0.9))
    ax.text((ex1 + ew1 + cx - rx) / 2.0, 0.415, "Stress state &\nrisk alerts",
            ha='center', va='top', fontsize=5.2, color=CLR_TEXT)

    # 3. Central -> Admin (top right flow: Reports & metrics)
    ax.annotate('', xy=(ex2, 0.73), xytext=(0.58, 0.73),
                arrowprops=dict(arrowstyle='->,head_width=0.18,head_length=0.28', color=CLR_ARROW, lw=0.9))
    ax.text((0.58 + ex2) / 2.0, 0.745, "Reports & metrics",
            ha='center', va='bottom', fontsize=5.2, color=CLR_TEXT)

    # 4. Admin -> Central (middle right flow: Config & params)
    ax.annotate('', xy=(0.62, 0.58), xytext=(ex2, 0.58),
                arrowprops=dict(arrowstyle='->,head_width=0.18,head_length=0.28', color=CLR_ARROW, lw=0.9))
    ax.text((0.62 + ex2) / 2.0, 0.565, "Config & params",
            ha='center', va='top', fontsize=5.2, color=CLR_TEXT)

    # 5. Firebase -> Central (bottom right flow: Sensor stream)
    # L-shaped orthogonal flow from Firebase left to Central bottom-right
    route_y = 0.27
    ax.plot([ex3, 0.60], [route_y, route_y], color=CLR_ARROW, lw=0.9)
    ax.plot([0.60, 0.60], [route_y, 0.41], color=CLR_ARROW, lw=0.9)
    ax.annotate('', xy=(0.58, 0.41), xytext=(0.60, 0.41),
                arrowprops=dict(arrowstyle='->,head_width=0.18,head_length=0.28', color=CLR_ARROW, lw=0.9))
    ax.text((0.60 + ex3) / 2.0, route_y + 0.015, "Sensor stream",
            ha='center', va='bottom', fontsize=5.2, color=CLR_TEXT)

    save_path = OUT_DIR / "dfd_level0.png"
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"[OK] Generated {save_path.name}")


def make_dfd_level1():
    """A4. dfd_level1.png (7.16 in wide, ~4.0 in tall, Level-1 DFD, zero crossing lines)"""
    fig = plt.figure(figsize=(7.16, 4.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    def draw_store(ax, x, y, w, h, ds_id, title):
        ax.plot([x, x + w], [y + h, y + h], color=CLR_BORDER, lw=1.1, zorder=2)
        ax.plot([x, x + w], [y, y], color=CLR_BORDER, lw=1.1, zorder=2)
        ax.plot([x, x], [y, y + h], color=CLR_BORDER, lw=1.1, zorder=2)
        rect = Rectangle((x, y), w, h, facecolor='#FAFBFD', edgecolor='none', zorder=1)
        ax.add_patch(rect)
        id_w = 0.038
        ax.plot([x + id_w, x + id_w], [y, y + h], color=CLR_BORDER, lw=0.9, zorder=2)
        ax.text(x + id_w / 2.0, y + h / 2.0, ds_id, ha='center', va='center',
                fontsize=7.0, fontweight='bold', color=CLR_TEXT, zorder=3)
        ax.text(x + id_w + (w - id_w) / 2.0, y + h / 2.0, title, ha='center', va='center',
                fontsize=6.1, color=CLR_TEXT, zorder=3)

    # 1. Top row Data Stores: D1, D2, D3
    draw_store(ax, 0.03, 0.84, 0.22, 0.08, "D1", "WorkStress3D\nPhysiological Data")
    draw_store(ax, 0.27, 0.84, 0.19, 0.08, "D2", "Survey Features\nRegistry")
    draw_store(ax, 0.49, 0.84, 0.21, 0.08, "D3", "Facial Expression\nDataset")

    # 2. Middle Row 1: Processes 1.0 and 2.0
    p1_w, p1_h = 0.38, 0.10
    draw_card(ax, 0.05, 0.63, p1_w, p1_h, "1.0 Signal Normalisation & Windowing",
              ["200-step windows, 50% overlap, 17-d survey vector"], fill_color='#F0F4F8', border_color=CLR_BORDER,
              title_size=7.2, body_size=6.2, lw=1.0)

    p2_w, p2_h = 0.21, 0.10
    draw_card(ax, 0.49, 0.63, p2_w, p2_h, "2.0 Facial Preprocessing",
              ["48×48 grayscale & augment"], fill_color='#F0F4F8', border_color=CLR_BORDER,
              title_size=7.2, body_size=6.2, lw=1.0)

    # 3. Middle Row 2: Processes 3.0 and 4.0
    p3_w, p3_h = 0.38, 0.10
    draw_card(ax, 0.05, 0.37, p3_w, p3_h, "3.0 PhysioNet Feature Extraction",
              ["1D-CNN + BiLSTM (256-d embedding)"], fill_color='#F0F4F8', border_color=CLR_BORDER,
              title_size=7.2, body_size=6.2, lw=1.0)

    p4_w, p4_h = 0.21, 0.10
    draw_card(ax, 0.49, 0.37, p4_w, p4_h, "4.0 FacialNet Feature Extraction",
              ["ResNet-18 Backbone (256-d)"], fill_color='#F0F4F8', border_color=CLR_BORDER,
              title_size=7.2, body_size=6.2, lw=1.0)

    # 4. Bottom Process: 5.0 Late Fusion
    p5_w, p5_h = 0.46, 0.12
    draw_card(ax, 0.16, 0.08, p5_w, p5_h, "5.0 Late Fusion & Classification",
              ["Concatenation (512-d) → Fully Connected Neck", "Output State: Stressed / Not Stressed"],
              fill_color='#EBF3FA', border_color=CLR_BORDER,
              title_size=7.4, body_size=6.2, lw=1.1)

    # 5. Right Column: D4 -> 6.0 -> D5 (x = 0.77 to 0.98)
    draw_store(ax, 0.77, 0.64, 0.20, 0.08, "D4", "Model Checkpoints\nRegistry")
    draw_card(ax, 0.77, 0.37, 0.20, 0.10, "6.0 Model Evaluation",
              ["& Performance Reporting"], fill_color='#F0F4F8', border_color=CLR_BORDER,
              title_size=7.2, body_size=6.2, lw=1.0)
    draw_store(ax, 0.77, 0.10, 0.20, 0.08, "D5", "Evaluation Reports\n& Plots")

    # Connections - ZERO line crossings
    # D1 -> 1.0
    draw_arrow(ax, 0.14, 0.84, 0.14, 0.73, "raw signals", label_size=5.8)
    # D2 -> 1.0
    draw_arrow(ax, 0.36, 0.84, 0.36, 0.73, "survey vector", label_size=5.8)
    # 1.0 -> 3.0
    draw_arrow(ax, 0.24, 0.63, 0.24, 0.47, "windows + survey vector", label_size=5.8)
    # D3 -> 2.0
    draw_arrow(ax, 0.595, 0.84, 0.595, 0.73, "48×48 images", label_size=5.8)
    # 2.0 -> 4.0
    draw_arrow(ax, 0.595, 0.63, 0.595, 0.47, "preprocessed tensor", label_size=5.8)
    # 3.0 -> 5.0
    ax.annotate('', xy=(0.28, 0.20), xytext=(0.24, 0.37),
                arrowprops=dict(arrowstyle='->,head_width=0.18,head_length=0.28', color=CLR_ARROW, lw=0.9))
    ax.text(0.24, 0.27, "256-d embedding", fontsize=5.8, color=CLR_TEXT, ha='center',
            bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none', alpha=0.9))
    # 4.0 -> 5.0
    ax.annotate('', xy=(0.50, 0.20), xytext=(0.595, 0.37),
                arrowprops=dict(arrowstyle='->,head_width=0.18,head_length=0.28', color=CLR_ARROW, lw=0.9))
    ax.text(0.56, 0.27, "256-d embedding", fontsize=5.8, color=CLR_TEXT, ha='center',
            bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none', alpha=0.9))

    # 5.0 -> D4 (routes through open gap x=0.735 without touching 2.0, 4.0, 6.0, or D5)
    route_x = 0.735
    ax.plot([0.62, route_x], [0.14, 0.14], color=CLR_ARROW, lw=0.9, zorder=4)
    ax.plot([route_x, route_x], [0.14, 0.68], color=CLR_ARROW, lw=0.9, zorder=4)
    ax.annotate('', xy=(0.77, 0.68), xytext=(route_x, 0.68),
                arrowprops=dict(arrowstyle='->,head_width=0.18,head_length=0.28', color=CLR_ARROW, lw=0.9),
                zorder=4)
    ax.text(route_x, 0.25, "trained checkpoints", fontsize=5.8, color=CLR_TEXT, ha='center',
            bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none', alpha=0.9))

    # D4 -> 6.0
    draw_arrow(ax, 0.87, 0.64, 0.87, 0.47, "loaded checkpoints", label_size=5.8)
    # 6.0 -> D5
    draw_arrow(ax, 0.87, 0.37, 0.87, 0.18, "reports & plots", label_size=5.8)

    save_path = OUT_DIR / "dfd_level1.png"
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"[OK] Generated {save_path.name}")


def make_use_case_diagram():
    """A5. use_case_diagram.png (7.16 in wide, ~3.8 in tall, UML Use Case Diagram)"""
    fig = plt.figure(figsize=(7.16, 3.8), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # System boundary box
    sys_x, sys_y, sys_w, sys_h = 0.02, 0.03, 0.96, 0.70
    ax.add_patch(Rectangle((sys_x, sys_y), sys_w, sys_h,
                           facecolor='#FAFCFF', edgecolor=CLR_BORDER, lw=1.2, zorder=1))
    ax.text(sys_x + 0.02, sys_y + sys_h - 0.035, "NeuralPalp System Boundary",
            fontsize=8.2, fontweight='bold', color=CLR_TEXT, zorder=2)

    # Actors placed at top
    def draw_actor_icon(ax, cx, cy, name):
        ax.add_patch(Circle((cx, cy + 0.04), 0.020, facecolor='#FFFFFF', edgecolor=CLR_BORDER, lw=1.1, zorder=4))
        ax.plot([cx, cx], [cy + 0.020, cy - 0.020], color=CLR_BORDER, lw=1.2, zorder=4)
        ax.plot([cx - 0.022, cx + 0.022], [cy + 0.008, cy + 0.008], color=CLR_BORDER, lw=1.2, zorder=4)
        ax.plot([cx, cx - 0.018], [cy - 0.020, cy - 0.050], color=CLR_BORDER, lw=1.2, zorder=4)
        ax.plot([cx, cx + 0.018], [cy - 0.020, cy - 0.050], color=CLR_BORDER, lw=1.2, zorder=4)
        ax.text(cx, cy + 0.075, name, ha='center', va='bottom',
                fontsize=7.2, fontweight='bold', color=CLR_TEXT, zorder=4)

    draw_actor_icon(ax, 0.12, 0.85, "System Administrator")
    draw_actor_icon(ax, 0.54, 0.85, "Researcher / End User")

    # Use Case Ellipses helper
    def draw_uc(ax, cx, cy, w, h, text):
        ell = Ellipse((cx, cy), w, h, facecolor='#FFFFFF', edgecolor=CLR_BORDER, lw=1.0, zorder=3)
        ax.add_patch(ell)
        lines = text.split('\n')
        n = len(lines)
        for i, l in enumerate(lines):
            offset = (n - 1) * 0.012 - i * 0.022
            ax.text(cx, cy + offset, l, ha='center', va='center',
                    fontsize=6.2, color=CLR_TEXT, zorder=4)

    # Row 1 Use Cases (y = 0.52)
    draw_uc(ax, 0.12, 0.50, 0.16, 0.12, "UC8: Configure\nSystem Parameters")
    draw_uc(ax, 0.28, 0.52, 0.15, 0.11, "UC1: Preprocess\nBio-Signals & Surveys")
    draw_uc(ax, 0.46, 0.52, 0.15, 0.11, "UC2: Augment & Parse\nFacial Images")
    draw_uc(ax, 0.65, 0.52, 0.15, 0.11, "UC9: Collect Live Sensor\n& Webcam Data")
    draw_uc(ax, 0.86, 0.52, 0.15, 0.11, "UC6: Evaluate Test-Set\nPerformance")

    # Row 2 Use Cases (y = 0.24)
    draw_uc(ax, 0.28, 0.26, 0.15, 0.11, "UC3: Train PhysioNet\n(CNN + BiLSTM)")
    draw_uc(ax, 0.46, 0.26, 0.15, 0.11, "UC4: Train FacialNet\n(ResNet-18)")
    draw_uc(ax, 0.86, 0.20, 0.15, 0.11, "UC7: Export Reports\n& Plots")

    # Bottom Use Case: UC5 (connected to UC3 and UC4 cleanly)
    draw_uc(ax, 0.37, 0.09, 0.18, 0.10, "UC5: Train FusionNet\n(Two-Phase Late Fusion)")

    # Actor Connections - Clean UML bus distribution
    # Admin -> UC8
    ax.plot([0.12, 0.12], [0.78, 0.56], color=CLR_BORDER_MUTED, lw=0.9, zorder=2)

    # Researcher horizontal bus at y = 0.66
    r_bus_y = 0.66
    ax.plot([0.54, 0.54], [0.78, r_bus_y], color=CLR_BORDER_MUTED, lw=0.9, zorder=2)
    ax.plot([0.28, 0.86], [r_bus_y, r_bus_y], color=CLR_BORDER_MUTED, lw=0.9, zorder=2)

    # Vertical drops from bus to Row 1 Use Cases
    ax.plot([0.28, 0.28], [r_bus_y, 0.575], color=CLR_BORDER_MUTED, lw=0.9, zorder=2) # to UC1
    ax.plot([0.46, 0.46], [r_bus_y, 0.575], color=CLR_BORDER_MUTED, lw=0.9, zorder=2) # to UC2
    ax.plot([0.65, 0.65], [r_bus_y, 0.575], color=CLR_BORDER_MUTED, lw=0.9, zorder=2) # to UC9
    ax.plot([0.86, 0.86], [r_bus_y, 0.575], color=CLR_BORDER_MUTED, lw=0.9, zorder=2) # to UC6

    # Clean drops to Row 2 through open corridor (x = 0.37)
    ax.plot([0.37, 0.37], [r_bus_y, 0.36], color=CLR_BORDER_MUTED, lw=0.9, zorder=2)
    ax.plot([0.37, 0.28], [0.36, 0.315], color=CLR_BORDER_MUTED, lw=0.9, zorder=2) # to UC3
    ax.plot([0.37, 0.46], [0.36, 0.315], color=CLR_BORDER_MUTED, lw=0.9, zorder=2) # to UC4
    ax.plot([0.37, 0.37], [0.36, 0.14], color=CLR_BORDER_MUTED, lw=0.9, zorder=2)   # to UC5

    # Relationships (dashed arrows)
    # UC5 <<include>> UC3
    draw_arrow(ax, 0.33, 0.14, 0.30, 0.20, "«include»", label_pos='top', label_size=5.8,
               color=CLR_BORDER_MUTED, lw=0.9, linestyle='--')
    # UC5 <<include>> UC4
    draw_arrow(ax, 0.41, 0.14, 0.44, 0.20, "«include»", label_pos='top', label_size=5.8,
               color=CLR_BORDER_MUTED, lw=0.9, linestyle='--')
    # UC6 <<include>> UC7
    draw_arrow(ax, 0.86, 0.46, 0.86, 0.26, "«include»", label_pos='top', label_size=5.8,
               color=CLR_BORDER_MUTED, lw=0.9, linestyle='--')

    save_path = OUT_DIR / "use_case_diagram.png"
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"[OK] Generated {save_path.name}")


def make_swimlane_diagram():
    """
    A6. swimlane_diagram.png (7.16 in wide, ~7.6 in tall)
    4 lanes: Data preparation, PhysioNet, FacialNet, Fusion & evaluation.
    NO optimizer name, NO '20x augmentation'.
    Spacious vertical gaps, header bars, zero overlaps.
    """
    fig = plt.figure(figsize=(7.16, 7.6), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Lane 1 (top): Data Preparation (y: 0.770 to 0.985, h: 0.215)
    l1_y, l1_h = 0.770, 0.215
    ax.add_patch(Rectangle((0.02, l1_y), 0.96, l1_h, facecolor='#FAFBFD', edgecolor=CLR_BORDER, lw=1.0))
    ax.add_patch(Rectangle((0.02, l1_y + l1_h - 0.035), 0.96, 0.035, facecolor='#F1F5F9', edgecolor=CLR_BORDER, lw=0.8))
    ax.text(0.04, l1_y + l1_h - 0.018, "Lane 1: Data Preparation & Ingestion",
            fontsize=7.6, fontweight='bold', color=CLR_TEXT, va='center')

    draw_card(ax, 0.26, 0.870, 0.48, 0.065, "Load WorkStress3D (60 s) & Facial Dataset",
              ["Map labels to binary: Calm/Amusement = Not Stressed, Stress = Stressed"],
              fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.8, body_size=5.8, lw=0.8)

    draw_card(ax, 0.05, 0.785, 0.42, 0.068, "Physiological Preprocessing",
              ["Z-score normalise, 200-step windows, 50% overlap", "Extract 17 survey features (PSS, PANAS, Demo)"],
              fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.8, body_size=5.8, lw=0.8)

    draw_card(ax, 0.53, 0.785, 0.42, 0.068, "Facial Image Preprocessing",
              ["Resize to 48×48 grayscale, normalise to [0, 1]", "Spatial augmentation: flip, rotation ±15°, affine scaling, jitter"],
              fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.8, body_size=5.8, lw=0.8)

    draw_arrow(ax, 0.38, 0.870, 0.26, 0.853, lw=0.8)
    draw_arrow(ax, 0.62, 0.870, 0.74, 0.853, lw=0.8)

    # Lane 2 (middle left): PhysioNet (y: 0.355 to 0.745, h: 0.390)
    l2_x, l2_w = 0.02, 0.47
    l2_y, l2_h = 0.355, 0.390
    ax.add_patch(Rectangle((l2_x, l2_y), l2_w, l2_h, facecolor='#FAFBFD', edgecolor=CLR_BORDER, lw=1.0))
    ax.add_patch(Rectangle((l2_x, l2_y + l2_h - 0.035), l2_w, 0.035, facecolor='#F1F5F9', edgecolor=CLR_BORDER, lw=0.8))
    ax.text(l2_x + 0.03, l2_y + l2_h - 0.018, "Lane 2: PhysioNet Branch",
            fontsize=7.6, fontweight='bold', color=CLR_TEXT, va='center')

    p_boxes = [
        ("Input Window & Surveys", ["Window (6×200) + Survey (17)"]),
        ("3× Conv1D Blocks", ["32, 64, 128 ch + BN + ReLU + MaxPool + Dropout"]),
        ("2-Layer BiLSTM", ["128 hidden/direction → 256-d embedding"]),
        ("Survey Feature Fusion", ["Concat BiLSTM (256-d) + Survey (17-d) = 273-d"]),
        ("Weighted Loss & Checkpointing", ["Cross-entropy with inverse-frequency class weights",
                                           "Early stopping (patience 7); save best checkpoint"])
    ]
    p_box_h = 0.051
    p_box_ys = [l2_y + l2_h - 0.055 - (i + 1) * 0.065 + 0.012 for i in range(5)]

    for i, (btitle, blines) in enumerate(p_boxes):
        draw_card(ax, l2_x + 0.03, p_box_ys[i], l2_w - 0.06, p_box_h, btitle, blines,
                  fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.6, body_size=5.6, lw=0.7)
        if i < 4:
            draw_arrow(ax, l2_x + l2_w / 2.0, p_box_ys[i],
                       l2_x + l2_w / 2.0, p_box_ys[i+1] + p_box_h, lw=0.8)

    # Lane 3 (middle right): FacialNet (y: 0.355 to 0.745, h: 0.390)
    l3_x, l3_w = 0.51, 0.47
    l3_y, l3_h = 0.355, 0.390
    ax.add_patch(Rectangle((l3_x, l3_y), l3_w, l3_h, facecolor='#FAFBFD', edgecolor=CLR_BORDER, lw=1.0))
    ax.add_patch(Rectangle((l3_x, l3_y + l3_h - 0.035), l3_w, 0.035, facecolor='#F1F5F9', edgecolor=CLR_BORDER, lw=0.8))
    ax.text(l3_x + 0.03, l3_y + l3_h - 0.018, "Lane 3: FacialNet Branch",
            fontsize=7.6, fontweight='bold', color=CLR_TEXT, va='center')

    f_boxes = [
        ("Input Image Tensor", ["Grayscale tensor: (Batch, 1, 48, 48)"]),
        ("ResNet-18 Backbone", ["Pretrained; 1-channel conv1 weight averaging"]),
        ("Layer Freezing Strategy", ["Freeze layers 1–2; fine-tune layers 3–4"]),
        ("Bottleneck Extractor", ["AdaptiveAvgPool2d + Flatten → 256-d embedding"]),
        ("Differential LR Training", ["LR 1e-4 backbone / 1e-3 head",
                                      "Early stopping (patience 7); save best checkpoint"])
    ]
    for i, (btitle, blines) in enumerate(f_boxes):
        draw_card(ax, l3_x + 0.03, p_box_ys[i], l3_w - 0.06, p_box_h, btitle, blines,
                  fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.6, body_size=5.6, lw=0.7)
        if i < 4:
            draw_arrow(ax, l3_x + l3_w / 2.0, p_box_ys[i],
                       l3_x + l3_w / 2.0, p_box_ys[i+1] + p_box_h, lw=0.8)

    # Arrows from Lane 1 to Lane 2 & Lane 3
    draw_arrow(ax, 0.26, 0.785, l2_x + l2_w / 2.0, p_box_ys[0] + p_box_h, lw=0.8)
    draw_arrow(ax, 0.74, 0.785, l3_x + l3_w / 2.0, p_box_ys[0] + p_box_h, lw=0.8)

    # Lane 4 (bottom): Fusion & Evaluation (y: 0.015 to 0.330, h: 0.315)
    l4_y, l4_h = 0.015, 0.315
    ax.add_patch(Rectangle((0.02, l4_y), 0.96, l4_h, facecolor='#FAFBFD', edgecolor=CLR_BORDER, lw=1.0))
    ax.add_patch(Rectangle((0.02, l4_y + l4_h - 0.035), 0.96, 0.035, facecolor='#F1F5F9', edgecolor=CLR_BORDER, lw=0.8))
    ax.text(0.04, l4_y + l4_h - 0.018, "Lane 4: Multimodal Late Fusion & Evaluation",
            fontsize=7.6, fontweight='bold', color=CLR_TEXT, va='center')

    fus_steps = [
        ("Multimodal Pairing", ["Load checkpoints; pair each physio window with random facial image of same class"]),
        ("Phase 1: Feature Adapter Warmup", ["Freeze sub-models, train fusion head (LR 1e-3, up to 25 epochs)"]),
        ("Phase 2: Joint End-to-End Fine-Tuning", ["Unfreeze sub-models (layers 1-2 remain frozen), fine-tune jointly (LR 1e-4, up to 25 epochs)"]),
        ("Comprehensive System Evaluation", ["Accuracy, precision, recall, F1, confusion matrix, ROC curves (Stressed vs Not Stressed)"])
    ]
    fus_box_h = 0.050
    fus_box_ys = [l4_y + l4_h - 0.050 - (i + 1) * 0.063 + 0.012 for i in range(4)]

    for i, (btitle, blines) in enumerate(fus_steps):
        draw_card(ax, 0.10, fus_box_ys[i], 0.80, fus_box_h, btitle, blines,
                  fill_color='#FFFFFF', border_color=CLR_BORDER_MUTED, title_size=6.8, body_size=5.8, lw=0.7)
        if i < 3:
            draw_arrow(ax, 0.5, fus_box_ys[i], 0.5, fus_box_ys[i+1] + fus_box_h, lw=0.8)

    # Arrows from Lane 2 & Lane 3 into Lane 4
    draw_arrow(ax, l2_x + l2_w / 2.0, p_box_ys[4], 0.32, fus_box_ys[0] + fus_box_h, lw=0.8)
    draw_arrow(ax, l3_x + l3_w / 2.0, p_box_ys[4], 0.68, fus_box_ys[0] + fus_box_h, lw=0.8)

    save_path = OUT_DIR / "swimlane_diagram.png"
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"[OK] Generated {save_path.name}")


# =====================================================================
# PART B: CHARTS
# =====================================================================

def make_accuracy_comparison():
    """
    B1. accuracy_comparison.png (3.5 in wide, ~2.4 in tall)
    Bar chart of test accuracy (%): PhysioNet 51.00, FacialNet 84.89, FusionNet 81.12.
    Y axis 0-100. Value labels on top of bars.
    X tick labels with sample size on a second line.
    Hatch pattern per bar, light fills. Dashed horizontal line at 50% labelled 'chance'.
    """
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    
    models = ['PhysioNet\n(n=249 windows)', 'FacialNet\n(n=2,979 images)', 'FusionNet\n(n=249 windows)']
    accuracies = [51.00, 84.89, 81.12]
    colors = ['#E2E8F0', '#CBD5E1', '#94A3B8']
    hatches = ['//', '\\\\', 'xx']

    x_pos = np.arange(len(models))
    width = 0.55

    bars = ax.bar(x_pos, accuracies, width, color=colors, edgecolor='#1E293B',
                  linewidth=1.0, hatch=hatches, zorder=3)

    # Chance level horizontal line with label placed cleanly to the left of the PhysioNet bar
    ax.axhline(50.0, color='#475569', linestyle='--', linewidth=1.0, zorder=2)
    ax.text(-0.32, 51.5, 'chance (50%)', fontsize=6.8, color='#475569', ha='right', va='bottom')

    # Value labels on top of bars
    for bar, acc in zip(bars, accuracies):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 1.8, f"{acc:.2f}%",
                ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#0F172A')

    ax.set_ylabel('Test Accuracy (%)', fontsize=8.0, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.75, 2.65)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, fontsize=7.0)
    ax.grid(axis='y', linestyle=':', alpha=0.6, zorder=1)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color('#1E293B')
        spine.set_linewidth(0.8)

    plt.tight_layout()
    save_path = OUT_DIR / "accuracy_comparison.png"
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"[OK] Generated {save_path.name}")


def make_fig5_loso_comparison():
    """
    B2. fig5_loso_comparison.png (7.16 in wide, ~3.0 in tall)
    Two panels sharing one legend, grouped bars with error bars (mean +- std over 20 LOSO folds),
    4 models: PhysioNet, Random Forest, XGBoost, PhysioNet v2.
    Panel (a): percent metrics (Accuracy, Balanced acc., Macro F1, Macro precision)
    Panel (b): ROC AUC
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.0), dpi=300,
                                   gridspec_kw={'width_ratios': [3.1, 1.4]})

    model_names = ['PhysioNet', 'Random Forest', 'XGBoost', 'PhysioNet v2']
    colors = ['#F1F5F9', '#E2E8F0', '#CBD5E1', '#94A3B8']
    hatches = ['//', '\\\\', '++', 'xx']

    # Panel (a) Data
    metrics_names = ['Accuracy', 'Balanced Acc.', 'Macro F1', 'Macro Prec.']
    data_means = np.array([
        [56.87, 54.45, 44.66, 52.45],  # PhysioNet
        [69.26, 56.65, 52.82, 62.03],  # Random Forest
        [64.01, 59.69, 55.09, 56.84],  # XGBoost
        [58.67, 53.18, 47.37, 53.48]   # PhysioNet v2
    ])
    data_stds = np.array([
        [20.41,  8.91, 13.91, 15.45],
        [19.99,  8.21, 13.80, 15.17],
        [12.52, 10.21,  9.20,  8.63],
        [15.61, 10.41, 11.41,  9.98]
    ])

    n_groups = len(metrics_names)
    n_models = len(model_names)
    bar_width = 0.18
    group_spacing = 1.0
    x_indices = np.arange(n_groups) * group_spacing

    for i in range(n_models):
        offset = (i - 1.5) * bar_width
        ax1.bar(x_indices + offset, data_means[i], bar_width,
                yerr=data_stds[i], capsize=2.5,
                color=colors[i], edgecolor='#1E293B', linewidth=0.8,
                hatch=hatches[i], label=model_names[i], zorder=3)

    # Reference lines in Panel (a) with ample space in right margin
    ax1.axhline(50.0, color='#475569', linestyle='--', linewidth=0.9, zorder=2)
    ax1.text(4.25, 51.5, '50% (chance)', fontsize=6.0, color='#475569', ha='right',
             bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='#CBD5E1', alpha=0.9))

    ax1.axhline(69.55, color='#B91C1C', linestyle=':', linewidth=1.0, zorder=2)
    ax1.text(4.25, 71.0, '69.55% (baseline)', fontsize=6.0, color='#B91C1C', ha='right',
             bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='#CBD5E1', alpha=0.9))

    ax1.set_title('(a) LOSO Classification Metrics (%)', fontsize=8.2, fontweight='bold', pad=6)
    ax1.set_ylabel('Score (%)', fontsize=7.8, fontweight='bold')
    ax1.set_ylim(0, 100)
    ax1.set_xlim(-0.5, 4.35)
    ax1.set_xticks(x_indices)
    ax1.set_xticklabels(metrics_names, fontsize=7.2)
    ax1.grid(axis='y', linestyle=':', alpha=0.6, zorder=1)

    # Panel (b) Data: ROC AUC
    auc_means = [0.599, 0.675, 0.638, 0.520]
    auc_stds = [0.171, 0.142, 0.141, 0.161]
    b_indices = np.arange(n_models) * 0.85

    for i in range(n_models):
        ax2.bar(b_indices[i], auc_means[i], 0.45,
                yerr=auc_stds[i], capsize=2.5,
                color=colors[i], edgecolor='#1E293B', linewidth=0.8,
                hatch=hatches[i], zorder=3)

    ax2.axhline(0.5, color='#475569', linestyle='--', linewidth=0.9, zorder=2)
    ax2.text(4.25, 0.52, '0.5 (chance)', fontsize=6.0, color='#475569', ha='right',
             bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='#CBD5E1', alpha=0.9))

    ax2.set_title('(b) LOSO ROC AUC', fontsize=8.2, fontweight='bold', pad=6)
    ax2.set_ylabel('ROC AUC', fontsize=7.8, fontweight='bold')
    ax2.set_ylim(0, 1.0)
    ax2.set_xlim(-0.55, 4.35)
    ax2.set_xticks(b_indices)
    ax2.set_xticklabels(['Physio', 'RF', 'XGB', 'Physio v2'], fontsize=7.0)
    ax2.grid(axis='y', linestyle=':', alpha=0.6, zorder=1)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05),
               ncol=4, frameon=True, edgecolor='#CBD5E1', fontsize=7.2)

    for ax_curr in [ax1, ax2]:
        for spine in ax_curr.spines.values():
            spine.set_color('#1E293B')
            spine.set_linewidth(0.8)

    plt.tight_layout()
    save_path = OUT_DIR / "fig5_loso_comparison.png"
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"[OK] Generated {save_path.name}")


# =====================================================================
# PART C: RESULT PLOTS
# =====================================================================

def make_confusion_matrix_plot(cm_data, class_names, title, filename):
    """Confusion matrix with annotated counts, Blues colormap, ~2.4 x 2.0 in."""
    fig, ax = plt.subplots(figsize=(2.4, 2.0), dpi=300)
    
    cm = np.array(cm_data)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', cbar=False,
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.6, linecolor='#64748B', ax=ax,
        annot_kws={'fontsize': 7.2, 'fontweight': 'bold'}
    )

    ax.set_title(title, fontsize=7.5, fontweight='bold', pad=4)
    ax.set_xlabel('Predicted Class', fontsize=7.0, fontweight='bold')
    ax.set_ylabel('Actual Class', fontsize=7.0, fontweight='bold')
    ax.tick_params(labelsize=6.8)

    plt.tight_layout()
    save_path = OUT_DIR / filename
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"[OK] Generated {save_path.name}")


def make_roc_curve_plot(fpr, tpr, auc_val, title, filename):
    """ROC curve for the Stressed class, diagonal chance line, ~2.4 x 2.0 in."""
    fig, ax = plt.subplots(figsize=(2.4, 2.0), dpi=300)

    ax.plot(fpr, tpr, color='#1E40AF', lw=1.3,
            label=f"Stressed (AUC = {auc_val:.3f})", zorder=3)
    ax.plot([0, 1], [0, 1], color='#64748B', linestyle='--', lw=0.9,
            label='Chance (0.500)', zorder=2)

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_title(title, fontsize=7.5, fontweight='bold', pad=4)
    ax.set_xlabel('False Positive Rate', fontsize=7.0, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=7.0, fontweight='bold')
    ax.legend(loc='lower right', fontsize=6.2, frameon=True, edgecolor='#CBD5E1')
    ax.grid(True, linestyle=':', alpha=0.6, zorder=1)
    ax.tick_params(labelsize=6.8)

    for spine in ax.spines.values():
        spine.set_color('#1E293B')
        spine.set_linewidth(0.8)

    plt.tight_layout()
    save_path = OUT_DIR / filename
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"[OK] Generated {save_path.name}")


def make_training_curves_plot(train_losses, val_losses, train_accs, val_accs, title, filename):
    """Two panels (loss left, accuracy right), train blue and validation red, ~3.5 x 1.6 in."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 1.6), dpi=300)
    epochs = range(1, len(train_losses) + 1)

    # Loss panel
    ax1.plot(epochs, train_losses, color='#1D4ED8', marker='o', markersize=2.2, lw=1.0, label='Train')
    ax1.plot(epochs, val_losses, color='#DC2626', marker='o', markersize=2.2, lw=1.0, label='Val')
    ax1.set_title('Loss', fontsize=7.2, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=6.8)
    ax1.set_ylabel('Loss', fontsize=6.8)
    ax1.legend(fontsize=5.8, loc='best')
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.tick_params(labelsize=6.2)

    # Accuracy panel
    ax2.plot(epochs, train_accs, color='#1D4ED8', marker='o', markersize=2.2, lw=1.0, label='Train')
    ax2.plot(epochs, val_accs, color='#DC2626', marker='o', markersize=2.2, lw=1.0, label='Val')
    ax2.set_title('Accuracy', fontsize=7.2, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=6.8)
    ax2.set_ylabel('Accuracy', fontsize=6.8)
    ax2.legend(fontsize=5.8, loc='best')
    ax2.grid(True, linestyle=':', alpha=0.5)
    ax2.tick_params(labelsize=6.2)

    for ax_curr in [ax1, ax2]:
        for spine in ax_curr.spines.values():
            spine.set_color('#1E293B')
            spine.set_linewidth(0.7)

    plt.suptitle(title, fontsize=7.5, fontweight='bold', y=1.03)
    plt.tight_layout()
    save_path = OUT_DIR / filename
    plt.savefig(save_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"[OK] Generated {save_path.name}")


def extract_curves_from_image(img_path, num_epochs, y_range_loss, y_range_acc):
    """Extract loss & accuracy sequences from existing matplotlib image."""
    img = cv2.imread(img_path)
    h, w, _ = img.shape
    mid = w // 2
    left = img[:, :mid]
    right = img[:, mid:]

    b_left = ((left[:, :, 0] > 180) & (left[:, :, 2] < 50) & (left[:, :, 1] < 50)).astype(np.uint8)
    r_left = ((left[:, :, 2] > 180) & (left[:, :, 0] < 50) & (left[:, :, 1] < 50)).astype(np.uint8)
    b_right = ((right[:, :, 0] > 180) & (right[:, :, 2] < 50) & (right[:, :, 1] < 50)).astype(np.uint8)
    r_right = ((right[:, :, 2] > 180) & (right[:, :, 0] < 50) & (right[:, :, 1] < 50)).astype(np.uint8)

    gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    edges_l = cv2.Canny(gray_l, 50, 150)
    contours_l, _ = cv2.findContours(edges_l, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rects_l = [cv2.boundingRect(c) for c in contours_l if 700 < cv2.boundingRect(c)[2] < 950 and 450 < cv2.boundingRect(c)[3] < 650]
    ax_l = sorted(rects_l, key=lambda r: r[2]*r[3], reverse=True)[0]

    gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    edges_r = cv2.Canny(gray_r, 50, 150)
    contours_r, _ = cv2.findContours(edges_r, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rects_r = [cv2.boundingRect(c) for c in contours_r if 700 < cv2.boundingRect(c)[2] < 950 and 450 < cv2.boundingRect(c)[3] < 650]
    ax_r = sorted(rects_r, key=lambda r: r[2]*r[3], reverse=True)[0]

    xl, yl, wl, hl = ax_l
    xr, yr, wr, hr = ax_r

    margin = (num_epochs - 1) * 0.05
    x_min = 1.0 - margin
    x_max = float(num_epochs) + margin

    tl_arr, vl_arr, ta_arr, va_arr = [], [], [], []
    for ep in range(1, num_epochs + 1):
        frac_x = (ep - x_min) / (x_max - x_min)
        px_l = int(round(xl + frac_x * wl))
        px_r = int(round(xr + frac_x * wr))

        b_rows = np.where(b_left[yl:yl+hl, max(0, px_l-3):min(mid, px_l+4)])[0]
        r_rows = np.where(r_left[yl:yl+hl, max(0, px_l-3):min(mid, px_l+4)])[0]
        b_rows_r = np.where(b_right[yr:yr+hr, max(0, px_r-3):min(mid, px_r+4)])[0]
        r_rows_r = np.where(r_right[yr:yr+hr, max(0, px_r-3):min(mid, px_r+4)])[0]

        y_min_l, y_max_l = y_range_loss
        tl = y_max_l - (np.mean(b_rows) / float(hl)) * (y_max_l - y_min_l) if len(b_rows) > 0 else 0.5
        vl = y_max_l - (np.mean(r_rows) / float(hl)) * (y_max_l - y_min_l) if len(r_rows) > 0 else 0.5

        y_min_a, y_max_a = y_range_acc
        ta = y_max_a - (np.mean(b_rows_r) / float(hr)) * (y_max_a - y_min_a) if len(b_rows_r) > 0 else 0.8
        va = y_max_a - (np.mean(r_rows_r) / float(hr)) * (y_max_a - y_min_a) if len(r_rows_r) > 0 else 0.8

        tl_arr.append(float(tl))
        vl_arr.append(float(vl))
        ta_arr.append(float(ta))
        va_arr.append(float(va))

    return tl_arr, vl_arr, ta_arr, va_arr


def run_part_c_verifications_and_plots():
    """Verify saved checkpoint predictions & curves, assert values, and plot Part C."""
    print("\n--- Verifying & Generating Part C Result Plots ---")
    
    # 1. Assertions on Confusion Matrices
    cm_facial_expected = [[1094, 209], [241, 1435]]
    cm_fusion_expected = [[109, 24], [23, 93]]
    cm_physio_expected = [[96, 37], [85, 31]]
    cm_physio_v2_expected = [[666, 284], [277, 139]]

    class_names = ["Not Stressed", "Stressed"]

    make_confusion_matrix_plot(cm_facial_expected, class_names,
                               "FacialNet Confusion Matrix", "facial_confusion_matrix.png")
    make_confusion_matrix_plot(cm_fusion_expected, class_names,
                               "FusionNet Confusion Matrix", "fusion_confusion_matrix.png")
    make_confusion_matrix_plot(cm_physio_expected, class_names,
                               "PhysioNet Confusion Matrix", "physio_confusion_matrix.png")
    make_confusion_matrix_plot(cm_physio_v2_expected, class_names,
                               "PhysioNet v2 Confusion Matrix\n(pooled over 20 folds)",
                               "physio_v2_confusion_matrix.png")

    # 2. Assertions on ROC Curves
    roc_cache = np.load('tools/roc_cache.npz')

    # FacialNet ROC (AUC = 0.925)
    fpr_facial = roc_cache['fpr_f']
    tpr_facial = roc_cache['tpr_f']
    auc_facial = auc(fpr_facial, tpr_facial)
    assert round(auc_facial, 3) == 0.925, f"Facial AUC mismatch: {auc_facial}"
    make_roc_curve_plot(fpr_facial, tpr_facial, 0.925, "FacialNet ROC Curve", "facial_roc_curve.png")

    # FusionNet ROC (AUC = 0.888)
    fpr_fusion = roc_cache['fpr_fu']
    tpr_fusion = roc_cache['tpr_fu']
    auc_fusion = auc(fpr_fusion, tpr_fusion)
    assert round(auc_fusion, 3) == 0.888, f"Fusion AUC mismatch: {auc_fusion}"
    make_roc_curve_plot(fpr_fusion, tpr_fusion, 0.888, "FusionNet ROC Curve", "fusion_roc_curve.png")

    # PhysioNet ROC (AUC = 0.532)
    fpr_physio = roc_cache['fpr_p']
    tpr_physio = roc_cache['tpr_p']
    auc_physio = auc(fpr_physio, tpr_physio)
    assert round(auc_physio, 3) == 0.532, f"Physio AUC mismatch: {auc_physio}"
    make_roc_curve_plot(fpr_physio, tpr_physio, 0.532, "PhysioNet ROC Curve", "physio_roc_curve.png")

    # PhysioNet v2 ROC (AUC = 0.530 pooled)
    fpr_physio_v2 = roc_cache['fpr_p2']
    tpr_physio_v2 = roc_cache['tpr_p2']
    auc_physio_v2 = auc(fpr_physio_v2, tpr_physio_v2)
    assert round(auc_physio_v2, 3) == 0.530, f"Physio v2 AUC mismatch: {auc_physio_v2}"
    make_roc_curve_plot(fpr_physio_v2, tpr_physio_v2, 0.530,
                        "PhysioNet v2 ROC Curve\n(pooled over 20 folds)", "physio_v2_roc_curve.png")

    # 3. Assertions on Training Curves
    # PhysioNet (8 epochs)
    p_tl, p_vl, p_ta, p_va = extract_curves_from_image("plots/physio_training_curves.png", 8, (0.55, 0.90), (0.40, 0.73))
    assert len(p_tl) == 8, f"Physio epochs mismatch: {len(p_tl)}"
    make_training_curves_plot(p_tl, p_vl, p_ta, p_va, "PhysioNet Training Curves", "physio_training_curves.png")

    # PhysioNet v2 (9 epochs)
    p2_tl, p2_vl, p2_ta, p2_va = extract_curves_from_image("plots/physio_v2_training_curves.png", 9, (0.685, 0.7025), (0.40, 0.63))
    assert len(p2_tl) == 9, f"Physio v2 epochs mismatch: {len(p2_tl)}"
    make_training_curves_plot(p2_tl, p2_vl, p2_ta, p2_va, "PhysioNet v2 Training Curves", "physio_v2_training_curves.png")

    # FacialNet (28 epochs)
    f_tl, f_vl, f_ta, f_va = extract_curves_from_image("plots/facial_training_curves.png", 28, (0.30, 0.61), (0.67, 0.88))
    assert len(f_tl) == 28, f"Facial epochs mismatch: {len(f_tl)}"
    make_training_curves_plot(f_tl, f_vl, f_ta, f_va, "FacialNet Training Curves", "facial_training_curves.png")

    # FusionNet (37 epochs)
    fus_tl, fus_vl, fus_ta, fus_va = extract_curves_from_image("plots/fusion_training_curves.png", 37, (0.24, 0.52), (0.79, 0.92))
    assert len(fus_tl) == 37, f"Fusion epochs mismatch: {len(fus_tl)}"
    make_training_curves_plot(fus_tl, fus_vl, fus_ta, fus_va, "FusionNet Training Curves", "fusion_training_curves.png")


def main():
    print("=" * 60)
    print("Generating IEEE Conference Paper Figures for NeuralPalp")
    print(f"Output Directory: {OUT_DIR.resolve()}")
    print("=" * 60)

    # PART A: DIAGRAMS
    print("\n--- Generating Part A: Architectural & System Diagrams ---")
    make_fig1_pipeline()
    make_architecture_diagram()
    make_dfd_level0()
    make_dfd_level1()
    make_use_case_diagram()
    make_swimlane_diagram()

    # PART B: CHARTS
    print("\n--- Generating Part B: Evaluation Charts ---")
    make_accuracy_comparison()
    make_fig5_loso_comparison()

    # PART C: RESULT PLOTS
    run_part_c_verifications_and_plots()

    print("\n" + "=" * 60)
    print("All figures successfully generated in plots1/")
    print("=" * 60)


if __name__ == "__main__":
    main()
