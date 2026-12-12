"""Conceptual research model figure. Usage: python fig_research_model.py <out.jpg>"""
import sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9})
f, ax = plt.subplots(figsize=(7.5, 4)); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
def box(x, y, w, h, t, fc="#eaf1f8"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#2a5c8a", lw=1.2)); ax.text(x+w/2, y+h/2, t, ha="center", va="center")
def arr(x1, y1, x2, y2, t="", dy=.15):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#1b3d5f", lw=1.2))
    if t: ax.text((x1+x2)/2, (y1+y2)/2+dy, t, ha="center", fontsize=8, color="#b23a3a", fontweight="bold")
box(0.2, 4.4, 2.6, 1.0, "AI agent usage\nintensity")
box(0.2, 3.0, 2.6, 1.0, "AI agent type")
box(0.2, 1.6, 2.6, 1.0, "Trust in AI")
box(0.2, 0.2, 2.6, 1.0, "Human–AI\ncollaboration quality")
box(4.0, 4.6, 2.4, 0.9, "AI skill level\n(moderator)", fc="#fbeaea")
box(7.2, 2.3, 2.6, 1.4, "Self-reported\nproductivity change (%)", fc="#dce8f5")
box(4.0, 0.15, 2.7, 0.9, "Controls: industry, role,\nsize, age, workload,\nregion, year", fc="#f2f2f2")
arr(2.8, 4.9, 7.2, 3.4, ""); ax.text(3.2, 4.45, "H1", fontsize=8, color="#b23a3a", fontweight="bold"); arr(2.8, 3.5, 7.2, 3.0, "H4"); arr(2.8, 2.1, 7.2, 2.8, "H2b"); arr(2.8, 0.7, 7.2, 2.5, "H2c", dy=-.35)
arr(6.4, 5.0, 7.7, 3.7, ""); ax.text(7.25, 4.55, "H2a", fontsize=8, color="#b23a3a", fontweight="bold"); arr(5.2, 4.6, 5.2, 4.12, ""); ax.text(5.35, 4.3, "H3", color="#b23a3a", fontsize=8, fontweight="bold")
arr(6.7, 0.6, 7.6, 2.3, "")
ax.text(5, 5.85, "Predictive layer: ML models (Model A) + SHAP explanations of all paths", ha="center", fontsize=8, style="italic")
f.tight_layout(); f.savefig(sys.argv[1], dpi=300, format="jpg")
