#!/usr/bin/env bash
# Reproduces every table, figure and result in the manuscript.
# Usage: bash code/run_all.sh   (run from the package root)
set -euo pipefail
RAW=data/AI_Agent_Adoption_Workplace_Productivity_2024_2026.csv
mkdir -p outputs/phase1 outputs/phase4 outputs/phase5_8 outputs/manuscript_figures
python3 -I code/phase1_audit_eda.py "$RAW" outputs/phase1
python3 -I code/phase4_eda.py outputs/phase1/cleaned_phase1.csv outputs/phase4
python3 -I code/phase5_statistics.py outputs/phase4/analysis_sample.csv "$RAW" outputs/phase5_8
python3 -I code/phase6_7_ml_xai.py outputs/phase4/analysis_sample.csv outputs/phase5_8
python3 -I code/phase8_segmentation.py outputs/phase4/analysis_sample.csv outputs/phase5_8
python3 -I code/fig_research_model.py outputs/manuscript_figures/research_model.jpg
python3 -I code/build_manuscript.py
python3 -I code/qa_check.py
echo "Done. See outputs/ and manuscript/."
