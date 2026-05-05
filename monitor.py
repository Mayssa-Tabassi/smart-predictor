import pandas as pd
import numpy as np
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# ── 1. Référence ──────────────────────────────────────────
ref_df = pd.read_csv("reference_data.csv")

# ── 2. Générer current_data avec drift fort ───────────────
np.random.seed(42)
n = 300

prod_df = pd.DataFrame({
    "satisfaction":         np.random.uniform(0.05, 0.25, n),
    "last_evaluation":      np.random.uniform(0.75, 0.99, n),
    "projects":             np.random.choice([6, 7], n),
    "monthly_hours":        np.random.randint(280, 320, n),
    "tenure":               np.random.choice([1, 2], n),
    "work_accident":        np.random.choice([0, 1], n, p=[0.3, 0.7]),
    "promoted_last_5years": np.random.choice([0, 1], n, p=[0.5, 0.5]),
    "salary_level":         np.random.choice([1], n),
})

# ── 3. Rapport Evidently ──────────────────────────────────
report = Report(metrics=[DataDriftPreset(drift_share=0.2)])
report.run(reference_data=ref_df, current_data=prod_df)
report.save_html("monitoring_report.html")

# ── 4. Résumé terminal ────────────────────────────────────
result = report.as_dict()
drift_info = result["metrics"][0]["result"]
print(f"\n📊 Drift détecté      : {drift_info['dataset_drift']}")
print(f"📈 Colonnes driftées  : {drift_info['number_of_drifted_columns']} / {drift_info['number_of_columns']}")
print(f"📉 Share of drift     : {drift_info['share_of_drifted_columns']:.2%}")
print("\n✅ Rapport généré : monitoring_report.html")