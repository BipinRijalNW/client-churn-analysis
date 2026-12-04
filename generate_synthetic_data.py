"""Generate the synthetic client dataset used in this repository.

The original dataset from the internship (500 anonymized client records
extracted from the company CRM) is proprietary and is not included here.
This script generates a synthetic replacement with:

  * the same schema (8 columns, 500 rows),
  * similar distributions (industries, service packages, contract values,
    ratings, overall churn near 19%),
  * the same data-quality problems the real file had — industry label typos,
    missing numeric values, and contract dates in three mixed formats —
    so the cleaning steps in the notebook do genuine work,
  * the same headline pattern: clients with no early support ticket churn
    at a far higher rate than engaged clients.

The generator is seeded (numpy default_rng(42)) and deterministic: the same
CSV is produced on every run.

Usage:
    python generate_synthetic_data.py
Writes:
    data/synthetic_clients_weblink_nepal.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CLIENTS = 500
OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "synthetic_clients_weblink_nepal.csv"

rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- industries
INDUSTRIES = [
    ("E-commerce", 0.14),
    ("Restaurants & Food Delivery", 0.14),
    ("Travel & Tourism", 0.11),
    ("Healthcare", 0.10),
    ("Real Estate", 0.10),
    ("Education", 0.10),
    ("News & Media", 0.09),
    ("Hospitality", 0.08),
    ("Transportation", 0.08),
    ("NGOs & Nonprofits", 0.06),
]
industry_names = [name for name, _ in INDUSTRIES]
industry_weights = np.array([weight for _, weight in INDUSTRIES])

# Mild industry-level churn modulation (secondary to the engagement effect).
INDUSTRY_CHURN_FACTOR = {
    "Transportation": 1.5,
    "Healthcare": 1.3,
    "Real Estate": 1.3,
    "NGOs & Nonprofits": 0.6,
}

# The typo variants the real file contained; the notebook's cleaning maps
# these back to the canonical categories.
TYPO_VARIANTS = {
    "E-commerce": ["ecommerce", "E-comm"],
    "Restaurants & Food Delivery": ["Restaurante"],
    "Travel & Tourism": ["Travel"],
}

# ------------------------------------------------------------ service package
PACKAGES = [("Basic Web Design", 0.42), ("E-commerce Pro", 0.28), ("Full Digital Marketing", 0.30)]
package_names = [name for name, _ in PACKAGES]
package_weights = np.array([weight for _, weight in PACKAGES])

# ---------------------------------------------------------------------- rows
industry = rng.choice(industry_names, size=N_CLIENTS, p=industry_weights)
service_package = rng.choice(package_names, size=N_CLIENTS, p=package_weights)

# Re-introduce the label typos so the standardization step has real work.
typo_mask = rng.random(N_CLIENTS) < 0.12
for i in np.where(typo_mask)[0]:
    variants = TYPO_VARIANTS.get(industry[i])
    if variants:
        industry[i] = variants[rng.integers(len(variants))]

# Contract values: right-skewed around a median near 260,000 NPR, 25 missing.
contract_value = rng.lognormal(mean=np.log(260_000), sigma=0.35, size=N_CLIENTS).round()
missing_value_idx = rng.choice(N_CLIENTS, size=25, replace=False)

# Ratings 1-5, favouring 3-4, 75 missing.
rating = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=N_CLIENTS, p=[0.06, 0.12, 0.42, 0.28, 0.12])
missing_rating_idx = rng.choice(N_CLIENTS, size=75, replace=False)

# Contract dates across 2023, rendered in three different formats.
day_offsets = rng.integers(0, 365, size=N_CLIENTS)
dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(day_offsets, unit="D")
FORMATS = ["%d-%m-%Y", "%b %d, %Y", "%m/%d/%Y"]
format_idx = rng.choice([0, 1, 2], size=N_CLIENTS, p=[0.5, 0.3, 0.2])
contract_start = [d.strftime(FORMATS[f]) for d, f in zip(dates, format_idx)]

# ------------------------------------------- early engagement drives churn
# ~11% of clients never submit a ticket in their first three months.
unengaged_mask = rng.random(N_CLIENTS) < 0.11
tickets = np.where(unengaged_mask, 0, rng.poisson(3.0, size=N_CLIENTS) + 1)

churn_prob = np.where(unengaged_mask, 0.71, 0.082)
for name, factor in INDUSTRY_CHURN_FACTOR.items():
    churn_prob = np.where(industry == name, churn_prob * factor, churn_prob)
churn_prob = np.clip(churn_prob, 0.02, 0.95)
churn = rng.random(N_CLIENTS) < churn_prob

# ------------------------------------------------------------------- assemble
df = pd.DataFrame(
    {
        "ClientID": np.arange(1, N_CLIENTS + 1),
        "ClientIndustry": industry,
        "ServicePackage": service_package,
        "ContractValue_NPR": contract_value.astype(float),
        "ContractStartDate": contract_start,
        "SupportTickets_First3Months": tickets,
        "ClientRating_OutOf_5": rating.astype(float),
        "ChurnStatus": churn.astype(int),
    }
)
df.loc[missing_value_idx, "ContractValue_NPR"] = np.nan
df.loc[missing_rating_idx, "ClientRating_OutOf_5"] = np.nan

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

# ------------------------------------------------------------------ summary
engaged = df["SupportTickets_First3Months"] > 0
summary = pd.DataFrame(
    {
        "clients": [engaged.sum(), (~engaged).sum(), len(df)],
        "churn_rate": [
            df.loc[engaged, "ChurnStatus"].mean() * 100,
            df.loc[~engaged, "ChurnStatus"].mean() * 100,
            df["ChurnStatus"].mean() * 100,
        ],
    },
    index=["Engaged (1+ tickets)", "Unengaged (0 tickets)", "Overall"],
)
print(f"Wrote {OUTPUT_PATH}  ({len(df)} rows)")
print(summary.to_string(float_format=lambda x: f"{x:.2f}%"))
