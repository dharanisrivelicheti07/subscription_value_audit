# Subscription & OTT Cost-Per-Hour Value Auditor

An end-to-end data analytics, statistical testing, and interpretable machine learning project that audits digital subscriptions by **effective ₹-per-hour used** rather than sticker price alone, detects fading usage habits before renewal, and recommends **Keep**, **Downgrade**, **Pause**, or **Cancel** actions.

---

## 1. Problem Statement & Core Idea

Recurring auto-debits across video OTT platforms, music streaming, fitness memberships, and cloud storage often continue long after active usage drops. Standard personal finance trackers only report *how much money was spent*—they do not measure whether the subscriber received value for that spend.

**Subscription & OTT Cost-Per-Hour Value Auditor** bridges this gap by combining billing history with granular daily usage logs to:

- **Measure Realized Value (`cost_per_hour_inr`):** Normalizes monthly and annual billing cycles into a monthly rupee equivalent and divides by actual monthly hours consumed.
- **Separate Time-Based vs. Utility Plans:** Evaluates cloud storage (`Google One`) by storage capacity utilization (`%` of `100 GB`, `200 GB`, or `2 TB`) rather than screen watch time, preventing false cancellation flags on passive backup services.
- **Detect Hidden Plan Overpayment:** Identifies users paying for expensive multi-screen TV tiers (`screen_limit >= 2`) who stream `>= 90%` of the time on Mobile or Tablet devices.
- **Predict Abandonment Before Renewal:** Uses statistical trend slopes and L2-regularized Logistic Regression to flag high-risk subscriptions ahead of their next billing date.

---

## 2. End-to-End Pipeline Architecture

```text
[Raw Data Layer: data/raw/]
  ├── plan_catalog.csv (19 Indian tiers across 7 services)
  ├── users.csv, subscriptions.csv, billing.csv, usage_logs.csv (Synthetic 90-day multi-user cohort)
  └── spotify_history.csv (Real-world external streaming log)
          │
          ▼
[Stage 1: Ingestion & Standardization]  ──►  kaggle_spotify_standardized.csv
          │
          ▼
[Stage 2: Feature Engineering & SciPy Diagnostics]
  ├── Exclude failed payments; compute monthly equivalent ₹ & effective ₹/hour (0.5 hr floor)
  ├── Engineer 13-week idle streaks (< 60 mins/week), weekend ratios, and mobile share
  ├── Compute 90-day usage-decay slopes (linregress) & Chi-Square independence test
  └── Export: data/processed/subscription_features.csv
          │
          ▼
[Stage 3: Interpretable ML & Decision Engine]
  ├── Logistic Regression ──► Abandonment risk probability before next renewal
  ├── K-Means (k = 3)     ──► Daily Essential | Weekend Occasional | Zombie Drain
  ├── Decision Rules      ──► Keep | Downgrade | Pause / Review | Cancel + ₹ Savings
  └── Export: data/processed/subscription_audit_results.csv & value_vs_spend_bubble.png
          │
          ▼
[Stage 4: Executive Reporting]
  └── Export: data/processed/user_audit_summary.csv & savings_by_service_and_action.png
```

---

## 3. Repository Structure

```text
Subscription_Analytics/
├── data/
│   ├── raw/
│   │   ├── .gitkeep
│   │   ├── plan_catalog.csv                  # Reference catalog of 19 Indian plans (7 services)
│   │   ├── users.csv                         # 1,000 synthetic users with demographics & archetypes
│   │   ├── subscriptions.csv                 # Subscription assignments, cycles & target labels
│   │   ├── billing.csv                       # Invoice records, payment status & auto-renew flags
│   │   ├── usage_logs.csv                    # 90-day daily usage, device, profile & storage logs
│   │   └── spotify_history.csv               # External Spotify streaming history input
│   └── processed/
│       ├── kaggle_spotify_standardized.csv   # Standardized real-world Spotify logs
│       ├── subscription_features.csv         # Subscription-level engineered features & slopes
│       ├── subscription_audit_results.csv    # Risk scores, clusters & action recommendations
│       └── user_audit_summary.csv            # Per-user monthly & annual recoverable savings
├── notebooks/
│   ├── data_generation.ipynb                 # Synthetic dataset generation & schema validation
│   ├── 02_kaggle_spotify_demo.ipynb          # External Spotify log parser & value audit demo
│   ├── 03_feature_engineering_and_stats.ipynb # Value metrics, streaks, decay slope & Chi-Square
│   ├── 04_ml_segmentation_and_audit.ipynb    # Logistic Regression, K-Means, bubble plot & rules
│   └── 05_executive_summary_and_report.ipynb # Per-user roll-up, executive charts & walkthrough
├── reports/
│   └── figures/
│       ├── value_vs_spend_bubble.png         # Monthly Fee vs. Hours Used (size = ₹/hour)
│       └── savings_by_service_and_action.png # Recoverable savings by service & action counts
├── src/
│   └── generate_data.py                      # Reproducible multi-archetype data generator
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 4. Indian Subscription Catalog & User Archetypes

### 4.1 Pricing & Tier Catalog (`data/raw/plan_catalog.csv`)

The project models **19 realistic Indian subscription tiers** across **7 major services**, capturing both Monthly and Annual billing cycles as well as Time-based vs. Utility categories:

| Service | Plan Name | Category | Billing Cycle | Price (₹) | Screen Limit | Profile Limit |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Netflix** | Mobile | Time | Monthly | ₹149 | 1 | 1 |
| **Netflix** | Basic | Time | Monthly | ₹199 | 1 | 5 |
| **Netflix** | Standard | Time | Monthly | ₹499 | 2 | 5 |
| **Netflix** | Premium | Time | Monthly | ₹649 | 4 | 5 |
| **JioHotstar** | Mobile | Time | Monthly | ₹149 | 1 | 1 |
| **JioHotstar** | Super | Time | Monthly | ₹299 | 2 | 4 |
| **JioHotstar** | Premium | Time | Monthly | ₹299 | 4 | 4 |
| **Amazon Prime** | Monthly | Time | Monthly | ₹299 | 3 | 6 |
| **Amazon Prime** | Annual | Time | Annual | ₹1,499 | 3 | 6 |
| **Spotify** | Individual | Time | Monthly | ₹139 | 1 | 1 |
| **Spotify** | Duo | Time | Monthly | ₹179 | 2 | 2 |
| **Spotify** | Family | Time | Monthly | ₹229 | 6 | 6 |
| **Google One** | Basic 100GB | Utility | Annual | ₹1,300 | 0 | 1 |
| **Google One** | Standard 200GB | Utility | Annual | ₹2,100 | 0 | 5 |
| **Google One** | Premium 2TB | Utility | Annual | ₹6,500 | 0 | 5 |
| **YouTube Premium** | Individual | Time | Monthly | ₹149 | 1 | 1 |
| **YouTube Premium** | Family | Time | Monthly | ₹299 | 6 | 6 |
| **cult.fit** | Monthly | Time | Monthly | ₹2,500 | 1 | 1 |
| **cult.fit** | Annual | Time | Annual | ₹15,000 | 1 | 1 |

### 4.2 Simulated Behavioral Archetypes (`1,000` Users, `90` Days)

To reflect real subscriber behavior across Tier 1, Tier 2, and Tier 3 Indian cities, synthetic users are assigned one of five behavioral profiles across a 90-day window (`2026-09-01` to `2026-11-29`):

| Archetype | Share | Behavioral Pattern |
| :--- | :---: | :--- |
| **`daily_essential`** | 32% | Consistent daily usage across weekdays and weekends (~78–85% active days). |
| **`weekend_occasional`** | 20% | Minimal weekday activity (~6%), concentrated heavily on Saturdays and Sundays (~82%). |
| **`fading_habit`** | 20% | Strong initial engagement in Month 1 that decays steadily toward zero by Month 3. |
| **`seasonal_burst`** | 13% | Low baseline usage punctuated by intense 10-day event spikes (e.g., IPL cricket tournaments). |
| **`zombie_drain`** | 15% | Recurring auto-renewals with near-zero engagement across the 90-day window. |

---

## 5. Data Dictionary

### Raw Tables (`data/raw/`)
- **`users.csv`**: `user_id`, `age`, `city_tier`, `behavior_archetype`
- **`subscriptions.csv`**: `subscription_id`, `user_id`, `service`, `plan_name`, `plan_category`, `billing_cycle`, `price_inr`, `monthly_equivalent_inr`, `next_billing_date`, `auto_renew`, `failed_payment_count`, `low_usage_next_cycle`
- **`billing.csv`**: `billing_id`, `subscription_id`, `user_id`, `service`, `plan_name`, `plan_category`, `billing_cycle`, `amount_inr`, `billing_date`, `next_billing_date`, `payment_status` (`Success` / `Failed`, ~5% failure rate), `auto_renew`
- **`usage_logs.csv`**: `log_id`, `subscription_id`, `user_id`, `date`, `service`, `plan_category`, `device_type`, `profile_name`, `usage_minutes`, `session_count`, `is_active`, `storage_used_gb`

### Processed & Output Tables (`data/processed/`)
- **`kaggle_spotify_standardized.csv`**: External Spotify playback logs (`ts`, `ms_played`, `platform`) aggregated to daily device-level records matching the exact 12-column schema of `usage_logs.csv`.
- **`subscription_features.csv`**: One row per subscription combining realized spend, effective ₹-per-hour, storage utilization `%`, consecutive low-activity weeks, weekend share, mobile share, overpaid screen flag, and 90-day decay slope.
- **`subscription_audit_results.csv`**: Extends `subscription_features.csv` with `abandonment_risk_prob`, `usage_segment`, `recommended_action`, and `estimated_monthly_savings_inr`.
- **`user_audit_summary.csv`**: User-level roll-up containing `total_subscriptions`, `current_monthly_spend_inr`, `monthly_savings_inr`, `optimized_monthly_spend_inr`, `annual_savings_inr`, `savings_pct`, and action counts.

---

## 6. Feature Engineering & Statistical Diagnostics

### 6.1 Domain-Specific Feature Definitions
1. **Realized Spend Filtering:** Excludes failed billing attempts (`payment_status == "Failed"`) so uncollected invoices never distort actual expenditure.
2. **Monthly Cost Normalization:** Converts annual plans into monthly equivalents (`price_inr / 12`) for fair cross-plan comparison.
3. **Effective Cost-Per-Hour (`cost_per_hour_inr`):**
   $$\text{Cost Per Hour (₹)} = \frac{\text{Monthly Equivalent Fee (₹)}}{\max(\text{Avg Monthly Hours},\ 0.5)}$$
   Applying a `0.5`-hour denominator floor prevents division-by-zero errors on inactive zombie plans while keeping unused subscriptions visibly expensive.
4. **Utility Storage Utilization (`storage_utilization_pct`):** For `Google One`, divides peak `storage_used_gb` by plan capacity (`100`, `200`, or `2048` GB).
5. **Consecutive Idle Streak (`max_consecutive_low_weeks`):** Groups the 90-day window into 13 weekly buckets and measures the longest streak of consecutive weeks with `< 60` minutes of usage.
6. **Weekend Concentration (`weekend_usage_ratio` & `is_weekend_only`):** Computes Saturday + Sunday minutes divided by total 90-day minutes, flagging subscriptions where `weekend_usage_ratio >= 0.70`.
7. **Overpaid Multi-Screen Tier (`is_overpaid_screen_tier`):** Flags plans with `screen_limit >= 2` and `avg_monthly_hours >= 5.0` where `>= 90%` of watch time occurs on `Mobile` or `Tablet`.

### 6.2 Statistical Tests (`SciPy`)
- **90-Day Usage-Decay Slope (`scipy.stats.linregress`):** Fits a linear regression across each subscription's 13 weekly minute totals (`week_idx` `0` to `12`). Negative slopes identify fading habits well before total 90-day hours drop to zero.
- **Chi-Square Test of Independence (`scipy.stats.chi2_contingency`):** Tests whether `is_weekend_only` usage is statistically associated with `low_usage_next_cycle` on time-based plans ($\chi^2 = \text{<insert\_chi2>}$, $p = \text{<insert\_p\_value>}$).

---

## 7. Machine Learning & Action Recommendation Engine

### 7.1 Models & Design Rationale
Rather than opaque deep learning models, this system uses interpretable statistical and classical ML techniques implemented cleanly in `NumPy` and `SciPy` so every recommendation can be explained to a subscriber:

- **Abandonment Risk Classifier (L2-Regularized Logistic Regression):**
  - Trained on Z-score standardized features (`monthly_equivalent_inr`, `avg_monthly_hours`, `cost_per_hour_inr`, `max_consecutive_low_weeks`, `weekend_usage_ratio`, `usage_decay_slope`, `failed_payment_count`) using a 75/25 stratified split (`Test ROC-AUC = <insert_roc_auc>`).
  - Outputs calibrated `abandonment_risk_prob` scores (`0.0` to `1.0`) ahead of `next_billing_date`.
- **Behavioral Habit Segmentation (K-Means, $k = 3$):**
  - Clusters standardized time-based subscriptions (`Silhouette Score = <insert_silhouette>`) and maps cluster centroids programmatically into **Daily Essential**, **Weekend Occasional**, and **Zombie Drain**.

### 7.2 Action Recommendation Rules

| Plan Category | Trigger Condition | Recommended Action | Monthly Savings Formula |
| :--- | :--- | :--- | :--- |
| **Utility** (`Google One`) | Storage used `< 15%` of plan limit | `Cancel (Free 15GB Google Tier Sufficient)` | `100%` of monthly equivalent fee |
| **Utility** (`Google One`) | Storage `< 40%` and tier above `Basic 100GB` | `Downgrade to Basic 100GB` | `Current monthly fee − ₹108.33` |
| **Time** | `Zombie Drain` segment OR `abandonment_risk_prob >= 0.65` | `Cancel` | `100%` of monthly equivalent fee |
| **Time** | `is_overpaid_screen_tier == 1` | `Downgrade to Mobile Tier` | `max(Current monthly fee − ₹149, 0)` |
| **Time** | `Weekend Occasional` AND `abandonment_risk_prob >= 0.40` | `Pause / Review Before Renewal` | Flagged for manual review (`₹0` auto-cut) |
| **All** | Healthy engagement / high storage utilization | `Keep` | `₹0` |

---

## 8. Key Results & Visual Insights

- **Total Subscriptions Audited:** `<insert_total_subs>` across `1,000` users
- **Current Portfolio Monthly Spend:** `₹<insert_total_spend>`
- **Recoverable Monthly Savings:** `₹<insert_monthly_savings>` (`₹<insert_annual_savings>/year`)
- **Affected Users:** `<insert_affected_users>` / `1,000` users have at least one actionable downgrade or cancellation opportunity

### Generated Figures (`reports/figures/`)
1. **`value_vs_spend_bubble.png`:** Plots *Average Monthly Usage (Hours)* against *Monthly Equivalent Fee (₹)* with bubble size proportional to *effective ₹/hour* and color-coded by K-Means segment—isolating expensive, barely used subscriptions in the upper-left corner.
2. **`savings_by_service_and_action.png`:** Two-panel executive summary showing recoverable monthly rupees per service alongside the portfolio-wide breakdown of `Keep`, `Cancel`, `Downgrade`, and `Pause` recommendations.

---

## 9. Setup & How to Run

### Prerequisites
- Python 3.10+
- Virtual environment (`venv`)

### Installation & Execution
```bash
# 1. Clone the repository and enter the project directory
git clone [https://github.com/dharanisrivelicheti07/subscription_value_audit.git](https://github.com/dharanisrivelicheti07/subscription_value_audit.git)
cd subscription_value_audit

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate clean synthetic datasets in data/raw/
python src/generate_data.py
```

After generating the raw files, run the Jupyter notebooks inside `notebooks/` in sequential order:
1. `02_kaggle_spotify_demo.ipynb` — Standardizes `data/raw/spotify_history.csv` into `data/processed/kaggle_spotify_standardized.csv`.
2. `03_feature_engineering_and_stats.ipynb` — Builds `data/processed/subscription_features.csv` and runs decay-slope & Chi-Square diagnostics.
3. `04_ml_segmentation_and_audit.ipynb` — Trains Logistic Regression & K-Means, saves `value_vs_spend_bubble.png`, and exports `data/processed/subscription_audit_results.csv`.
4. `05_executive_summary_and_report.ipynb` — Generates `data/processed/user_audit_summary.csv` and `savings_by_service_and_action.png`.

---

## 10. Assumptions & Limitations

- **Synthetic Primary Cohort:** The 1,000-user multi-service dataset is synthetically generated to simulate realistic Indian pricing, payment failures, and behavioral archetypes without exposing private user data.
- **Simulated Renewal Outcomes:** `low_usage_next_cycle` models behavioral abandonment likelihood based on usage decay, idle streaks, and weekend concentration rather than confirmed provider cancellation receipts.
- **Proxy Savings Estimates:** Estimated savings assume frictionless plan downgrades or cancellations prior to the next billing cycle and do not account for mid-cycle prorated refunds or bundled telecom offers.

---

## 11. Project Status

- [x] Project workspace, virtual environment, and GitHub repository setup
- [x] 19-plan Indian subscription catalog (`plan_catalog.csv`) across 7 services
- [x] Reproducible multi-archetype synthetic data generator (`src/generate_data.py`)
- [x] External Kaggle Spotify streaming log standardization pipeline
- [x] Feature engineering (effective ₹/hr, idle streaks, weekend share, overpaid screen detection)
- [x] Statistical diagnostics (90-day linear decay slope & Chi-Square independence test)
- [x] Interpretable ML pipeline (Logistic Regression risk model & K-Means $k = 3$ segmentation)
- [x] Rule-based recommendation engine, visual bubble plots, and per-user executive savings report.