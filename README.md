# Subscription Value Auditor

## 1. Project Overview

Subscription Value Auditor is a Machine Learning and statistical analytics project designed to audit subscription spending and user behaviour.

Instead of acting like a basic expense tracker, it combines billing history with watch and usage logs to measure **effective cost-per-hour**, identify wasted spending, flag low-usage risk before the next auto-renewal date, and recommend actionable decisions (Keep, Downgrade, Pause, or Cancel).

It focuses on Indian subscription services, realistic user behaviour, and INR-based billing.

## 2. Project Objectives

- Analyse monthly and annual subscription expenses normalized to monthly INR equivalents.
- Identify unused, underutilised, and overpaid-tier subscriptions.
- Calculate effective cost-per-hour (₹/hour) and wasted subscription spending.
- Analyse user behaviour across different devices and shared profiles.
- Measure 90-day usage-decay slopes and test whether weekend-only usage signals upcoming abandonment.
- Predict low-usage risk before the next auto-renewal date.
- Segment subscription plans into **Daily Essential**, **Weekend Occasional**, and **Zombie Drain**.
- Visualize wasted subscriptions clearly using a Matplotlib bubble scatter plot.

## 3. Dataset Description

The project uses two types of datasets:

### A. Indian Synthetic Multi-User Dataset

The main dataset is generated using Python, NumPy, and Pandas.

It simulates multiple Indian users with different subscription plans, billing records, and daily usage patterns over a 90-day period.

The synthetic dataset includes:

- Indian users with different age groups and city tiers.
- Multiple Indian subscription services and screen tiers.
- Monthly and annual billing cycles.
- INR-based subscription prices.
- Different devices and shared user profiles.
- Regular, weekend-only, seasonal, and inactive (zombie) usage behaviour.

### B. Real-Format Kaggle Dataset Demonstration

A Spotify Streaming History dataset from Kaggle is used to demonstrate parsing and preprocessing of real-format streaming logs.

Dataset source:

https://www.kaggle.com/datasets/sgoutami/spotify-streaming-history

Important fields include:

- `ts` – Playback timestamp.
- `ms_played` – Duration played in milliseconds.
- `platform` – Device or platform used.

This dataset is used as a separate real-format parsing demonstration and not as the main Indian multi-user billing dataset.

## 4. Main Dataset Files

| Dataset | Location | Description |
|---|---|---|
| `users.csv` | `data/raw/` | User demographic and location information |
| `subscriptions.csv` | `data/raw/` | Subscription ownership and plan details |
| `billing.csv` | `data/raw/` | Payment, billing cycle, and renewal information |
| `usage_logs.csv` | `data/raw/` | Raw session-level usage logs with device and profile details |
| `daily_usage.csv` | `data/processed/` | Cleaned daily usage rollup aggregated from `usage_logs.csv` |

### Planned Billing Columns

- `billing_id`
- `subscription_id`
- `user_id`
- `service`
- `plan_name`
- `plan_category`
- `billing_cycle`
- `amount_inr`
- `billing_date`
- `next_billing_date`
- `payment_status`
- `auto_renew`

### Planned Usage Log Columns

- `log_id`
- `subscription_id`
- `user_id`
- `date`
- `service`
- `plan_category`
- `device_type`
- `profile_name`
- `usage_minutes`
- `session_count`
- `is_active`
- `storage_used_gb`

## 5. Subscription Plans and Categories

The project includes seven Indian subscription services, including multiple Netflix screen tiers to support Smart TV usage, shared profiles, and tier-downgrade recommendations.

| Service | Selected Plan | Reference Price | Billing Cycle | Category |
|---|---|---:|---|---|
| Netflix | Mobile | ₹149 | Monthly | Time |
| Netflix | Standard (Multi-Screen) | ₹499 | Monthly | Time |
| Netflix | Premium (4K + TV) | ₹649 | Monthly | Time |
| JioHotstar | Super | ₹149 | Monthly | Time |
| Amazon Prime | Prime | ₹1,499 | Annual | Hybrid (Time + Utility) |
| Spotify | Standard | ₹139 | Monthly | Time |
| Google One | Basic 100 GB | ₹1,300 | Annual | Utility |
| YouTube Premium | Individual | ₹149 | Monthly | Time |
| cult.fit | ELITE | ₹17,250 | Annual | Time |

*Prices are reference values and may vary based on location, promotions, and provider pricing changes.*

### Time-Based Subscriptions

Evaluated using activity, watch/listening duration, and effective ₹-per-hour:

- Netflix (Mobile, Standard, Premium)
- JioHotstar
- Spotify
- YouTube Premium
- cult.fit

### Utility-Based & Hybrid Subscriptions

- **Google One (Utility):** Evaluated using storage consumption (`storage_used_gb`) rather than viewing minutes.
- **Amazon Prime (Hybrid):** Evaluated with a note for bundled shopping/delivery value alongside Prime Video watch hours.

## 6. Important Dataset Features

### Device Type

Records the device used by the user (also used to detect overpaid TV plans watched mostly on mobile):

- Mobile
- Desktop
- Laptop
- Smart TV
- Tablet

### Profile Name

Identifies the individual profile using a shared or personal subscription:

- Rahul
- Priya
- Family
- Kids
- Personal

### Plan Category

Classifies subscriptions into:

- `Time`
- `Utility`
- `Hybrid`

## 7. Edge Cases & Data Handling Rules

The synthetic dataset includes realistic edge cases:

1. Zero-usage subscriptions (0 hours logged in a billing cycle).
2. Very low subscription usage.
3. Unusually high usage.
4. Seasonal usage bursts (e.g., IPL on JioHotstar).
5. Annual subscription payments.
6. Failed and successful payments.
7. Multiple profiles sharing a single multi-screen subscription.
8. Zombie subscriptions with recurring payments and consecutive idle weeks.

### Data Handling Rules

- **Zero-hour division guard:** Apply a minimum-hours floor (e.g., $\max(\text{hours}, 0.25)$) or cap effective cost-per-hour at the monthly fee so 0-hour plans do not cause divide-by-zero errors.
- **Zero usage $\neq$ cancellation:** Zero usage flags high waste/risk, not automatic cancellation.
- **Failed payments:** Excluded from actual monthly spend totals.
- **Billing normalization:** Annual payments are converted to monthly INR equivalents when comparing monthly value.
- **Missing vs. zero usage:** Missing log entries are distinguished from genuine zero-activity days.
- **Shared accounts:** Usage is aggregated across all active profiles before declaring a household plan unused.
- **Utility plans:** Excluded from pure cost-per-hour penalties and evaluated on resource utilization.
- **Seasonal spikes:** Evaluated over a 90-day rolling window so seasonal bursts are not misclassified as anomalies.
- **No data leakage:** Chronological train-test splits are used so future usage never leaks into pre-renewal predictions.

## 8. Technology Stack

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## 9. Statistical & Machine Learning Approach

### Exploratory Data Analysis (EDA)

Understand spending patterns, device splits, profile usage, and overall subscription utilisation.

### Feature Engineering

Create value and behavioural features including:

- Normalized monthly subscription spending (₹).
- Effective cost-per-hour (₹/hour) with a minimum-hours floor.
- Consecutive low-activity weeks.
- 90-day usage-decay slope.
- Weekend-only usage ratio.
- Days since last usage and subscription utilisation percentage.

### Statistical Analysis (SciPy)

- **90-Day Usage-Decay Slopes:** Fit linear trend slopes across 12–13 weeks of activity to detect fading habits early.
- **Chi-Square Test of Independence:** Test whether weekend-only usage significantly correlates with upcoming subscription abandonment.

### Supervised Learning: Logistic Regression

Train a Logistic Regression classifier (with feature scaling via `StandardScaler`) to predict **low-usage risk before the next auto-renewal date**.

### Unsupervised Learning: K-Means Clustering ($k = 3$)

Segment active subscription plans into three interpretable tiers:

- **Daily Essential** – High hours, low ₹/hour, steady usage.
- **Weekend Occasional** – Moderate hours, concentrated on weekends.
- **Zombie Drain** – Low or zero hours, high ₹/hour, long idle streaks.

### Decision Visualization (Matplotlib)

Build a **bubble scatter plot** of **Monthly Fee (₹) vs. Hours Used**, sizing each bubble by **cost-per-hour (₹/hour)** so wasted subscriptions in the top-left quadrant stand out immediately.

## 10. Project Structure

```text
Subscription_Analytics/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── data_generation.ipynb
│
├── src/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 11. Data Sources and Limitations

- The main Indian multi-user dataset is synthetically generated.
- The Spotify Kaggle dataset is used for real-format log parsing demonstrations.
- Subscription prices are reference prices and may change.
- Synthetic data is intended for educational and experimental purposes.
- Machine Learning performance on synthetic data does not establish real-world predictive accuracy.

## 12. Project Progress

- [x] Workspace setup
- [x] Python virtual environment setup
- [x] Initial synthetic user dataset generation
- [x] Initial subscription dataset generation
- [x] Initial daily usage dataset generation
- [ ] Finalise billing and usage log schemas
- [ ] Complete subscription pricing reference
- [ ] Generate billing dataset
- [ ] Generate detailed usage logs
- [ ] Download and parse Kaggle streaming history
- [ ] Data cleaning and preprocessing
- [ ] Exploratory Data Analysis
- [ ] Statistical testing (90-day decay slopes & chi-square)
- [ ] Feature engineering
- [ ] Machine Learning model development (Logistic Regression & K-Means)
- [ ] Model evaluation & Matplotlib bubble scatter plot
- [ ] Subscription value recommendations

## 13. Expected Outcome

The final project delivers an end-to-end subscription auditing system that analyses INR spending, exposes wasted subscriptions visually, detects overpaid screen tiers, and predicts low-usage risk before auto-renewal using statistics and Machine Learning.