# Subscription Value Auditor

## 1. Project Overview

Subscription Value Auditor is a Machine Learning project designed to analyse subscription spending and user behaviour.

The project helps identify unused subscriptions, calculate wasted spending, measure subscription utilisation and predict potential subscription churn.

It focuses on Indian subscription services, realistic user behaviour and INR-based billing.

## 2. Project Objectives

- Analyse monthly and annual subscription expenses.
- Identify unused and underutilised subscriptions.
- Calculate wasted subscription spending.
- Analyse user behaviour across different devices and profiles.
- Compare subscription costs with actual usage.
- Predict potential subscription churn.
- Segment users based on subscription behaviour.
- Provide data-driven subscription value recommendations.

## 3. Dataset Description

The project uses two types of datasets:

### A. Indian Synthetic Multi-User Dataset

The main dataset is generated using Python, NumPy and Pandas.

It simulates multiple Indian users with different subscription plans, billing records and daily usage patterns over a 90-day period.

The synthetic dataset includes:

- Indian users with different age groups and city tiers.
- Multiple subscription services.
- Monthly and annual billing cycles.
- INR-based subscription prices.
- Different devices and user profiles.
- Regular, irregular and inactive usage behaviour.

### B. Real-Format Kaggle Dataset Demonstration

A Spotify Streaming History dataset from Kaggle will be used to demonstrate parsing and preprocessing of real-format streaming logs.

Dataset source:

https://www.kaggle.com/datasets/sgoutami/spotify-streaming-history

Important fields include:

- `ts` – Playback timestamp.
- `ms_played` – Duration played in milliseconds.
- `platform` – Device or platform used.

This dataset is used as a separate parsing demonstration and not as the main Indian multi-user billing dataset.

## 4. Main Dataset Files

| Dataset | Description |
|---|---|
| users.csv | User demographic and location information |
| subscriptions.csv | Subscription ownership and plan details |
| daily_usage.csv | Initial daily subscription usage data |
| billing.csv | Payment and billing information |
| usage_logs.csv | Detailed daily usage and activity records |

### Planned Billing Columns

- billing_id
- subscription_id
- user_id
- service
- plan_name
- plan_category
- billing_cycle
- amount_inr
- billing_date
- payment_status
- auto_renew

### Planned Usage Log Columns

- log_id
- subscription_id
- user_id
- date
- service
- plan_category
- device_type
- profile_name
- usage_minutes
- session_count
- is_active
- storage_used_gb

## 5. Subscription Plans and Categories

The project includes seven Indian subscription services.

| Service | Selected Plan | Reference Price | Billing Cycle |
|---|---|---:|---|
| Netflix | Mobile | ₹149 | Monthly |
| JioHotstar | Super | ₹149 | Monthly |
| Amazon Prime | Prime | ₹1,499 | Annual |
| Spotify | Standard | ₹139 | Monthly |
| Google One | Basic 100 GB | ₹1,499 | Annual |
| YouTube Premium | Individual | ₹149 | Monthly |
| cult.fit | ELITE | ₹17,250 | Annual |

Prices are reference values and may vary based on location, promotions and provider pricing changes.

### Time-Based Subscriptions

These subscriptions are evaluated using activity and usage duration.

- Netflix
- JioHotstar
- Amazon Prime
- Spotify
- YouTube Premium
- cult.fit

### Utility-Based Subscriptions

These subscriptions provide storage or other ongoing utility benefits.

- Google One

Utility subscriptions will be evaluated using relevant resource utilisation, such as storage consumption, rather than viewing minutes.

## 6. Important Dataset Features

### Device Type

Records the device used by the user.

Possible values:

- Mobile
- Desktop
- Laptop
- Smart TV
- Tablet

### Profile Name

Identifies the individual profile using a subscription.

Examples:

- Rahul
- Priya
- Family
- Kids
- Personal

### Plan Category

Classifies subscriptions into:

- Time
- Utility

## 7. Edge Cases

The synthetic dataset will include realistic situations such as:

1. Zero-usage subscriptions.
2. Very low subscription usage.
3. Unusually high usage.
4. Seasonal usage bursts during IPL.
5. Annual subscription payments.
6. Failed and successful payments.
7. Multiple profiles sharing subscriptions.
8. Zombie subscriptions with recurring payments but no usage.

### Data Handling Rules

- Zero usage does not automatically mean cancellation.
- Failed payments must not count as successful spending.
- Annual payments must be converted to monthly equivalents when comparing monthly costs.
- Missing usage records must be distinguished from actual zero usage.
- Shared subscriptions must track individual profiles.
- Utility subscriptions must not be evaluated using viewing minutes.
- Seasonal usage increases must not automatically be treated as anomalies.
- Churn prediction must avoid future-data leakage.

## 8. Technology Stack

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## 9. Machine Learning Approach

The planned Machine Learning techniques include:

### Exploratory Data Analysis

Understand spending patterns, user behaviour and subscription utilisation.

### Logistic Regression

Predict potential subscription churn using historical user behaviour.

### K-Means Clustering

Group users based on their subscription usage and spending patterns.

### Feature Engineering

Create useful features such as:

- Monthly subscription spending.
- Average daily usage.
- Cost per usage hour.
- Usage frequency.
- Days since last usage.
- Subscription utilisation percentage.

### Subscription Value Analysis

Identify subscriptions that provide low value compared with their cost.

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
- [ ] Feature engineering
- [ ] Machine Learning model development
- [ ] Model evaluation
- [ ] Subscription value recommendations

## 13. Expected Outcome

The final project aims to provide an intelligent subscription auditing system that analyses user spending, identifies potentially wasted subscription expenses, understands usage behaviour and predicts potential subscription churn using Machine Learning.