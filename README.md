# Subscription Value Auditor

## 1. Project Overview

**Subscription Value Auditor** is a data analytics and machine learning project designed to analyse users' subscription spending and usage behaviour.

The project aims to identify underused subscriptions, estimate potential wasted spending, analyse customer churn risk, segment users based on their behaviour, and provide recommendations to optimize subscription expenses.

The project uses Python, Pandas, NumPy, Matplotlib and Machine Learning techniques.

## 2. Problem Statement

People often subscribe to multiple digital services but do not use all of them regularly. This can lead to unnecessary recurring expenses and wasted money.

The Subscription Value Auditor aims to solve this problem by analysing subscription billing records and usage patterns to:

- Identify subscriptions with low usage.
- Analyse monthly subscription expenses.
- Detect potential subscription churn risk.
- Understand different user behaviour patterns.
- Recommend ways to optimize subscription spending.

## 3. Project Objectives

- Generate and analyse subscription datasets.
- Understand user subscription behaviour.
- Calculate spending across different services.
- Identify underused subscriptions.
- Analyse simulated churn risk.
- Perform user segmentation using clustering.
- Develop machine learning models.
- Build a dashboard to present analytical insights.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations and data generation |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| SciPy | Statistical analysis |
| Scikit-learn | Machine learning |
| Jupyter Notebook | Development and experimentation |
| Git and GitHub | Version control |

## 5. Project Structure

```text
Subscription_Analytics/
│
├── data/
│   ├── raw/
│   │   └── Original external datasets
│   │
│   └── processed/
│       ├── users.csv
│       ├── subscriptions.csv
│       ├── daily_usage.csv
│       ├── plan_catalog.csv
│       ├── billing.csv
│       └── usage_logs.csv
│
├── notebooks/
│   └── data_generation.ipynb
│
├── src/
│   └── Source code for future modules
│
├── .gitignore
├── README.md
└── .venv/
```

## 6. Dataset Description

The project currently contains six processed CSV datasets.

### 6.1 users.csv

Contains user demographic information and behaviour categories.

Columns:
- `user_id`
- `age`
- `city_tier`
- `behavior_archetype`

### 6.2 subscriptions.csv

Contains subscription information, monthly fees and simulated churn-risk labels.

Columns:
- `subscription_id`
- `user_id`
- `service`
- `monthly_fee`
- `last_30_usage`
- `churned`
- `low_usage_next_cycle`
- `churn_risk_score`
- `previous_active_days`
- `recent_active_days`
- `failed_payment_count`

### 6.3 plan_catalog.csv

Contains the available subscription plans and their characteristics.

Columns:
- `service`
- `plan_name`
- `plan_category`
- `billing_cycle`
- `price_inr`
- `screen_limit`
- `profile_limit`

### 6.4 billing.csv

Contains simulated subscription billing and payment information.

Columns:
- `billing_id`
- `subscription_id`
- `user_id`
- `service`
- `plan_name`
- `plan_category`
- `billing_cycle`
- `amount_inr`
- `billing_date`
- `payment_status`
- `next_billing_date`
- `auto_renew`

### 6.5 usage_logs.csv

Contains daily subscription usage information over a 90-day period.

Columns:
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

### 6.6 daily_usage.csv

An additional daily usage dataset retained from the initial data-generation stage. It is kept separate from the newer, more detailed `usage_logs.csv` dataset to avoid duplicate usage analysis.

## 7. Subscription Services

The synthetic dataset covers six services:

- Netflix
- JioHotstar
- Amazon Prime
- Spotify
- Google One
- cult.fit

The project uses two plan categories:

- **Time:** Streaming, music and fitness subscriptions.
- **Utility:** Cloud storage services such as Google One.

Both monthly and annual billing cycles are represented where applicable.

## 8. User Behaviour Archetypes

Users are assigned one of five synthetic behaviour categories:

| Behaviour | Description |
|---|---|
| daily_essential | Users who regularly use their subscriptions |
| weekend_occasional | Users who mainly use subscriptions on weekends |
| fading_habit | Users whose usage gradually decreases |
| seasonal_burst | Users who increase usage during specific periods |
| zombie_drain | Users who rarely use their subscriptions |

These categories help analyse differences in subscription usage behaviour.

## 9. Data Generation Methodology

The initial datasets are generated using Python, NumPy and Pandas.

The data-generation process includes:

1. Creating 1,000 synthetic users.
2. Assigning behaviour archetypes.
3. Generating 2,037 subscription records.
4. Creating a catalogue of 19 subscription plans.
5. Generating billing and payment records.
6. Simulating 90 days of subscription usage.
7. Generating rule-based churn-risk and low-usage labels.

The billing and usage datasets are connected through subscription and user identifiers.

## 10. Exploratory Data Analysis (EDA)

Initial exploratory analysis has been performed to understand subscription distribution, spending, usage and churn risk.

### Key Findings

**Subscription Distribution**
- JioHotstar has the highest number of subscriptions (350).
- Google One has the lowest number of subscriptions (329).

**Subscription Spending**
- cult.fit contributes the highest total monthly subscription spending.
- cult.fit also has the highest average monthly fee in the synthetic subscription records.

**Usage Analysis**
- JioHotstar has the highest average daily usage among the services.
- Active usage percentages are approximately 47–49% across services.

**Underused Subscriptions**
- Underused subscriptions are defined as subscriptions with five or fewer active days in the recent 30-day period.
- 562 subscriptions meet this definition.
- Their associated monthly subscription fees total ₹1,71,606.

**Churn Risk Analysis**
- 214 subscriptions are classified as high risk.
- This represents approximately 10.51% of all subscriptions.
- Google One has the highest high-risk percentage among the services.

**Google One Storage Analysis**
- Average storage consumption: 96.60 GB.
- Median storage consumption: 95.43 GB.
- Minimum storage consumption: 9.94 GB.
- Maximum storage consumption: 180.26 GB.

## 11. Important Data Assumptions and Limitations

- The main datasets are synthetically generated for educational and analytical purposes.
- Subscription fees are illustrative values based on the initial synthetic dataset and are not verified current provider prices.
- Churn labels are generated using rule-based risk scoring. They do not represent actual customer cancellations.
- `low_usage_next_cycle` is a simulated proxy label, not a confirmed future usage outcome.
- Google One is a utility service, so storage consumption is analysed separately from usage minutes.
- Underused subscription spending represents associated recurring fees, not guaranteed savings.
- The `usage_logs.csv` dataset is the primary source for the current 90-day usage analysis.

## 12. Future Scope

The upcoming development stages include:

1. Feature engineering.
2. Data preprocessing.
3. Churn prediction using classification algorithms.
4. User segmentation using clustering algorithms.
5. Subscription optimization recommendations.
6. Interactive dashboard development.

The final objective is to create a data-driven system that helps users understand their subscription habits and make better spending decisions.

## 13. Project Status

**Completed:**
- Project setup and folder structure.
- Synthetic dataset generation.
- Subscription plan catalogue.
- Billing and usage-log generation.
- Simulated churn-risk labels.
- Dataset validation.
- Initial exploratory data analysis.

**Upcoming:**
- Feature engineering and preprocessing.
- Machine learning model development.
- User segmentation.
- Recommendation system.
- Dashboard development.

---

**Project Name:** Subscription Value Auditor  
**Domain:** Data Analytics and Machine Learning  
**Language:** Python