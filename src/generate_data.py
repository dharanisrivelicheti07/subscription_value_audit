
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

START_DATE = "2026-09-01"
NUM_DAYS = 90
NUM_USERS = 1000
SEED = 42


# --------------------------------------------------
# 2. SERVICE METADATA
# --------------------------------------------------

# The prices and plan names come from plan_catalog.csv.
# This dictionary supplies only usage-related information.

SERVICE_METADATA = {
    "Netflix": {
        "devices": ["Mobile", "TV", "Laptop", "Tablet"],
        "profiles": ["Profile 1", "Profile 2", "Profile 3",
                     "Profile 4", "Profile 5"],
        "base_minutes": 65,
    },
    "JioHotstar": {
        "devices": ["Mobile", "TV", "Laptop", "Tablet"],
        "profiles": ["Profile 1", "Profile 2", "Profile 3", "Profile 4"],
        "base_minutes": 60,
    },
    "Amazon Prime": {
        "devices": ["Mobile", "TV", "Laptop", "Tablet"],
        "profiles": ["Profile 1", "Profile 2", "Profile 3",
                     "Profile 4", "Profile 5", "Profile 6"],
        "base_minutes": 55,
    },
    "Spotify": {
        "devices": ["Mobile", "Laptop", "Tablet", "Smart Speaker"],
        "profiles": ["Profile 1", "Profile 2", "Profile 3",
                     "Profile 4", "Profile 5", "Profile 6"],
        "base_minutes": 70,
    },
    "Google One": {
        "devices": [],
        "profiles": [],
        "base_minutes": 0,
    },
    "YouTube Premium": {
        "devices": ["Mobile", "TV", "Laptop", "Tablet"],
        "profiles": ["Profile 1", "Profile 2", "Profile 3",
                     "Profile 4", "Profile 5", "Profile 6"],
        "base_minutes": 60,
    },
    "cult.fit": {
        "devices": ["Mobile"],
        "profiles": ["Personal"],
        "base_minutes": 50,
    },
}


# --------------------------------------------------
# 3. BEHAVIOUR ARCHETYPES
# --------------------------------------------------

ARCHETYPES = [
    "daily_essential",
    "weekend_occasional",
    "fading_habit",
    "seasonal_burst",
    "zombie_drain",
]

ARCHETYPE_WEIGHTS = [0.30, 0.20, 0.20, 0.15, 0.15]


# --------------------------------------------------
# 4. LOAD AND VALIDATE PLAN CATALOG
# --------------------------------------------------

def load_plan_catalog():

    raw_catalog = RAW_DIR / "plan_catalog.csv"
    processed_catalog = PROCESSED_DIR / "plan_catalog.csv"

    if raw_catalog.exists():
        catalog_path = raw_catalog

    elif processed_catalog.exists():
        catalog_path = processed_catalog

        # Keep a copy in data/raw as the master catalog.
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(catalog_path, raw_catalog)

        print("Copied plan_catalog.csv from processed to raw.")

    else:
        raise FileNotFoundError(
            "plan_catalog.csv was not found in data/raw or data/processed."
        )

    catalog = pd.read_csv(catalog_path)

    required_columns = [
        "service",
        "plan_name",
        "plan_category",
        "billing_cycle",
        "price_inr",
        "screen_limit",
        "profile_limit",
    ]

    missing = [
        col for col in required_columns
        if col not in catalog.columns
    ]

    if missing:
        raise ValueError(f"Missing catalog columns: {missing}")

    if len(catalog) != 19:
        raise ValueError(
            f"Expected 19 catalog plans, but found {len(catalog)}."
        )

    if catalog["service"].nunique() != 7:
        raise ValueError("Expected exactly 7 services in the catalog.")

    catalog["price_inr"] = pd.to_numeric(
        catalog["price_inr"], errors="raise"
    )

    if (catalog["price_inr"] <= 0).any():
        raise ValueError("All catalog prices must be positive.")

    return catalog


# --------------------------------------------------
# 5. GOOGLE ONE STORAGE LIMIT
# --------------------------------------------------

def get_storage_limit(plan_name):

    storage_limits = {
        "Basic 100GB": 100,
        "Standard 200GB": 200,
        "Premium 2TB": 2048,
    }

    if plan_name not in storage_limits:
        raise ValueError(
            f"Unknown Google One plan: {plan_name}"
        )

    return storage_limits[plan_name]


# --------------------------------------------------
# 6. GENERATE USERS
# --------------------------------------------------

def generate_users(rng):

    users = pd.DataFrame({
        "user_id": [
            f"U{i:04d}" for i in range(1, NUM_USERS + 1)
        ],
        "age": rng.integers(18, 60, size=NUM_USERS),
        "city_tier": rng.choice(
            ["Tier 1", "Tier 2", "Tier 3"],
            size=NUM_USERS,
            p=[0.40, 0.35, 0.25],
        ),
        "behavior_archetype": rng.choice(
            ARCHETYPES,
            size=NUM_USERS,
            p=ARCHETYPE_WEIGHTS,
        ),
    })

    return users


# --------------------------------------------------
# 7. GENERATE SUBSCRIPTIONS
# --------------------------------------------------

def generate_subscriptions(users, catalog, rng):

    subscription_rows = []

    # Generate 2 subscriptions for every user.
    # Add 37 more subscriptions to obtain 2,037 total.
    extra_users = set(
        rng.choice(
            users["user_id"].to_numpy(),
            size=37,
            replace=False,
        )
    )

    subscription_number = 1

    for _, user in users.iterrows():

        number_of_subscriptions = (
            3 if user["user_id"] in extra_users else 2
        )

        selected_services = rng.choice(
            catalog["service"].unique(),
            size=number_of_subscriptions,
            replace=False,
        )

        for service in selected_services:

            service_plans = catalog[
                catalog["service"] == service
            ]

            plan = service_plans.iloc[
                rng.integers(0, len(service_plans))
            ]

            metadata = SERVICE_METADATA[service]

            subscription_rows.append({
                "subscription_id": f"S{subscription_number:05d}",
                "user_id": user["user_id"],
                "service": service,
                "plan_name": plan["plan_name"],
                "plan_category": plan["plan_category"],
                "billing_cycle": plan["billing_cycle"],
                "price_inr": int(plan["price_inr"]),
                "monthly_equivalent_inr": round(
                    plan["price_inr"] / 12
                    if plan["billing_cycle"] == "Annual"
                    else plan["price_inr"],
                    2,
                ),
                "screen_limit": int(plan["screen_limit"]),
                "profile_limit": int(plan["profile_limit"]),
                "behavior_archetype": user["behavior_archetype"],
                "auto_renew": int(rng.random() < 0.80),
                "allowed_devices": "|".join(metadata["devices"]),
                "allowed_profiles": "|".join(metadata["profiles"]),
            })

            subscription_number += 1

    return pd.DataFrame(subscription_rows)


# --------------------------------------------------
# 8. GENERATE DAILY USAGE LOGS
# --------------------------------------------------

def generate_usage_logs(subscriptions, rng):

    dates = pd.date_range(
        start=START_DATE,
        periods=NUM_DAYS,
        freq="D",
    )

    usage_rows = []
    log_number = 1

    for _, sub in subscriptions.iterrows():

        service = sub["service"]
        archetype = sub["behavior_archetype"]

        metadata = SERVICE_METADATA[service]

        devices = metadata["devices"]
        profiles = metadata["profiles"]
        base_minutes = metadata["base_minutes"]

        storage_limit = (
            get_storage_limit(sub["plan_name"])
            if service == "Google One"
            else None
        )

        # Initial Google One storage usage.
        if service == "Google One":

            initial_storage = rng.uniform(
                storage_limit * 0.05,
                storage_limit * 0.65,
            )

        for day_number, date in enumerate(dates):

            is_weekend = date.day_of_week >= 5

            usage_minutes = 0
            session_count = 0
            device_type = None
            profile_name = None
            storage_used_gb = np.nan

            # --------------------------------------
            # GOOGLE ONE: STORAGE-BASED USAGE
            # --------------------------------------

            if service == "Google One":

                # Storage changes gradually over time.
                storage_change = rng.normal(0.15, 0.35)

                if archetype == "daily_essential":
                    storage_change += 0.12

                elif archetype == "fading_habit":
                    storage_change += 0.03

                elif archetype == "zombie_drain":
                    storage_change -= 0.02

                initial_storage = np.clip(
                    initial_storage + storage_change,
                    0,
                    storage_limit,
                )

                storage_used_gb = round(
                    float(initial_storage), 2
                )

            # --------------------------------------
            # TIME-BASED SERVICES
            # --------------------------------------

            else:

                probability = 0.0
                minutes_multiplier = 1.0

                if archetype == "daily_essential":

                    probability = 0.85
                    minutes_multiplier = 1.0

                elif archetype == "weekend_occasional":

                    probability = (
                        0.82 if is_weekend else 0.06
                    )
                    minutes_multiplier = 1.3

                elif archetype == "fading_habit":

                    probability = max(
                        0.08,
                        0.80 - (day_number / NUM_DAYS) * 0.65,
                    )
                    minutes_multiplier = max(
                        0.25,
                        1.0 - (day_number / NUM_DAYS) * 0.70,
                    )

                elif archetype == "seasonal_burst":

                    burst_start = 25
                    burst_end = 35

                    if burst_start <= day_number <= burst_end:
                        probability = 0.90
                        minutes_multiplier = 2.5
                    else:
                        probability = 0.08
                        minutes_multiplier = 0.5

                elif archetype == "zombie_drain":

                    probability = 0.02
                    minutes_multiplier = 0.25

                if rng.random() < probability:

                    usage_minutes = int(
                        rng.normal(
                            base_minutes * minutes_multiplier,
                            15,
                        )
                    )

                    usage_minutes = max(5, usage_minutes)

                    session_count = int(
                        rng.integers(1, 4)
                    )

                    device_type = rng.choice(devices)
                    profile_name = rng.choice(profiles)

            # --------------------------------------
            # INACTIVE ROW VALIDATION
            # --------------------------------------

            if usage_minutes == 0:

                device_type = None
                profile_name = None

            usage_rows.append({
                "log_id": f"L{log_number:07d}",
                "subscription_id": sub["subscription_id"],
                "user_id": sub["user_id"],
                "date": date.strftime("%Y-%m-%d"),
                "service": service,
                "plan_name": sub["plan_name"],
                "plan_category": sub["plan_category"],
                "device_type": device_type,
                "profile_name": profile_name,
                "usage_minutes": usage_minutes,
                "session_count": session_count,
                "is_active": int(
                    usage_minutes > 0
                    or (
                        service == "Google One"
                        and storage_used_gb > 0
                    )
                ),
                "storage_used_gb": storage_used_gb,
            })

            log_number += 1

    return pd.DataFrame(usage_rows)


# --------------------------------------------------
# 9. CALCULATE SUBSCRIPTION METRICS AND TARGET
# --------------------------------------------------

def calculate_subscription_metrics(
    subscriptions,
    usage_logs,
):

    usage_logs["date"] = pd.to_datetime(
        usage_logs["date"]
    )

    last_30_start = (
        usage_logs["date"].max() - pd.Timedelta(days=29)
    )

    recent_logs = usage_logs[
        usage_logs["date"] >= last_30_start
    ].copy()

    metrics = []

    for _, sub in subscriptions.iterrows():

        sub_logs = recent_logs[
            recent_logs["subscription_id"]
            == sub["subscription_id"]
        ]

        last_30_usage = int(
            sub_logs["usage_minutes"].sum()
        )

        if sub["service"] == "Google One":

            storage_limit = get_storage_limit(
                sub["plan_name"]
            )

            average_storage = (
                sub_logs["storage_used_gb"].mean()
            )

            storage_ratio = (
                average_storage / storage_limit
                if pd.notna(average_storage)
                else 0
            )

            low_usage_target = int(
                storage_ratio < 0.20
            )

        else:

            active_days = int(
                (sub_logs["usage_minutes"] > 0).sum()
            )

            low_usage_target = int(
                active_days <= 5
            )

        metrics.append({
            "subscription_id": sub["subscription_id"],
            "last_30_usage": last_30_usage,
            "low_usage_next_cycle": low_usage_target,
        })

    metrics_df = pd.DataFrame(metrics)

    subscriptions = subscriptions.merge(
        metrics_df,
        on="subscription_id",
        how="left",
    )

    return subscriptions


# --------------------------------------------------
# 10. GENERATE BILLING RECORDS
# --------------------------------------------------

def generate_billing(subscriptions, rng):

    billing_rows = []
    billing_number = 1

    start_date = pd.Timestamp(START_DATE)
    end_date = start_date + pd.Timedelta(
        days=NUM_DAYS - 1
    )

    for _, sub in subscriptions.iterrows():

        # Monthly plans receive up to 3 bills.
        # Annual plans receive 1 bill in this period.

        anchor_day = int(rng.integers(0, 28))

        first_bill_date = (
            start_date + pd.Timedelta(days=anchor_day)
        )

        if sub["billing_cycle"] == "Annual":

            bill_dates = [first_bill_date]

        else:

            bill_dates = [
                first_bill_date + pd.Timedelta(days=30 * i)
                for i in range(3)
            ]

        for bill_date in bill_dates:

            if bill_date > end_date:
                continue

            amount = int(sub["price_inr"])

            status = (
                "Success"
                if rng.random() < 0.95
                else "Failed"
            )

            next_billing_date = (
                bill_date + pd.Timedelta(days=365)
                if sub["billing_cycle"] == "Annual"
                else bill_date + pd.Timedelta(days=30)
            )

            billing_rows.append({
                "billing_id": f"B{billing_number:06d}",
                "subscription_id": sub["subscription_id"],
                "user_id": sub["user_id"],
                "service": sub["service"],
                "plan_name": sub["plan_name"],
                "plan_category": sub["plan_category"],
                "billing_cycle": sub["billing_cycle"],
                "amount_inr": amount,
                "billing_date": bill_date.strftime("%Y-%m-%d"),
                "next_billing_date": (
                    next_billing_date.strftime("%Y-%m-%d")
                ),
                "payment_status": status,
                "auto_renew": sub["auto_renew"],
            })

            billing_number += 1

    return pd.DataFrame(billing_rows)


# --------------------------------------------------
# 11. VALIDATE GENERATED DATASETS
# --------------------------------------------------

def validate_datasets(
    users,
    subscriptions,
    billing,
    usage_logs,
    catalog,
):

    print("\n========== DATA VALIDATION ==========")

    assert len(users) == NUM_USERS
    assert len(subscriptions) == 2037
    assert len(usage_logs) == 2037 * NUM_DAYS

    assert catalog["service"].nunique() == 7
    assert catalog["plan_name"].notna().all()

    assert set(subscriptions["service"]).issubset(
        set(catalog["service"])
    )

    assert set(subscriptions["plan_name"]).issubset(
        set(catalog["plan_name"])
    )

    # Every catalog service must appear.
    assert set(catalog["service"]) == set(
        subscriptions["service"]
    )

    # Subscription and usage-log consistency.
    assert set(subscriptions["subscription_id"]) == set(
        usage_logs["subscription_id"]
    )

    # Inactive time rows must not have device/profile values.
    inactive_rows = usage_logs[
        usage_logs["usage_minutes"] == 0
    ]

    assert inactive_rows["device_type"].isna().all()
    assert inactive_rows["profile_name"].isna().all()

    # cult.fit must only use Mobile when active.
    cult_active = usage_logs[
        (usage_logs["service"] == "cult.fit")
        & (usage_logs["usage_minutes"] > 0)
    ]

    assert cult_active["device_type"].eq("Mobile").all()

    # Google One storage must not exceed the plan limit.
    google_logs = usage_logs[
        usage_logs["service"] == "Google One"
    ]

    google_limits = {
        "Basic 100GB": 100,
        "Standard 200GB": 200,
        "Premium 2TB": 2048,
    }

    for plan_name, limit in google_limits.items():

        plan_logs = google_logs[
            google_logs["plan_name"] == plan_name
        ]

        if not plan_logs.empty:
            assert (
                plan_logs["storage_used_gb"] <= limit
            ).all()

    # No placeholder plan names.
    assert not subscriptions["plan_name"].eq(
        "Existing plan"
    ).any()

    assert not billing["plan_name"].eq(
        "Existing plan"
    ).any()

    # Billing prices must match the selected catalog plan.
    expected_prices = catalog[
        ["service", "plan_name", "price_inr"]
    ].drop_duplicates()

    billing_check = billing.merge(
        expected_prices,
        on=["service", "plan_name"],
        how="left",
        suffixes=("", "_catalog"),
    )

    assert billing_check["price_inr"].notna().all()
    assert (
        billing_check["amount_inr"]
        == billing_check["price_inr"]
    ).all()

    # Only one binary target.
    assert "low_usage_next_cycle" in subscriptions.columns
    assert "churned" not in subscriptions.columns
    assert "churn_risk_score" not in subscriptions.columns

    assert subscriptions[
        "low_usage_next_cycle"
    ].isin([0, 1]).all()

    # Exactly 90 usage dates per subscription.
    usage_counts = usage_logs.groupby(
        "subscription_id"
    ).size()

    assert usage_counts.eq(NUM_DAYS).all()

    print("Users:", len(users))
    print("Subscriptions:", len(subscriptions))
    print("Billing records:", len(billing))
    print("Usage log records:", len(usage_logs))
    print("Catalog plans:", len(catalog))
    print("Services:", subscriptions["service"].nunique())

    print("\nAll validation checks passed!")


# --------------------------------------------------
# 12. MAIN GENERATION FUNCTION
# --------------------------------------------------

def generate_datasets():

    print("Starting dataset generation...")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    catalog = load_plan_catalog()

    users = generate_users(rng)

    subscriptions = generate_subscriptions(
        users,
        catalog,
        rng,
    )

    usage_logs = generate_usage_logs(
        subscriptions,
        rng,
    )

    subscriptions = calculate_subscription_metrics(
        subscriptions,
        usage_logs,
    )

    billing = generate_billing(
        subscriptions,
        rng,
    )

    # Save generated datasets in data/raw.
    users.to_csv(
        RAW_DIR / "users.csv",
        index=False,
    )

    subscriptions.to_csv(
        RAW_DIR / "subscriptions.csv",
        index=False,
    )

    billing.to_csv(
        RAW_DIR / "billing.csv",
        index=False,
    )

    usage_logs.to_csv(
        RAW_DIR / "usage_logs.csv",
        index=False,
    )

    # Validate the in-memory data after generation.
    validate_datasets(
        users,
        subscriptions,
        billing,
        usage_logs,
        catalog,
    )

    print("\nGenerated files in data/raw:")
    print("- users.csv")
    print("- subscriptions.csv")
    print("- billing.csv")
    print("- usage_logs.csv")
    print("- plan_catalog.csv")

    print("\nDataset generation completed successfully!")


# --------------------------------------------------
# 13. RUN SCRIPT
# --------------------------------------------------

if __name__ == "__main__":
    generate_datasets()