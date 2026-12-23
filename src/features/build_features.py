
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data/processed/features/karachi_merged_hourly.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data/processed/features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_data():

    print("\n========== LOADING DATA ==========")

    df = pd.read_csv(INPUT_FILE)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    print("Dataset shape:", df.shape)

    return df


# --------------------------------------------------
# 3. TIME-BASED FEATURES
# --------------------------------------------------

def create_time_features(df):

    print("\n========== CREATING TIME FEATURES ==========")

    # Convert UTC timestamps to Karachi local time
    local_time = df["timestamp"].dt.tz_convert(
        "Asia/Karachi"
    )

    df["hour"] = local_time.dt.hour
    df["day"] = local_time.dt.day
    df["day_of_week"] = local_time.dt.dayofweek
    df["month"] = local_time.dt.month
    df["year"] = local_time.dt.year

    df["day_of_year"] = local_time.dt.dayofyear
    df["week_of_year"] = (
        local_time.dt.isocalendar().week.astype(int)
    )

    df["is_weekend"] = (
        local_time.dt.dayofweek >= 5
    ).astype(int)

    # Karachi seasonal grouping
    def get_season(month):

        if month in [12, 1, 2]:
            return "Winter"

        elif month in [3, 4, 5]:
            return "Spring"

        elif month in [6, 7, 8, 9]:
            return "Monsoon"

        else:
            return "Autumn"

    df["season"] = df["month"].apply(get_season)

    print("Time features created successfully.")

    return df


# --------------------------------------------------
# 4. MAIN
# --------------------------------------------------

def main():

    df = load_data()

    df = create_time_features(df)

    output_path = OUTPUT_DIR / "karachi_time_features.csv"

    df.to_csv(output_path, index=False)

    print("\n========== TIME FEATURES COMPLETE ==========")

    print("Final shape:", df.shape)

    print("\nNew columns:")
    print([
        "hour",
        "day",
        "day_of_week",
        "month",
        "year",
        "day_of_year",
        "week_of_year",
        "is_weekend",
        "season"
    ])

    print("\nPreview:")
    print(
        df[
            [
                "timestamp",
                "hour",
                "day_of_week",
                "month",
                "is_weekend",
                "season"
            ]
        ].head(10)
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
