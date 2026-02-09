import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess():
    # Load dataset
    df = pd.read_csv("../data/ai_learning_reliance_dataset_100.csv")

    # Drop ID column
    df.drop("UserID", axis=1, inplace=True)

    # Derive MentalHealthImpact
    def mental_health(row):
        if row["StressLevel"] == "High" and row["SleepHours"] < 6:
            return "Poor"
        elif row["StressLevel"] == "Medium":
            return "Neutral"
        else:
            return "Good"

    df["MentalHealthImpact"] = df.apply(mental_health, axis=1)

    # Encode categorical columns
    le = LabelEncoder()
    categorical_cols = [
        "Gender",
        "AgeGroup",
        "Primary_AI_Use",
        "Reliance_On_AI_For_Learning"
    ]

    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])

    return df
