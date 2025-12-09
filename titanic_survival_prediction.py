"""
Titanic Survival Prediction using Machine Learning (Random Forest)

Steps:
1. Load train and test data
2. Explore and clean data
3. Feature engineering
4. Train RandomForest model
5. Evaluate on validation set
6. Predict on test set and save resultfile.csv
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

plt.style.use("fivethirtyeight")
warnings.filterwarnings("ignore")


def load_data(train_path: str = "train.csv", test_path: str = "test.csv"):
    """Load training and test CSV files."""
    train = pd.read_csv("C:\Users\shoai\OneDrive\Desktop\pyautomation projects\Predicting Titanic Survival\train.csv")
    test = pd.read_csv("C:\Users\shoai\OneDrive\Desktop\pyautomation projects\Predicting Titanic Survival\test.csv")
    return train, test


def explore_data(train: pd.DataFrame):
    """Simple exploration: shapes, null values, and basic plots."""
    print("Train shape:", train.shape)
    print("\nTrain info:")
    print(train.info())
    print("\nMissing values in each column:")
    print(train.isnull().sum())

    # Plot survivors vs non-survivors
    f, ax = plt.subplots(1, 2, figsize=(10, 4))
    train["Survived"].value_counts().plot.pie(
        explode=[0, 0.1],
        autopct="%1.1f%%",
        ax=ax[0],
        shadow=False,
    )
    ax[0].set_title("Survivors (1) vs Dead (0)")
    ax[0].set_ylabel("")

    sns.countplot(x="Survived", data=train, ax=ax[1])
    ax[1].set_title("Survivors (1) vs Dead (0)")
    ax[1].set_ylabel("Count")

    plt.tight_layout()
    plt.show()

    # Plot survival by sex
    f, ax = plt.subplots(1, 2, figsize=(10, 4))
    train[["Sex", "Survived"]].groupby(["Sex"]).mean().plot.bar(ax=ax[0])
    ax[0].set_title("Average survival rate by Sex")

    sns.countplot(x="Sex", hue="Survived", data=train, ax=ax[1])
    ax[1].set_title("Survival counts by Sex")

    plt.tight_layout()
    plt.show()


def feature_engineering(train: pd.DataFrame, test: pd.DataFrame):
    """
    Apply feature engineering steps similar to the article:
    - Drop Cabin and Ticket
    - Fill Embarked missing with 'S'
    - Create AgeGroup
    - Extract Title from Name
    - Map categorical features to numbers
    - Handle missing Fare
    - Create FareBand
    """
    # Drop Cabin (too many missing) and Ticket (less useful)
    train = train.drop(["Cabin"], axis=1)
    test = test.drop(["Cabin"], axis=1)

    train = train.drop(["Ticket"], axis=1)
    test = test.drop(["Ticket"], axis=1)

    # Fill missing Embarked with 'S'
    train["Embarked"] = train["Embarked"].fillna("S")

    # Age: fill NA with -0.5 then cut into groups
    train["Age"] = train["Age"].fillna(-0.5)
    test["Age"] = test["Age"].fillna(-0.5)

    bins = [-1, 0, 5, 12, 18, 24, 35, 60, np.inf]
    labels = [
        "Unknown",
        "Baby",
        "Child",
        "Teenager",
        "Student",
        "Young Adult",
        "Adult",
        "Senior",
    ]

    train["AgeGroup"] = pd.cut(train["Age"], bins, labels=labels)
    test["AgeGroup"] = pd.cut(test["Age"], bins, labels=labels)

    # Extract Title from Name
    combine = [train, test]
    for dataset in combine:
        dataset["Title"] = dataset["Name"].str.extract(
            r" ([A-Za-z]+)\.", expand=False
        )

    # Group rare titles
    for dataset in combine:
        dataset["Title"] = dataset["Title"].replace(
            [
                "Lady",
                "Capt",
                "Col",
                "Don",
                "Dr",
                "Major",
                "Rev",
                "Jonkheer",
                "Dona",
            ],
            "Rare",
        )
        dataset["Title"] = dataset["Title"].replace(
            ["Countess", "Lady", "Sir"], "Royal"
        )
        dataset["Title"] = dataset["Title"].replace("Mlle", "Miss")
        dataset["Title"] = dataset["Title"].replace("Ms", "Miss")
        dataset["Title"] = dataset["Title"].replace("Mme", "Mrs")

    # Map titles to numbers
    title_mapping = {
        "Mr": 1,
        "Miss": 2,
        "Mrs": 3,
        "Master": 4,
        "Royal": 5,
        "Rare": 6,
    }

    for dataset in combine:
        dataset["Title"] = dataset["Title"].map(title_mapping)
        dataset["Title"] = dataset["Title"].fillna(0)

    # Use Title to fill Unknown AgeGroup
    mr_age = train[train["Title"] == 1]["AgeGroup"].mode()[0]  # Young Adult
    miss_age = train[train["Title"] == 2]["AgeGroup"].mode()[0]  # Student
    mrs_age = train[train["Title"] == 3]["AgeGroup"].mode()[0]  # Adult
    master_age = train[train["Title"] == 4]["AgeGroup"].mode()[0]  # Baby
    royal_age = train[train["Title"] == 5]["AgeGroup"].mode()[0]  # Adult
    rare_age = train[train["Title"] == 6]["AgeGroup"].mode()[0]  # Adult

    age_title_mapping = {
        1: mr_age,
        2: miss_age,
        3: mrs_age,
        4: master_age,
        5: royal_age,
        6: rare_age,
    }

    for i in range(len(train["AgeGroup"])):
        if train["AgeGroup"].iloc[i] == "Unknown":
            title_val = train["Title"].iloc[i]
            train.at[i, "AgeGroup"] = age_title_mapping.get(title_val, "Adult")

    for i in range(len(test["AgeGroup"])):
        if test["AgeGroup"].iloc[i] == "Unknown":
            title_val = test["Title"].iloc[i]
            test.at[i, "AgeGroup"] = age_title_mapping.get(title_val, "Adult")

    # Map AgeGroup to numbers
    age_mapping = {
        "Baby": 1,
        "Child": 2,
        "Teenager": 3,
        "Student": 4,
        "Young Adult": 5,
        "Adult": 6,
        "Senior": 7,
    }

    train["AgeGroup"] = train["AgeGroup"].map(age_mapping)
    test["AgeGroup"] = test["AgeGroup"].map(age_mapping)

    # Drop original Age and Name
    train = train.drop(["Age", "Name"], axis=1)
    test = test.drop(["Age", "Name"], axis=1)

    # Map Sex to 0/1
    sex_mapping = {"male": 0, "female": 1}
    train["Sex"] = train["Sex"].map(sex_mapping)
    test["Sex"] = test["Sex"].map(sex_mapping)

    # Map Embarked to numbers
    embarked_mapping = {"S": 1, "C": 2, "Q": 3}
    train["Embarked"] = train["Embarked"].map(embarked_mapping)
    test["Embarked"] = test["Embarked"].map(embarked_mapping)

    # Fill missing Fare in test with mean Fare of same Pclass
    for i in range(len(test)):
        if pd.isnull(test["Fare"].iloc[i]):
            pclass = test["Pclass"].iloc[i]
            mean_fare = train[train["Pclass"] == pclass]["Fare"].mean()
            test.at[i, "Fare"] = round(mean_fare, 4)

    # Create FareBand using quantiles from train
    train["FareBand"], fare_bins = pd.qcut(
        train["Fare"],
        4,
        labels=[1, 2, 3, 4],
        retbins=True,
        duplicates="drop",
    )
    # Apply same bins to test
    test["FareBand"] = pd.cut(
        test["Fare"],
        bins=fare_bins,
        labels=[1, 2, 3, 4],
        include_lowest=True,
    )

    # Drop raw Fare
    train = train.drop(["Fare"], axis=1)
    test = test.drop(["Fare"], axis=1)

    return train, test


def train_model(train: pd.DataFrame):
    """Train RandomForest model and return trained model and accuracy."""
    # Separate features and target
    predictors = train.drop(["Survived", "PassengerId"], axis=1)
    target = train["Survived"]

    # Split into train and validation
    x_train, x_val, y_train, y_val = train_test_split(
        predictors, target, test_size=0.2, random_state=0
    )

    # Create and train model
    model = RandomForestClassifier(random_state=0)
    model.fit(x_train, y_train)

    # Validate
    y_pred = model.predict(x_val)
    acc = round(accuracy_score(y_val, y_pred) * 100, 2)

    print(f"Validation Accuracy (Random Forest): {acc}%")
    return model, acc


def make_predictions(model: RandomForestClassifier, test: pd.DataFrame, output_path: str = "resultfile.csv"):
    """Use the trained model to predict on test data and save to CSV."""
    ids = test["PassengerId"]
    test_features = test.drop(["PassengerId"], axis=1)

    predictions = model.predict(test_features)

    output = pd.DataFrame({"PassengerId": ids, "Survived": predictions})
    output.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")


def main():
    # 1. Load data
    train, test = load_data()

    # 2. (Optional) Explore data visually
    # Comment this out if you don't want plots
    # explore_data(train)

    # 3. Feature engineering
    train_fe, test_fe = feature_engineering(train, test)

    # 4. Train model
    model, acc = train_model(train_fe)

    # 5. Predict on test and save resultfile.csv
    make_predictions(model, test_fe)


if __name__ == "__main__":
    main()
