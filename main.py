# ==========================================================
# TITANIC SURVIVAL PREDICTION - FULLY SELF-CONTAINED FILE
# No external dataset needed
# ==========================================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

import seaborn as sns


# ==========================================================
# 1. LOAD BUILT-IN DATASET
# ==========================================================

def load_data():

    print("Loading Titanic dataset from seaborn...")

    df = sns.load_dataset("titanic")

    return df


# ==========================================================
# 2. CLEAN DATA
# ==========================================================

def clean_data(df):

    print("Cleaning data...")

    # Select important features
    df = df[
        [
            'survived',
            'pclass',
            'sex',
            'age',
            'sibsp',
            'parch',
            'fare',
            'embarked'
        ]
    ]

    # Fill missing values
    df['age'].fillna(df['age'].median(), inplace=True)
    df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

    # Convert categorical to numeric
    df['sex'] = df['sex'].map({
        'male': 0,
        'female': 1
    })

    df['embarked'] = df['embarked'].map({
        'S': 0,
        'C': 1,
        'Q': 2
    })

    # Rename columns
    df.rename(
        columns={
            'survived': 'Survived',
            'pclass': 'Pclass',
            'sex': 'Sex',
            'age': 'Age',
            'sibsp': 'SibSp',
            'parch': 'Parch',
            'fare': 'Fare',
            'embarked': 'Embarked'
        },
        inplace=True
    )

    return df


# ==========================================================
# 3. FEATURE ENGINEERING
# ==========================================================

def add_features(df):

    print("Adding features...")

    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    return df


# ==========================================================
# 4. SPLIT DATA
# ==========================================================

def split_data(df):

    print("Splitting data...")

    X = df[
        [
            'Pclass',
            'Sex',
            'Age',
            'SibSp',
            'Parch',
            'Fare',
            'Embarked',
            'FamilySize'
        ]
    ]

    y = df['Survived']

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


# ==========================================================
# 5. TRAIN MODEL
# ==========================================================

def train_model(X_train, y_train):

    print("Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


# ==========================================================
# 6. EVALUATE MODEL
# ==========================================================

def evaluate_model(model, X_test, y_test):

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)

    print("\nModel Performance")
    print("------------------")
    print("Accuracy :", round(accuracy, 3))
    print("Precision:", round(precision, 3))
    print("Recall   :", round(recall, 3))


# ==========================================================
# 7. SAVE MODEL
# ==========================================================

def save_model(model):

    print("\nSaving model...")

    joblib.dump(model, "titanic_model.pkl")


# ==========================================================
# 8. TEST CASES
# ==========================================================

def run_test_cases(model):

    print("\nRunning test cases...\n")

    test_samples = [

        # Female, rich
        {
            'Pclass': 1,
            'Sex': 1,
            'Age': 29,
            'SibSp': 0,
            'Parch': 0,
            'Fare': 100,
            'Embarked': 1
        },

        # Male, poor
        {
            'Pclass': 3,
            'Sex': 0,
            'Age': 35,
            'SibSp': 0,
            'Parch': 0,
            'Fare': 7,
            'Embarked': 0
        },

        # Female, middle class
        {
            'Pclass': 2,
            'Sex': 1,
            'Age': 24,
            'SibSp': 1,
            'Parch': 0,
            'Fare': 30,
            'Embarked': 0
        }

    ]

    df = pd.DataFrame(test_samples)

    df = add_features(df)

    predictions = model.predict(df)

    for i, pred in enumerate(predictions):

        result = "Survived" if pred == 1 else "Not Survived"

        print(f"Test Case {i+1}: {result}")


# ==========================================================
# MAIN FUNCTION
# ==========================================================

def main():

    df = load_data()

    df = clean_data(df)

    df = add_features(df)

    X_train, X_test, y_train, y_test = split_data(df)

    model = train_model(X_train, y_train)

    evaluate_model(model, X_test, y_test)

    save_model(model)

    run_test_cases(model)


# ==========================================================
# RUN PROGRAM
# ==========================================================

if __name__ == "__main__":

    main()
