# ==========================================================
# TITANIC SURVIVAL PREDICTION - USER INPUT
# ==========================================================

import pandas as pd
import joblib


# ==========================================================
# LOAD MODEL
# ==========================================================

def load_model():

    model = joblib.load("titanic_model.pkl")

    return model


# ==========================================================
# GET USER INPUT
# ==========================================================

def get_user_input():

    print("\nEnter passenger details:\n")

    Pclass = int(input("Passenger Class (1 = First, 2 = Second, 3 = Third): "))

    Sex = input("Sex (male/female): ").lower()

    if Sex == "male":
        Sex = 0
    else:
        Sex = 1

    Age = float(input("Age: "))

    SibSp = int(input("Number of siblings/spouses aboard: "))

    Parch = int(input("Number of parents/children aboard: "))

    Fare = float(input("Fare: "))

    Embarked = input("Embarked (S = Southampton, C = Cherbourg, Q = Queenstown): ").upper()

    if Embarked == "S":
        Embarked = 0
    elif Embarked == "C":
        Embarked = 1
    else:
        Embarked = 2

    # Feature engineering
    FamilySize = SibSp + Parch + 1

    # Create dataframe
    sample = pd.DataFrame([{
        'Pclass': Pclass,
        'Sex': Sex,
        'Age': Age,
        'SibSp': SibSp,
        'Parch': Parch,
        'Fare': Fare,
        'Embarked': Embarked,
        'FamilySize': FamilySize
    }])

    return sample


# ==========================================================
# PREDICT
# ==========================================================

def predict(model, sample):

    prediction = model.predict(sample)[0]

    return prediction


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("Titanic Survival Prediction")

    model = load_model()

    sample = get_user_input()

    prediction = predict(model, sample)

    print("\nPrediction Result:")

    if prediction == 1:
        print("Passenger is likely to SURVIVE")
    else:
        print("Passenger is likely to NOT SURVIVE")


# ==========================================================
# RUN PROGRAM
# ==========================================================

if __name__ == "__main__":

    main()
