# 🚢 Titanic Survival Predictor

A Machine Learning project that predicts whether a passenger would survive the Titanic disaster based on features such as passenger class, age, gender, fare, and family size.

---

## 📌 Project Overview

The Titanic Survival Predictor uses a **Random Forest Classifier** to analyze passenger data and predict survival outcomes. This project demonstrates the complete Machine Learning pipeline including:

* Data loading
* Data cleaning
* Feature engineering
* Model training
* Model evaluation
* Prediction using user input

---

## 🎯 Objectives

* Predict passenger survival using Machine Learning
* Learn data preprocessing and feature engineering
* Implement and evaluate a classification model
* Build a complete end-to-end ML project

---

## 🧠 Machine Learning Algorithm Used

**Random Forest Classifier**

Why Random Forest?

* High accuracy
* Handles missing values well
* Reduces overfitting
* Suitable for classification problems

---

## 📊 Features Used

| Feature    | Description                                        |
| ---------- | -------------------------------------------------- |
| Pclass     | Passenger class (1 = First, 2 = Second, 3 = Third) |
| Sex        | Gender (male/female)                               |
| Age        | Passenger age                                      |
| SibSp      | Number of siblings/spouses aboard                  |
| Parch      | Number of parents/children aboard                  |
| Fare       | Ticket fare                                        |
| Embarked   | Port of embarkation (S, C, Q)                      |
| FamilySize | Total family members aboard                        |

---

## ⚙️ Project Structure

```
Titanic-survival-predictor/
│
├── main.py               # Training and evaluation
├── prediction.py        # User input prediction
├── create_train_csv.py  # Creates train.csv file
├── train.csv            # Dataset file
├── titanic_model.pkl    # Saved trained model
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 📥 Installation

### Step 1: Clone repository

```
git clone https://github.com/Renet-Reji/Titanic-survival-predictor.git
cd Titanic-survival-predictor
```

### Step 2: Create virtual environment

```
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Train model

```
python main.py
```

Output example:

```
Accuracy : 0.83
Precision: 0.81
Recall   : 0.78
```

---

### Run prediction with user input

```
python prediction.py
```

Example:

```
Passenger Class: 1
Sex: female
Age: 29
Fare: 100

Result: SURVIVED
```

---

## 📈 Model Performance

Typical performance:

* Accuracy: **80% – 87%**
* Precision: **~81%**
* Recall: **~78%**

---

## 🧪 Test Cases

Example predictions:

| Case                 | Input            | Prediction   |
| -------------------- | ---------------- | ------------ |
| Female, First Class  | Age 29, Fare 100 | Survived     |
| Male, Third Class    | Age 35, Fare 7   | Not Survived |
| Female, Second Class | Age 24, Fare 30  | Survived     |

---

## 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Seaborn
* Joblib

---

## 📚 Machine Learning Concepts Covered

* Data preprocessing
* Feature engineering
* Classification
* Random Forest algorithm
* Model evaluation
* Model saving and loading

---

## 🎓 Educational Purpose

This project is ideal for:

* Machine Learning beginners
* College students
* Data Science practice
* Portfolio projects

---

## 👨‍💻 Author

**Renet Reji**

GitHub:
https://github.com/Renet-Reji

---

## ⭐ Future Improvements

* Add GUI interface
* Add web app using Flask
* Improve accuracy using hyperparameter tuning
* Deploy model online

---

## 📜 License

This project is open-source and free to use for educational purposes.

---
