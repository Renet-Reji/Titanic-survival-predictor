# 🚢 Titanic Survival Predictor

A Machine Learning project that predicts whether a passenger would **Survive or Not Survive** the Titanic disaster based on passenger details such as class, gender, age, fare, and family size.

This project demonstrates a complete Machine Learning workflow including training, saving, loading, and predicting using a trained model.

---

# 📁 Project Structure

```
Titanic-survival-predictor/
│
├── ⚙️ .gitignore          # Files ignored by Git
├── 📝 README.md           # Project documentation
├── 🐍 main.py             # Model training script
├── 🐍 prediction.py      # Prediction script using trained model
├── 📄 requirements.txt    # Required Python libraries
└── 📄 titanic_model.pkl   # Saved trained ML model
```

---

# 🧠 Project Overview

This project uses a **Random Forest Classifier**, a powerful Machine Learning algorithm, to predict passenger survival.

The model learns patterns such as:

* Women had higher survival rates
* First-class passengers had higher survival rates
* Higher fare increased survival probability
* Smaller family size sometimes improved survival

---

# ⚙️ Requirements

Install dependencies using:

```
pip install -r requirements.txt
```

Contents of requirements.txt:

```
pandas
numpy
scikit-learn
joblib
seaborn
```

---

# ▶️ How to Train the Model

Run the training script:

```
python main.py
```

This script will:

* Load Titanic dataset
* Clean and preprocess data
* Perform feature engineering
* Train Random Forest model
* Evaluate model performance
* Save trained model as:

```
titanic_model.pkl
```

---

# 📊 Expected Training Output

Example:

```
Loading Titanic dataset...
Cleaning data...
Adding features...
Training model...

Model Performance
------------------
Accuracy : 0.83
Precision: 0.81
Recall   : 0.78

Saving model...
Done!
```

This confirms the model trained successfully.

---

# 🔮 How to Predict Survival (User Input)

Run prediction script:

```
python prediction.py
```

You will be asked to enter passenger details:

Example input:

```
Passenger Class (1,2,3): 1
Sex (male/female): female
Age: 29
Siblings/Spouses: 0
Parents/Children: 0
Fare: 100
Embarked (S/C/Q): C
```

Output:

```
Prediction Result:
Passenger is likely to SURVIVE
```

---

# 📌 Features Used by Model

| Feature    | Description                     |
| ---------- | ------------------------------- |
| Pclass     | Passenger class (1st, 2nd, 3rd) |
| Sex        | Male or Female                  |
| Age        | Passenger age                   |
| SibSp      | Number of siblings/spouses      |
| Parch      | Number of parents/children      |
| Fare       | Ticket price                    |
| Embarked   | Boarding port                   |
| FamilySize | SibSp + Parch + 1               |

---

# 💾 Model File

```
titanic_model.pkl
```

This file contains the trained Random Forest model.

It is used by prediction.py to make predictions without retraining.

Benefits:

* Faster predictions
* No need to retrain every time
* Reusable model

---

# 🚀 How the System Works

Workflow:

```
Dataset → Cleaning → Feature Engineering → Training → Save Model → Prediction
```

Prediction workflow:

```
User Input → Convert to DataFrame → Load Model → Predict → Display Result
```

---

# 📈 Model Performance

Typical metrics:

* Accuracy: 80% – 87%
* Precision: ~81%
* Recall: ~78%

This indicates good classification performance.

---

# 🧪 Example Test Cases

| Passenger            | Expected Result |
| -------------------- | --------------- |
| Female, First Class  | Survived        |
| Male, Third Class    | Not Survived    |
| Female, Second Class | Survived        |

---

# 📦 .gitignore Explanation

The `.gitignore` file prevents unnecessary files from being uploaded to GitHub.

Example contents:

```
venv/
__pycache__/
*.pyc
```

This keeps repository clean.

---

# 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Seaborn

---

# 🎓 Educational Purpose

This project demonstrates:

* Machine Learning pipeline
* Classification problem solving
* Model training and prediction
* Real-world dataset usage

Suitable for:

* Students
* Beginners in Machine Learning
* Academic submission
* GitHub portfolio

---

# 👨‍💻 Author

Renet Reji
GitHub: https://github.com/Renet-Reji

---

# ⭐ Future Improvements

Possible enhancements:

* Add GUI interface
* Build web app using Flask
* Deploy model online
* Improve accuracy using tuning

---

# 📜 License

Free to use for educational purposes.
