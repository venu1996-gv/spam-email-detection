# Spam Email Detection

This project detects whether a message is spam or ham using machine learning.

## Tools Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Joblib

## Dataset
The project uses a spam message dataset with two columns:
- label
- message

## Project Workflow
1. Load dataset
2. Clean text data
3. Convert text to numerical features using TF-IDF
4. Train Logistic Regression model
5. Evaluate model performance
6. Save model and vectorizer
7. Predict new messages

## Model Performance
- Accuracy: 0.96

## How to Run
```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py