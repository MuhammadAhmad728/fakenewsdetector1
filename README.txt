Fake News Detection System
==========================
Author: Muhammad Ahmad
Student ID: 2415172
University: Leeds Trinity University

REQUIREMENTS
------------
Python 3.11
pip install flask tensorflow scikit-learn joblib matplotlib pandas numpy

HOW TO RUN
----------
1. Open terminal in project folder
2. Run: python app.py
3. Open browser: http://127.0.0.1:5000

PAGES
-----
Home      - http://127.0.0.1:5000
Dashboard - http://127.0.0.1:5000/dashboard

PROJECT FILES
-------------
app.py                    - Main Flask application
train_cnn_model.py        - CNN model training script
train_lstm_model.py       - LSTM model training script
train_fake_news_model.py  - Baseline model training script
cnn_fake_news_model.keras - Trained CNN model
lstm_fake_news_model.keras- Trained LSTM model
fake_news_model.pkl       - Trained baseline model
tfidf_vectorizer.pkl      - TF-IDF vectorizer
tokenizer.pkl             - Keras tokenizer
templates/index.html      - Home page
templates/dashboard.html  - Dashboard page
static/style.css          - Stylesheet

MODELS
------
Baseline: Logistic Regression + TF-IDF (85% accuracy)
CNN:      Convolutional Neural Network (92% accuracy)
LSTM:     Long Short-Term Memory Network (90% accuracy)

DATASET
-------
Downloaded from Kaggle - Fake and Real News Dataset
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
Contains Fake.csv and True.csv
Total articles: 44,689