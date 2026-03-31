import joblib

# Load trained model
model = joblib.load("fake_news_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("tfidf_vectorizer.pkl")

print("Fake News Detector Ready")
print("-------------------------")


while True:

    # Get user input
    news_text = input("\nEnter news text (or type 'exit' to quit):\n")

    if news_text.lower() == "exit":
        print("Program ended.")
        break

    # Convert text using same TF-IDF vectorizer
    text_vector = vectorizer.transform([news_text])

    # Make prediction
    prediction = model.predict(text_vector)

    # Display result
    if prediction[0] == 1:
        print("\nResult: FAKE NEWS")
    else:
        print("\nResult: TRUE NEWS")