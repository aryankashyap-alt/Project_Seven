
import streamlit as st
import pandas as pd
import re
import joblib
import os

from transformers.pipelines import pipeline


# -----------------------------------
# 1. Text Cleaning Function
# -----------------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'&\w+;', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def clear_tweet():
    st.session_state["tweet_input"] = ""


# -----------------------------------
# 2. Project Paths
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


# -----------------------------------
# 3. Load Classification Model
# -----------------------------------

@st.cache_resource
def load_classifier():
    classifier_path = os.path.join(
        MODEL_DIR,
        "disaster_tweet_final_model.pkl"
    )
    return joblib.load(classifier_path)


classifier = load_classifier()


# -----------------------------------
# 4. Load Sentiment Analysis Model
# -----------------------------------

@st.cache_resource
def load_sentiment_model():
    sentiment_path = os.path.join(
        MODEL_DIR,
        "disaster_tweet_sentiment_model"
    )

    return pipeline(
        "sentiment-analysis",
        model=sentiment_path,
        tokenizer=sentiment_path
    )


sentiment_pipeline = load_sentiment_model()


# -----------------------------------
# 5. Streamlit Page
# -----------------------------------

st.title("Disaster Tweet Classification")

st.write(
    "Classify tweets as disaster-related "
    "or non-disaster-related."
)


# -----------------------------------
# 6. Tweet Input Interface
# -----------------------------------

user_tweet = st.text_area(
    "Enter a tweet to classify:",
    placeholder="Type or paste a tweet here...",
    height=150,
    key="tweet_input"
)


col1, col2 = st.columns(2)

with col1:
    predict_button = st.button(
        "Classify Tweet",
        use_container_width=True
    )

with col2:
    st.button(
        "Clear",
        on_click=clear_tweet,
        use_container_width=True
    )




# -----------------------------------
# 7. Tweet Prediction
# -----------------------------------

if predict_button:

    if not user_tweet.strip():
        st.warning("Please enter a tweet first.")

    elif len(user_tweet.strip()) < 5:
        st.warning("Please enter a meaningful tweet (at least 5 characters).")

    else:
        try:
            cleaned_tweet = clean_text(user_tweet)

            # Extract numerical features
            word_count = len(cleaned_tweet.split())
            hashtag_count = len(re.findall(r"#\w+", user_tweet))
            mention_count = len(re.findall(r"@\w+", user_tweet))

            has_hashtag = int(hashtag_count > 0)
            has_mention = int(mention_count > 0)

            # Sentiment analysis
            sentiment_result = sentiment_pipeline(cleaned_tweet)[0]
            sentiment_score = sentiment_result["score"]

            # Prepare input for classifier
            input_data = pd.DataFrame([{
                "clean_text": cleaned_tweet,
                "word_count": word_count,
                "sentiment_score": sentiment_score,
                "hashtag_count": hashtag_count,
                "mention_count": mention_count,
                "has_hashtag": has_hashtag,
                "has_mention": has_mention
            }])

            # Predict
            prediction = classifier.predict(input_data)[0]

            probabilities = classifier.predict_proba(input_data)[0]
            prediction_confidence = max(probabilities) * 100

            # Display result
            st.subheader("Classification Result")

            if prediction == 1:
                st.error("This tweet is likely DISASTER-RELATED.")
            else:
                st.success("This tweet is likely NON-DISASTER-RELATED.")

            st.write("Sentiment:", sentiment_result["label"])
            st.write("Sentiment confidence:", round(sentiment_score, 4))

            st.write(
                "Classification confidence:",
                f"{prediction_confidence:.2f}%"
            )

            st.progress(prediction_confidence / 100)

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
