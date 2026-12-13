# Disaster Tweet Classification

## 🚀 Live Demo

Try the deployed application here:

[Open Disaster Tweet Classifier](https://projectseven-x55lq2rp6qbpncfmld8v8g.streamlit.app/)

## Project Overview
This project uses Natural Language Processing (NLP) and Machine Learning to classify tweets as disaster-related or non-disaster-related.

The application uses a trained Logistic Regression model and a DistilBERT-based sentiment analysis model to analyse user-submitted tweets.

## Features
- Tweet text input through a Streamlit web interface.
- Text preprocessing and cleaning.
- Disaster-related and non-disaster-related classification.
- Prediction confidence score.
- Sentiment analysis.
- Sentiment confidence score.
- Interactive confidence progress bar.
- Input validation and error handling.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- NLTK / NLP techniques
- Hugging Face Transformers
- DistilBERT
- Streamlit
- SQL Server
- Joblib

## Project Structure

```text
Disaster_Tweet_Classifier/
│
├── models/
│   ├── disaster_tweet_final_model.pkl
│   └── disaster_tweet_sentiment_model/
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation

1. Clone or download the project.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Make sure both trained model directories/files are present inside the `models` folder.

## Run the Application

Execute the following command:

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Machine Learning Model

The final classification model is a Logistic Regression pipeline trained using TF-IDF text features and additional numerical features.

A separate DistilBERT sentiment analysis model provides sentiment labels and confidence scores.

## Project Status

The machine learning pipeline, evaluation, model serialization, SQL Server integration, and Streamlit application have been completed. Online deployment is the next stage.
## Application Screenshots

### 1. Disaster-Related Tweet Prediction

![Disaster Prediction](screenshots/disaster_prediction.png)

### 2. Non-Disaster-Related Tweet Prediction

![Non-Disaster Prediction](screenshots/non_disaster_prediction.png)
