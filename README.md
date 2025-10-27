# Twitter-Sentiment-Analysis-ML
## Description 
A machine learning application for classifying raw tweets. It uses a trained Logistic Regression model and TF-IDF features to predict if a given text has a Positive or Negative sentiment.

## 🚀 Live Demo
You can try out the live application hosted on [Hugging Face Spaces](https://huggingface.co/spaces/razan-z/twitter-sentiment-ml).

## ✨ Features
- Machine Learning Model: Utilizes a Logistic Regression classifier.
- Feature Extraction: Text processed using TF-IDF (Term Frequency-Inverse Document Frequency) vectorization.
- Preprocessing Pipeline: Includes lowercasing, stop word removal, stemming (using Porter Stemmer), and cleaning of user handles (@user) and links (http://...).
- Web Interface: Interactive front-end built with Gradio for real-time inference.
- Deployment Ready: Configured for seamless deployment on platforms like Hugging Face Spaces.

## 🛠 Project Structure
The repository contains all the necessary files to reproduce the model, train it, and deploy the web application.
```
/Twitter-Sentiment-Analysis-ML
|
├── app.py                      # The main Python script for the Gradio interface and deployment.
├── sentiment_analysis.ipynb    # Original Jupyter Notebook showing data processing, training, and evaluation steps.
├── requirements.txt            # List of required Python libraries (Gradio, scikit-learn, nltk, etc.).
├── trained_model.sav           # Saved, trained Logistic Regression model (pickle file).
├── tfidf_vectorizer.sav        # Saved, fitted TF-IDF Vectorizer (essential for text input).
└── README.md                   # This file.
```

## 📊 Model Performance
The Logistic Regression model was trained on the 1.6 Million Tweet Sentiment140 dataset.

Training Data Accuracy: 79.87%

Test Data Accuracy: 77.66%

## ⚙️ Setup and Local Run
### Prerequisites
- Python 3.8+
- A virtual environment (recommended)

### Installation
1. Clone the repository:
```
git clone https://github.com/razan-z/Twitter-Sentiment-Analysis-ML.git
cd Twitter-Sentiment-Analysis-ML
```

2- Install dependencies:
```
pip install -r requirements.txt
```

3- Download NLTK data: You may need to run this once to download required data for the preprocessing function:
```
python -c "import nltk; nltk.download('stopwords')"
```

### Run the App Locally
Start the Gradio application from your terminal:
```
python app.py
```
The application will start on your local machine, and you can access it in your browser, usually at http://127.0.0.1:7860.

## ☁️ Deployment
This project is best deployed using the Hugging Face Spaces platform, which automatically uses the files in this repository.
- Create a Hugging Face Space and select the Gradio SDK.

## 🤝 Contributing
Feel free to fork this repository, suggest improvements, or submit pull requests!
