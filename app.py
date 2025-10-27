import gradio as gr
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# --- 1. Load Preprocessing Components and Download NLTK Data ---
port_stem = PorterStemmer()
try:
    # Try to load stopwords; download if not found (needed for a fresh environment)
    english_stopwords = stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
    english_stopwords = stopwords.words('english')

# --- 2. Define Preprocessing Function (from your notebook) ---
def preprocessing(content):
    # Remove user handles, links, and special characters
    content = re.sub('@\S+|https?:\S+|www\.\S+', ' ', content)
    content = re.sub('[^a-zA-Z]', ' ', content)

    # Convert to lowercase and split into words
    content = content.lower().split()

    # Stemming and Stopwords removal
    content = [port_stem.stem(word) for word in content if word not in english_stopwords]

    # Join back into a string
    return ' '.join(content)

# --- 3. Load Saved Model and Vectorizer ---
# NOTE: The file names must match the files you upload.
try:
    loaded_model = pickle.load(open('trained_model.sav', 'rb'))
    loaded_vectorizer = pickle.load(open('tfidf_vectorizer.sav', 'rb'))
    print("Model and Vectorizer loaded successfully.")
except FileNotFoundError:
    # This check is for local testing; Hugging Face will handle it during deployment
    print("Error: Model or Vectorizer file not found. Ensure all files are present.")
    loaded_model = None
    loaded_vectorizer = None


# --- 4. Define the Core Prediction Function for Gradio ---
def sentiment_predictor(raw_tweet):
    """
    Takes a raw tweet string, preprocesses it, vectorizes it, and predicts sentiment.
    """
    if loaded_model is None or loaded_vectorizer is None:
        return "Model not loaded. Deployment error."
        
    if not raw_tweet or raw_tweet.isspace():
        return "Please enter a tweet to analyze."

    # 1. Preprocess and Vectorize
    processed_tweet = preprocessing(raw_tweet)
    
    # The vectorizer expects a list of documents
    vectorized_input = loaded_vectorizer.transform([processed_tweet])

    # 2. Predict and Interpret
    prediction = loaded_model.predict(vectorized_input)

    # 0 = Negative, 4 = Positive in your dataset
    if prediction[0] == 0:
        return "Negative Sentiment 👎🏻"
    elif prediction[0] == 1:
        return "Positive Sentiment 👍🏻"
    else:
        return "Could not determine sentiment."

# --- 5. Create and Launch the Gradio Interface ---
demo = gr.Interface(
    fn=sentiment_predictor,
    inputs=gr.Textbox(lines=5, placeholder="Enter a tweet here...", label="Tweet Text"),
    outputs="text",
    title="Twitter Sentiment Analysis (ML Model)",
    description="Enter any tweet to classify its sentiment as Positive or Negative using a trained Logistic Regression model.",
    allow_flagging="never"
)

# Launch with server_name='0.0.0.0' to work correctly on Hugging Face Spaces
# It will only run the server when deployed.
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")