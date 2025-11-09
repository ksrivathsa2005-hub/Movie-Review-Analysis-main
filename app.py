"""
NLP-Based Movie Review Sentiment Analysis Web Application

This application demonstrates various Natural Language Processing (NLP) techniques:
- Text Preprocessing (HTML removal, special character handling, case normalization)
- Tokenization (word-level tokenization using NLTK)
- Stopword Removal (filtering common words)
- Stemming (reducing words to root forms)
- Feature Extraction (Bag of Words model)
- Text Classification (Bernoulli Naive Bayes for sentiment analysis)

NLP Libraries Used:
- NLTK: For tokenization, stopwords, and stemming
- scikit-learn: For feature extraction (CountVectorizer) and classification
"""

import numpy as np
import pickle
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import SnowballStemmer
# sklearn provides a built-in stopword list we can fall back to if NLTK data
try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SKL_STOPWORDS
except Exception:
    SKL_STOPWORDS = None
from flask import Flask, request, render_template, jsonify

# Initialize Flask app
app = Flask(__name__)

# Load the trained model and CountVectorizer
model = pickle.load(open('model1.pkl', 'rb'))
cv = pickle.load(open('bow.pkl', 'rb'))

# NLP Preprocessing Pipeline Functions
# These functions implement various NLP text preprocessing techniques

def clean(text):
    """NLP Technique: Text Cleaning - Removes HTML tags using regex"""
    cleaned = re.compile(r'<.*?>')
    return re.sub(cleaned, '', text)

def is_special(text):
    """NLP Technique: Text Normalization - Replaces special characters with spaces"""
    rem = ''
    for i in text:
        if i.isalnum():
            rem = rem + i
        else:
            rem = rem + ' '
    return rem

def to_lower(text):
    """NLP Technique: Case Normalization - Converts text to lowercase"""
    return text.lower()

def rem_stopwords(text):
    """NLP Technique: Stopword Removal - Removes common words using NLTK"""
    # Prefer NLTK stopwords/tokenizer, but provide a fallback to avoid runtime
    # failure when NLTK corpora are not installed (common on fresh environments).
    try:
        stop_words = set(stopwords.words('english'))
        words = word_tokenize(text)
    except Exception:
        # Fallback: use sklearn's stopword list if available, otherwise a small
        # internal set. Tokenize with a simple regex to avoid requiring NLTK
        # punkt tokenizer.
        if SKL_STOPWORDS is not None:
            stop_words = set(SKL_STOPWORDS)
        else:
            stop_words = {
                'the', 'a', 'an', 'and', 'or', 'if', 'in', 'on', 'at', 'to',
                'for', 'is', 'it', 'this', 'that', 'of', 'with', 'as', 'are',
                'was', 'were', 'be', 'by', 'from', 'have', 'has', 'had'
            }
        words = re.findall(r"\\b\\w+\\b", text)

    # Normalize to lowercase when filtering stopwords
    return [w for w in words if w.lower() not in stop_words]

def stem_txt(text):
    """NLP Technique: Stemming - Reduces words to root forms using Snowball Stemmer"""
    ss = SnowballStemmer('english')
    return " ".join([ss.stem(w) for w in text])

def preprocess_review(review):
    """
    NLP Preprocessing Pipeline: Chains all NLP preprocessing techniques
    Steps: HTML cleaning -> Special char handling -> Lowercase -> Stopword removal -> Stemming
    """
    f1 = clean(review)              # Step 1: Remove HTML tags
    f2 = is_special(f1)             # Step 2: Handle special characters
    f3 = to_lower(f2)               # Step 3: Convert to lowercase
    f4 = rem_stopwords(f3)          # Step 4: Remove stopwords (tokenization happens here)
    return stem_txt(f4)             # Step 5: Apply stemming

# Main route
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    """NLP Sentiment Analysis Endpoint: Performs end-to-end NLP pipeline"""
    if request.method == 'POST':
        review = request.form['review']
        
        # NLP Pipeline: Preprocess -> Feature Extraction -> Classification
        processed_review = preprocess_review(review)  # NLP Preprocessing
        review_vector = cv.transform([processed_review]).toarray()  # NLP Feature Extraction (BoW)
        y_pred = model.predict(review_vector)  # NLP Text Classification
        
        sentiment = 'Positive' if y_pred[0] == 1 else 'Negative'
        
        # Return a JSON response
        return jsonify({'review': review, 'sentiment': sentiment})
    
    # This part will not be reached for POST requests but is good practice
    return jsonify({'error': 'Invalid request method'}), 405

if __name__ == '__main__':
    app.run(debug=True) 