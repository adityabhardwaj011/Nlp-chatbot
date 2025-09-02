import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# Download necessary NLTK data
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def preprocess_text(text):
    """
    Cleans and preprocesses a given text string.

    The pipeline includes:
    1. Converting to lowercase.
    2. Removing special characters and numbers.
    3. Tokenizing the text.
    4. Removing stopwords.
    5. Applying Porter stemming.
    """


    # Initialize stemmer and stopwords
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words('english'))

    # 1. Convert to lowercase and remove special characters/numbers
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # 2. Tokenize the text
    tokens = word_tokenize(text)

    # 3. Remove stopwords and apply stemming
    processed_tokens = [
        stemmer.stem(word) for word in tokens if word not in stop_words
    ]

    return processed_tokens