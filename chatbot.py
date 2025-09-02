import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nlp_utils import preprocess_text

class Chatbot:
    """
    A retrieval-based chatbot using TF-IDF and Cosine Similarity.
    """
    def __init__(self, knowledge_base_path):
        """
        Initializes the Chatbot instance.
        """
        self.knowledge_base_path = knowledge_base_path
        self.knowledge_base = self._load_knowledge_base()
        self.vectorizer = TfidfVectorizer(tokenizer=preprocess_text)
        self.tfidf_matrix = None
        self.questions = [item['question'] for item in self.knowledge_base]
        self.answers = [item['answer'] for item in self.knowledge_base]

    def _load_knowledge_base(self):
        """Loads the knowledge base from the specified JSON file.
        """
        try:
            with open(self.knowledge_base_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"An error occurred: {e}")
            return []


    def train(self):
        """
        Trains the chatbot by fitting the TfidfVectorizer on the questions
        from the knowledge base and creating the TF-IDF matrix.
        """
        if not self.questions:
            print("Warning: No questions found in the knowledge base. Training cannot proceed.")
            return
        print("Training chatbot...")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.questions)
        print("Training complete.")

    def get_response(self, user_query, threshold=0.2):
        """
        Finds the best response for a given user query.
        """

        if self.tfidf_matrix is None:
            return "The chatbot has not been trained yet. Please run the train() method."

        # Preprocess and vectorize the user's query
        query_vector = self.vectorizer.transform([user_query])

        # Calculate cosine similarity between the query and all questions
        cosine_similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        # Find the index of the best match
        best_match_index = cosine_similarities.argmax()
        best_score = cosine_similarities[best_match_index]

        # Return the answer if the score is above the threshold
        if best_score > threshold:
            return self.answers[best_match_index]
        else:
            return "I'm sorry, I don't understand that question. Please try rephrasing."