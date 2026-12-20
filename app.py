
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import wordpunct_tokenize
import re

app = Flask(__name__)

# FAQ Dataset
faqs = [
    {
        "question": "What is your name?",
        "answer": "I am an FAQ Chatbot created using Python and NLP."
    },
    {
        "question": "How can I register?",
        "answer": "You can register by visiting our registration page."
    },
    {
        "question": "What courses are available?",
        "answer": "We offer Python, Java, Web Development and Data Science courses."
    },
    {
        "question": "What is the course duration?",
        "answer": "Course duration depends on the selected course."
    },
    {
        "question": "How can I contact support?",
        "answer": "You can contact our support team through email."
    },
    {
        "question": "Do you provide certificates?",
        "answer": "Yes, certificates are provided after successful course completion."
    },
    {
        "question": "What is the fee?",
        "answer": "Course fees depend on the selected program."
    },
    {
        "question": "Can I learn online?",
        "answer": "Yes, you can learn online from anywhere."
    },
    {
        "question": "How can I reset my password?",
        "answer": "Use the Forgot Password option on the login page."
    },
    {
        "question": "Thank you",
        "answer": "You're welcome! Happy learning."
    }
]

# Text preprocessing using NLTK
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = wordpunct_tokenize(text)

    stop_words = {
        "is", "am", "are", "the", "a", "an",
        "what", "how", "can", "i", "you", "your",
        "do", "does", "and", "to", "of", "my"
    }

    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

# Prepare FAQ questions
questions = [faq["question"] for faq in faqs]
cleaned_questions = [clean_text(q) for q in questions]

# Convert questions into numerical vectors
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(cleaned_questions)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_question = request.json.get("message", "").strip()

    if not user_question:
        return jsonify({"answer": "Please enter a question."})

    cleaned_input = clean_text(user_question)

    if not cleaned_input:
        return jsonify({
            "answer": "Please ask a question using meaningful words."
        })

    input_vector = vectorizer.transform([cleaned_input])

    similarities = cosine_similarity(input_vector, faq_vectors)[0]

    best_match_index = similarities.argmax()
    best_score = similarities[best_match_index]

    if best_score < 0.15:
        answer = "Sorry, I could not understand your question. Please try another question."
    else:
        answer = faqs[best_match_index]["answer"]

    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(debug=True)
