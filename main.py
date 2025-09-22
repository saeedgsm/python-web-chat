from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flask_cors import CORS


app = Flask(__name__)
CORS(app)
# دیتای سوالات پرتکرار
faq = [
    {"question": "چطور سفارش ثبت کنم؟", "answer": "وارد صفحه محصول شوید و روی دکمه خرید کلیک کنید."},
    {"question": "ارسال چند روزه انجام میشه؟", "answer": "بین ۲ تا ۴ روز کاری بسته به شهر مقصد."},
    {"question": "آیا محصول گارانتی دارد؟", "answer": "بله، تمام محصولات دارای گارانتی معتبر هستند."},
    {"question": "چطور با پشتیبانی تماس بگیرم؟", "answer": "از طریق فرم تماس یا شماره تلفن درج‌شده در سایت."}
]

# تابع پیدا کردن پاسخ مناسب
def get_best_answer(user_question):
    questions = [item["question"] for item in faq]
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    vectors = vectorizer.fit_transform(questions + [user_question])
    similarities = cosine_similarity(vectors[-1], vectors[:-1])
    best_match_index = similarities.argmax()
    best_score = similarities[0][best_match_index]

    print("🔍 شباهت:", best_score)

    if best_score < 0.3:
        return "متوجه سوال شما نشدم. لطفاً سوال مرتبط با خدمات یا محصولات سایت بپرسید."
    return faq[best_match_index]["answer"]


# مسیر API
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_question = data.get("question", "")
    if not user_question:
        return jsonify({"error":"سوال ارسال نشده"}), 400
    answer = get_best_answer(user_question)
    return jsonify({"answer": answer})



# اجرای سرور
if __name__ == "__main__":
    app.run(debug=True)