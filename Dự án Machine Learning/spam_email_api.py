from flask import Flask, request, jsonify, render_template
from spam_email_classifier import SpamEmailClassifier

app = Flask(__name__, template_folder='templates')  # chỉ rõ thư mục templates

# Tải mô hình
classifier = SpamEmailClassifier()
classifier.load_model('spam_classifier.pkl')

# 🟢 Route trang chủ (hiển thị HTML)
@app.route('/', methods=['GET'])
def index():
    return render_template('spam_email_classifier.html')  # phải đặt file này trong thư mục "templates/"

# 🔵 Route phân loại email
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    email_text = data.get('email', '')
    if not email_text:
        return jsonify({'result': 'Vui lòng nhập nội dung email!'})
    processed = classifier.preprocess_text(email_text)
    vectorized = classifier.vectorizer.transform([processed]).toarray()
    pred = classifier.model.predict(vectorized)
    result = 'SPAM' if pred[0] == 1 else 'KHÔNG PHẢI SPAM'
    return jsonify({'result': result})

@app.route('/accuracy', methods=['GET'])
def accuracy():
    acc = getattr(classifier, 'accuracy', None)
    if acc is not None:
        percent = round(acc * 100, 2)
        return jsonify({'accuracy': f"{acc:.2f}", 'percent': percent})
    return jsonify({'accuracy': None, 'percent': None})

if __name__ == '__main__':
    app.run(debug=True)