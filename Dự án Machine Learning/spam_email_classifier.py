import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from langdetect import detect

# Tải dữ liệu stopwords nếu chưa có
nltk.download('stopwords')

# Stopwords cho tiếng Việt
VIETNAMESE_STOPWORDS = set([
    "và", "là", "của", "cho", "có", "trong", "một", "những", "được", "với", "từ", "đến", "khi", "này", "đã", "các", "như", "thì", "bị", "ở", "ra", "vào", "sau", "trước", "nên", "hay", "để", "vì", "rằng", "mà", "đó", "nên", "tại", "bằng", "vậy", "nữa"
])

stemmer_en = PorterStemmer()
stop_words_en = set(stopwords.words('english'))

class SpamEmailClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model = MultinomialNB()
        self.accuracy = 0

    def preprocess_text(self, text, lang=None):
        # Tự động nhận diện ngôn ngữ nếu chưa truyền vào
        if lang is None:
            try:
                lang = detect(text)
            except:
                lang = 'en'
        # Loại bỏ ký tự đặc biệt và số
        text = re.sub(r'[^a-zA-ZÀ-ỹ]', ' ', text)
        text = text.lower()
        words = text.split()
        # Xử lý theo ngôn ngữ
        if lang == 'vi':
            words = [w for w in words if w not in VIETNAMESE_STOPWORDS]
            # Có thể thêm stemming cho tiếng Việt nếu muốn
        elif lang == 'en':
            words = [stemmer_en.stem(w) for w in words if w not in stop_words_en]
        else:
            # Nếu ngôn ngữ khác, chỉ loại stopwords tiếng Anh
            words = [w for w in words if w not in stop_words_en]
        return ' '.join(words)

    def load_and_preprocess_data(self, filepath):
        # Thử nhiều encoding phổ biến
        try:
            data = pd.read_csv(filepath, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                data = pd.read_csv(filepath, encoding='latin1')
            except UnicodeDecodeError:
                data = pd.read_csv(filepath, encoding='windows-1252')
        data = data[['v1', 'v2']]
        data.columns = ['label', 'text']
        # Nhận diện ngôn ngữ cho từng email
        def safe_detect(text):
            try:
                if not isinstance(text, str) or not text.strip():
                    return 'vi'  # hoặc 'en' nếu chủ yếu là tiếng Anh
                return detect(text)
            except:
                return 'vi'
        data['lang'] = data['text'].apply(safe_detect)
        data['text'] = data.apply(lambda row: self.preprocess_text(row['text'], row['lang']), axis=1)
        data['label'] = data['label'].map({'ham': 0, 'spam': 1})
        # Thêm một số email spam mẫu
        extra_spam = [
            "Chúc mừng bạn đã trúng thưởng 100 triệu đồng! Vui lòng cung cấp thông tin cá nhân để nhận giải.",
            "Nhấn vào đây để nhận quà miễn phí từ chương trình khuyến mãi đặc biệt.",
            "Tài khoản ngân hàng của bạn đang gặp vấn đề, vui lòng xác nhận thông tin ngay.",
            "Giảm giá sốc 70% cho tất cả sản phẩm! Click vào đây để mua ngay.",
            "Bạn đã được chọn nhận thẻ quà tặng miễn phí, hãy đăng ký ngay!",
            "Bạn vừa nhận được một khoản tiền lớn, hãy xác nhận để nhận ngay.",
            "Thông báo: Bạn đã thắng giải thưởng đặc biệt, liên hệ ngay để nhận thưởng.",
            "Cơ hội đầu tư sinh lời cao, chỉ dành cho bạn! Đăng ký ngay.",
            "Miễn phí vận chuyển toàn quốc, đặt hàng ngay hôm nay.",
            "Nhận ngay mã giảm giá cực lớn khi mua sản phẩm này."
        ]
        extra_rows = pd.DataFrame([
            {'label': 1, 'text': self.preprocess_text(spam_text, 'vi'), 'lang': 'vi'}
            for spam_text in extra_spam
        ])
        data = pd.concat([data, extra_rows], ignore_index=True)
        X = self.vectorizer.fit_transform(data['text']).toarray()
        y = data['label'].values
        return train_test_split(X, y, test_size=0.2, random_state=42)
            
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def evaluate(self, X_test, y_test):
        y_pred = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        print(f"Độ chính xác: {self.accuracy:.2f}")
        print("\nMa trận nhầm lẫn:")
        print(confusion_matrix(y_test, y_pred))
        print("\nBáo cáo phân loại:")
        print(classification_report(y_test, y_pred, target_names=['Không phải spam', 'Spam']))
        self.plot_results(y_test, y_pred)

    def plot_results(self, y_test, y_pred):
        plt.figure(figsize=(10, 6))
        plt.subplot(1, 2, 1)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Không phải spam', 'Spam'],
                    yticklabels=['Không phải spam', 'Spam'])
        plt.title('Ma trận nhầm lẫn')
        plt.xlabel('Dự đoán')
        plt.ylabel('Thực tế')
        plt.subplot(1, 2, 2)
        plt.bar(['Độ chính xác'], [self.accuracy], color='green')
        plt.ylim(0, 1)
        plt.title('Độ chính xác của mô hình')
        plt.tight_layout()
        plt.show()

    def save_model(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump({'model': self.model, 'vectorizer': self.vectorizer}, f)

    def load_model(self, filename):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.vectorizer = data['vectorizer']

def main():
    classifier = SpamEmailClassifier()
    X_train, X_test, y_train, y_test = classifier.load_and_preprocess_data('spam.csv')
    classifier.train(X_train, y_train)
    classifier.evaluate(X_test, y_test)
    classifier.save_model('spam_classifier.pkl')
    test_emails = [
        # 10 SPAM
        "Bạn đã trúng thưởng 500 triệu đồng! Nhấn vào đây để nhận giải ngay.",
        "Tài khoản ngân hàng của bạn đã bị khóa, xác nhận thông tin để mở lại.",
        "Nhận ngay phiếu mua hàng miễn phí, số lượng có hạn!",
        "Cơ hội đầu tư lợi nhuận cao, đăng ký ngay hôm nay.",
        "Miễn phí khóa học tiếng Anh online, đăng ký nhận ưu đãi.",
        "Congratulations! You have won a free vacation to Hawaii! Click here to claim.",
        "Your account has been compromised. Please verify your information now.",
        "Get a free iPhone by entering your details on our website!",
        "Félicitations! Vous avez gagné une voiture neuve. Cliquez ici pour recevoir votre prix.",
        "Votre compte bancaire est bloqué, confirmez vos informations immédiatement.",
        # 10 HAM
        "Cuộc họp sẽ diễn ra vào lúc 9h sáng mai tại phòng họp lớn.",
        "Mời bạn tham dự sinh nhật của tôi vào cuối tuần này.",
        "Báo cáo tài chính tháng này đã được gửi qua email.",
        "Lớp học tiếng Anh sẽ bắt đầu vào tuần sau.",
        "Cảm ơn bạn đã mua hàng tại cửa hàng của chúng tôi.",
        "The meeting is scheduled for tomorrow at 10am in the main conference room.",
        "Please review the attached document and send me your feedback.",
        "Thank you for your purchase. Your order will be delivered soon.",
        "Votre rendez-vous chez le médecin est confirmé pour demain à 15h.",
        "Merci pour votre retour concernant notre service client.",
    ]
    print("\nDự đoán mẫu:")
    for email in test_emails:
        lang = None
        try:
            lang = detect(email)
        except:
            lang = 'en'
        processed = classifier.preprocess_text(email, lang)
        vectorized = classifier.vectorizer.transform([processed]).toarray()
        pred = classifier.model.predict(vectorized)
        print(f"{'SPAM' if pred[0] == 1 else 'KHÔNG PHẢI SPAM'} ({lang}): {email}")

if __name__ == "__main__":
    main()