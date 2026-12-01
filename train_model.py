"""
Melatih model klasifikasi bunga Iris lalu menyimpannya ke model.pkl.

Jalankan:  python train_model.py
"""
import pickle

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Load dataset (sudah tersedia di scikit-learn, tidak perlu download)
iris = load_iris()
X, y = iris.data, iris.target
print("Fitur :", iris.feature_names)
print("Kelas :", [str(k) for k in iris.target_names])
print("Jumlah data:", X.shape[0])

# 2. Bagi data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Bandingkan beberapa algoritma
kandidat = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

hasil = {}
for nama, model in kandidat.items():
    model.fit(X_train, y_train)
    akurasi = accuracy_score(y_test, model.predict(X_test))
    hasil[nama] = akurasi
    print(f"{nama:22s} akurasi = {akurasi:.2%}")

# 4. Pilih model terbaik
nama_terbaik = max(hasil, key=hasil.get)
model_terbaik = kandidat[nama_terbaik]
print(f"\nModel terbaik: {nama_terbaik} ({hasil[nama_terbaik]:.2%})\n")
print(classification_report(y_test, model_terbaik.predict(X_test), target_names=iris.target_names))

# 5. Simpan model ke file (sama seperti model.pkl di contoh modul)
with open("model.pkl", "wb") as f:
    pickle.dump(model_terbaik, f)
print("Model disimpan ke model.pkl")
