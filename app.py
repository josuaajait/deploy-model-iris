from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Muat model yang sudah dilatih oleh train_model.py
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

KELAS = ["Setosa", "Versicolor", "Virginica"]
FITUR = [
    ("sepal_length", "Panjang Sepal (cm)", 5.1),
    ("sepal_width", "Lebar Sepal (cm)", 3.5),
    ("petal_length", "Panjang Petal (cm)", 1.4),
    ("petal_width", "Lebar Petal (cm)", 0.2),
]


@app.route("/")
def index():
    return render_template("index.html", fitur=FITUR, nilai={}, hasil=None, error=None)


@app.route("/predict", methods=["POST"])
def predict():
    """Ambil input dari form, prediksi jenis bunga, tampilkan hasilnya."""
    nilai = {nama: request.form.get(nama, "").strip() for nama, _, _ in FITUR}
    try:
        data = [float(nilai[nama].replace(",", ".")) for nama, _, _ in FITUR]
        if any(x <= 0 or x > 30 for x in data):
            raise ValueError
    except ValueError:
        error = "Semua ukuran harus berupa angka antara 0 dan 30 cm."
        return render_template("index.html", fitur=FITUR, nilai=nilai, hasil=None, error=error)

    kelas = int(model.predict([data])[0])
    proba = model.predict_proba([data])[0]
    hasil = {
        "kelas": KELAS[kelas],
        "proba": [(KELAS[i], round(p * 100, 1)) for i, p in enumerate(proba)],
    }
    return render_template("index.html", fitur=FITUR, nilai=nilai, hasil=hasil, error=None)


if __name__ == "__main__":
    app.run(debug=True)
