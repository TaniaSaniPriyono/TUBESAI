import joblib
# ============================================================
# TUBES MACHINE LEARNING
# KLASIFIKASI TINGKAT STRES MAHASISWA
# MENGGUNAKAN ALGORITMA K-NEAREST NEIGHBOR (KNN)
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# 1. MEMBACA DATASET
# ============================================================

print("=" * 65)
print(" KLASIFIKASI TINGKAT STRES MAHASISWA MENGGUNAKAN KNN")
print("=" * 65)

data = pd.read_csv("dataset/dataset_ucalm.csv")

fitur = [
    "Study_Hours_Per_Day",
    "Extracurricular_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Social_Hours_Per_Day",
    "Physical_Activity_Hours_Per_Day"
]

target = "Stress_Level"

print("\n[1] DATASET BERHASIL DIBACA")
print(data.head())

print("\nJumlah seluruh data:", len(data))



# ============================================================
# 2. PEMERIKSAAN DAN VALIDASI DATA
# ============================================================

print("\n[2] PEMERIKSAAN DATASET")

# Memastikan semua kolom tersedia
kolom_wajib = fitur + [target]

kolom_hilang = [
    kolom for kolom in kolom_wajib
    if kolom not in data.columns
]

if kolom_hilang:
    raise ValueError(f"Kolom tidak ditemukan: {kolom_hilang}")

# Mengambil hanya kolom yang digunakan
data = data[kolom_wajib].copy()

# Mengubah fitur menjadi numerik
for kolom in fitur:
    data[kolom] = pd.to_numeric(
        data[kolom], errors="coerce"
    )

# Memeriksa data kosong
print("\nJumlah data kosong:")
print(data.isnull().sum())

if data.isnull().sum().sum() > 0:
    raise ValueError("Dataset memiliki data kosong atau nilai non-numerik!")

# Memeriksa nilai tidak valid
if not data[fitur].apply(
    lambda kolom: kolom.map(lambda x: pd.notna(x) and x != float("inf") and x != float("-inf"))
).all().all():
    raise ValueError("Dataset memiliki nilai tidak valid!")

# Memeriksa jumlah data
print("\nJumlah seluruh data:", len(data))

if len(data) < 100:
    raise ValueError("Dataset minimal harus memiliki 100 sampel!")

# Memeriksa jumlah kelas
print("\nDistribusi tingkat stres:")
print(data[target].value_counts())

if data[target].nunique() < 2:
    raise ValueError("Dataset harus memiliki minimal 2 kelas!")

if data[target].value_counts().min() < 5:
    raise ValueError("Setiap kelas minimal harus memiliki 5 data!")

# Memeriksa rentang nilai fitur
rentang_fitur = {kolom: (0, 24) for kolom in fitur}

for kolom, (minimum, maksimum) in rentang_fitur.items():
    if not data[kolom].between(minimum, maksimum).all():
        raise ValueError(
            f"Nilai {kolom} harus berada antara {minimum} dan {maksimum}!"
        )

print("\nVALIDASI DATASET BERHASIL!")


# ============================================================
# 3. MEMISAHKAN FITUR DAN TARGET
# ============================================================

X = data[fitur]
y = data[target]

print("\n[3] PEMISAHAN FITUR DAN TARGET")
print("Fitur input:", fitur)
print("Target:", target)


# ============================================================
# 4. MEMBAGI DATA TRAINING DAN TESTING
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n[4] PEMBAGIAN DATA")
print("Data training:", len(X_train))
print("Data testing :", len(X_test))


# ============================================================
# 5. MEMBUAT PIPELINE NORMALISASI DAN KNN
# ============================================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])


# ============================================================
# 6. PENGUJIAN NILAI K
# ============================================================

print("\n[5] PENGUJIAN NILAI K")
print("-" * 50)

parameter = {
    "knn__n_neighbors": [3, 5, 7, 9]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

hasil_k = grid_search.cv_results_

nilai_k = hasil_k["param_knn__n_neighbors"]
akurasi_cv = hasil_k["mean_test_score"]

for k, skor in zip(nilai_k, akurasi_cv):
    print(f"K = {k} | Akurasi Cross Validation = {skor * 100:.2f}%")

k_terbaik = grid_search.best_params_["knn__n_neighbors"]

print("\nNilai K terbaik:", k_terbaik)
print(f"Akurasi CV terbaik: {grid_search.best_score_ * 100:.2f}%")


# ============================================================
# 7. TRAINING MODEL TERBAIK
# ============================================================

model = grid_search.best_estimator_

# Menyimpan model KNN
os.makedirs("hasil", exist_ok=True)

joblib.dump(model, "hasil/model_knn.pkl")

print("\nModel KNN berhasil disimpan!")

print("\n[6] MODEL KNN BERHASIL DILATIH")
print("Menggunakan K =", k_terbaik)


# ============================================================
# 8. PREDIKSI DATA TESTING
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# ANALISIS KESALAHAN PREDIKSI
# ============================================================

print("\n[ANALISIS KESALAHAN PREDIKSI]")

data_perbandingan = pd.DataFrame({
    "Aktual": y_test.values,
    "Prediksi": y_pred
})

data_salah = data_perbandingan[
    data_perbandingan["Aktual"] != data_perbandingan["Prediksi"]
]

print("\nJumlah prediksi benar:", len(data_perbandingan) - len(data_salah))
print("Jumlah prediksi salah:", len(data_salah))


# ============================================================
# MENYIMPAN HASIL PREDIKSI TESTING
# ============================================================

data_hasil_testing = X_test.copy()

data_hasil_testing["Stres_Aktual"] = y_test.values
data_hasil_testing["Stres_Prediksi"] = y_pred

data_hasil_testing["Keterangan"] = (
    data_hasil_testing["Stres_Aktual"] ==
    data_hasil_testing["Stres_Prediksi"]
).map({
    True: "Benar",
    False: "Salah"
})


os.makedirs("hasil", exist_ok=True)

data_hasil_testing.to_csv(
    "hasil/hasil_prediksi_testing.csv",
    index=False
)

print("\nHasil prediksi testing berhasil disimpan!")

if len(data_salah) > 0:
    print("\nData yang salah diprediksi:")
    print(data_salah)
else:
    print("\nSemua data testing berhasil diprediksi dengan benar.")


print("\n[7] HASIL PREDIKSI")
print("Data aktual   :", list(y_test))
print("Data prediksi :", list(y_pred))


# ============================================================
# 9. EVALUASI MODEL
# ============================================================

akurasi = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

print("\n[8] HASIL EVALUASI MODEL")
print("-" * 50)
print(f"Akurasi   : {akurasi * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")


# ============================================================
# 10. CLASSIFICATION REPORT
# ============================================================

labels = ["Low", "Moderate", "High"]

print("\n[9] CLASSIFICATION REPORT")

report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    zero_division=0
)

print(report)


# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

os.makedirs("hasil", exist_ok=True)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Confusion Matrix - KNN")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.tight_layout()

plt.savefig("hasil/confusion_matrix.png", dpi=300)

print("\n[10] CONFUSION MATRIX DISIMPAN")


# ============================================================
# 12. GRAFIK PERBANDINGAN NILAI K
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(nilai_k),
    [skor * 100 for skor in akurasi_cv],
    marker="o",
    linewidth=2
)

plt.title("Perbandingan Nilai K pada Algoritma KNN")
plt.xlabel("Nilai K")
plt.ylabel("Akurasi Cross Validation (%)")
plt.xticks(list(nilai_k))
plt.grid(True)

plt.tight_layout()
plt.savefig("hasil/grafik_perbandingan_k.png", dpi=300)

print("[11] GRAFIK PERBANDINGAN K DISIMPAN")


# ============================================================
# 13. MENYIMPAN HASIL PENGUJIAN
# ============================================================

hasil_pengujian = pd.DataFrame({
    "Nilai K": list(nilai_k),
    "Akurasi Cross Validation (%)": [
        skor * 100 for skor in akurasi_cv
    ]
})

hasil_pengujian.to_csv(
    "hasil/hasil_pengujian_k.csv",
    index=False
)

print("[12] HASIL PENGUJIAN K DISIMPAN")


# BASELINE
from sklearn.dummy import DummyClassifier

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
y_dummy = dummy.predict(X_test)

print("\n[BASELINE]")
print(f"Baseline akurasi : {accuracy_score(y_test, y_dummy) * 100:.2f}%")
print(f"Baseline F1 macro: {f1_score(y_test, y_dummy, average='macro') * 100:.2f}%")

i = grid_search.best_index_
print(f"CV: {hasil_k['mean_test_score'][i] * 100:.2f}% ± {hasil_k['std_test_score'][i] * 100:.2f}%")


# ============================================================
# 14. PREDIKSI MAHASISWA BARU SECARA INTERAKTIF
# ============================================================

print("\n[13] PREDIKSI TINGKAT STRES MAHASISWA BARU")
print("-" * 50)

nilai = {}
for kolom in fitur:
    nilai[kolom] = float(input(f"Masukkan {kolom}: "))
    if not 0 <= nilai[kolom] <= 24:
        raise ValueError(f"{kolom} harus 0-24!")

data_baru = pd.DataFrame([nilai])

hasil_prediksi = model.predict(data_baru[fitur])

print("\nHASIL PREDIKSI MAHASISWA")
print(data_baru.to_string(index=False))
print("\nTINGKAT STRES:", hasil_prediksi[0])

# ============================================================
# 15. MENAMPILKAN HASIL GRAFIK
# ============================================================

print("\nMenampilkan grafik hasil evaluasi...")

plt.show()


# ============================================================
# 16. PROGRAM SELESAI
# ============================================================

print("\n" + "=" * 65)
print(" PROGRAM KLASIFIKASI KNN BERHASIL DIJALANKAN")
print("=" * 65)

print("\nFile hasil tersimpan di folder 'hasil'.")
