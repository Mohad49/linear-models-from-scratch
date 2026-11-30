"""
test_metrics.py
metrics.py fonksiyonlarını (1) derste çözülen örneklerle ve
(2) sklearn.metrics ile karşılaştırarak doğrular.

Bu dosya HAZIR verilmiştir; değiştirmeniz gerekmez.
Çalıştırma:  python test_metrics.py
Raporunuza bu çıktının ekran görüntüsünü ekleyiniz.

Makine Öğrenmesi - 3. Ödev | Dr. Öğr. Üyesi Ramin Abbaszadi
"""
import numpy as np
from sklearn import metrics as skm
import metrics as my

results = []


def check(name, got_fn, expected, tol=1e-3):
    """got_fn: sonucu döndüren fonksiyon (hata yakalamak için lambda)."""
    try:
        got = got_fn()
        ok = np.allclose(got, expected, atol=tol)
        status = "PASS" if ok else "FAIL"
        detail = f"beklenen={np.round(expected, 4)}  bulunan={np.round(got, 4)}"
    except NotImplementedError:
        status, detail = "TODO", "henüz yazılmadı"
    except Exception as e:
        status, detail = "HATA", f"{type(e).__name__}: {e}"
    results.append(status)
    print(f"[{status:4}] {name:<45} {detail}")


# -----------------------------------------------------------------------------
print("\n=== 1) Ders örneği: Hava sıcaklığı (4. Hafta) ===")
y = np.array([22.1, 24.3, 19.8, 21.0, 20.5])
p = np.array([21.9, 23.5, 20.4, 20.7, 21.0])
check("MAE", lambda: my.mae(y, p), 0.48)
check("MSE", lambda: my.mse(y, p), 0.276)
check("RMSE", lambda: my.rmse(y, p), 0.5254)
check("MedAE", lambda: my.medae(y, p), 0.5)
check("R2", lambda: my.r2_score(y, p), 0.8881)

print("\n=== 2) Ders örneği: Aykırı değer (y_pred[4] = 25.0) ===")
p2 = p.copy(); p2[4] = 25.0
check("MAE (aykırı)", lambda: my.mae(y, p2), 1.28)
check("MSE (aykırı)", lambda: my.mse(y, p2), 4.276)
check("RMSE (aykırı)", lambda: my.rmse(y, p2), 2.0678)
check("MedAE (aykırı)", lambda: my.medae(y, p2), 0.6)
check("R2 (aykırı, negatif)", lambda: my.r2_score(y, p2), -0.7337)

# -----------------------------------------------------------------------------
print("\n=== 3) Ders örneği: Kanser taraması (TP=35, TN=50, FP=10, FN=5) ===")
yt = np.array([1] * 35 + [0] * 50 + [0] * 10 + [1] * 5)
yp = np.array([1] * 35 + [0] * 50 + [1] * 10 + [0] * 5)
check("Hata matrisi [[TN,FP],[FN,TP]]",
      lambda: my.confusion_matrix(yt, yp, 2), np.array([[50, 10], [5, 35]]))
check("Doğruluk", lambda: my.accuracy(yt, yp), 0.85)
check("Kesinlik (binary)", lambda: my.precision(yt, yp), 35 / 45)
check("Duyarlılık (binary)", lambda: my.recall(yt, yp), 35 / 40)
check("F1 (binary)", lambda: my.f1(yt, yp), 0.8235)
check("Kesinlik (sınıf bazlı, None)",
      lambda: my.precision(yt, yp, average=None), [50 / 55, 35 / 45])
check("Kesinlik (macro)", lambda: my.precision(yt, yp, average="macro"),
      (50 / 55 + 35 / 45) / 2)
check("Kesinlik (weighted)", lambda: my.precision(yt, yp, average="weighted"),
      50 / 55 * 0.6 + 35 / 45 * 0.4)
check("Kesinlik (micro) = doğruluk",
      lambda: my.precision(yt, yp, average="micro"), 0.85)

# -----------------------------------------------------------------------------
print("\n=== 4) sklearn ile karşılaştırma (rastgele veri) ===")
rng = np.random.default_rng(42)
yr = rng.normal(50, 10, 200)
pr = yr + rng.normal(0, 5, 200)
check("MAE vs sklearn", lambda: my.mae(yr, pr), skm.mean_absolute_error(yr, pr))
check("MSE vs sklearn", lambda: my.mse(yr, pr), skm.mean_squared_error(yr, pr))
check("MedAE vs sklearn", lambda: my.medae(yr, pr), skm.median_absolute_error(yr, pr))
check("R2 vs sklearn", lambda: my.r2_score(yr, pr), skm.r2_score(yr, pr))

yc = rng.integers(0, 5, 300)
pc = np.where(rng.random(300) < 0.7, yc, rng.integers(0, 5, 300))
check("Hata matrisi (5 sınıf) vs sklearn",
      lambda: my.confusion_matrix(yc, pc, 5), skm.confusion_matrix(yc, pc))
for avg in ["macro", "weighted", "micro"]:
    check(f"Kesinlik ({avg}) vs sklearn",
          lambda a=avg: my.precision(yc, pc, average=a),
          skm.precision_score(yc, pc, average=avg))
    check(f"Duyarlılık ({avg}) vs sklearn",
          lambda a=avg: my.recall(yc, pc, average=a),
          skm.recall_score(yc, pc, average=avg))
    check(f"F1 ({avg}) vs sklearn",
          lambda a=avg: my.f1(yc, pc, average=a),
          skm.f1_score(yc, pc, average=avg))

yb = rng.integers(0, 2, 300)
sb = yb * 0.8 + rng.normal(0, 0.6, 300)
check("AUC vs sklearn",
      lambda: my.auc(*my.roc_curve(yb, sb)[:2]), skm.roc_auc_score(yb, sb))
check("ROC: (0,0) ile başlar, (1,1) ile biter",
      lambda: np.array([*[a[[0, -1]] for a in my.roc_curve(yb, sb)[:2]]]).ravel(),
      np.array([0, 1, 0, 1]))

# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
for s in ["PASS", "FAIL", "HATA", "TODO"]:
    print(f"{s}: {results.count(s)}", end="   ")
print(f"\nToplam: {len(results)} test")
