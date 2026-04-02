# YZM304 Wine Classification Project

## Introduction

Bu proje, Ankara Üniversitesi YZM304 Derin Öğrenme dersi için hazırlanmış çok sınıflı sınıflandırma ödevidir. Amaç, `sklearn.datasets.load_wine` veri setindeki 3 üzüm şarabı sınıfını çok katmanlı algılayıcı ağlarıyla tahmin etmektir. Projede aynı problem üç farklı yaklaşımla çözülmüştür: NumPy ile sıfırdan yazılmış bir MLP, `scikit-learn` tabanlı `MLPClassifier` ve PyTorch ile kurulan eşdeğer bir MLP. Tasarımda laboratuvardaki temel akış korunmuş, ancak doğrudan kopyalama yerine daha modüler ve raporlanabilir bir proje yapısı kurulmuştur. Veri seti repo bütünlüğü ve tekrar üretilebilirlik için ayrıca [data/raw/wine.csv](/Users/elifsena/yzm304_wine_project/data/raw/wine.csv) altında saklanmaktadır.

## Methods

Veri seti 178 örnek ve 13 sayısal özellikten oluşmaktadır. Proje kodu önce repodaki [data/raw/wine.csv](/Users/elifsena/yzm304_wine_project/data/raw/wine.csv) dosyasını okumaya çalışır; bu dosya yoksa güvenli fallback olarak `sklearn.datasets.load_wine` kullanılır. Veri açıklaması ayrıca [data/README_data.txt](/Users/elifsena/yzm304_wine_project/data/README_data.txt) içinde verilmiştir. Bölme işlemi stratified olarak gerçekleştirilmiş ve sabit `random_seed=42` kullanılmıştır. Oranlar `train=0.60`, `validation=0.20`, `test=0.20` olacak şekilde ayarlanmıştır. İki ön işleme senaryosu üretilmiştir:

- `raw`: Ham özellikler doğrudan kullanılır.
- `scaled`: Eğitim verisi üzerinde fit edilen `StandardScaler` ile standardizasyon uygulanır.

NumPy tarafında softmax çıktı katmanı ve cross-entropy kaybı kullanan sıfırdan bir MLP yazılmıştır. Desteklenen mimariler şunlardır:

- `baseline`: `13 -> 16 -> 3`
- `wide`: `13 -> 32 -> 3`
- `deep`: `13 -> 32 -> 16 -> 3`
- `regularized`: `13 -> 32 -> 16 -> 3`, ek olarak `L2=0.001`

NumPy modelleri mini-batch SGD ile eğitilir. Deney konfigürasyonları:

- `numpy_baseline_raw`: `learning_rate=0.0001`, `epochs=300`, `batch_size=16`
- `numpy_baseline_scaled`: `learning_rate=0.01`, `epochs=300`, `batch_size=16`
- `numpy_wide_scaled`: `learning_rate=0.01`, `epochs=300`, `batch_size=16`
- `numpy_deep_scaled`: `learning_rate=0.01`, `epochs=350`, `batch_size=16`
- `numpy_deep_scaled_l2`: `learning_rate=0.01`, `epochs=350`, `batch_size=16`, `L2=0.001`

`scikit-learn` tarafında `MLPClassifier` kullanılmıştır. Yapı NumPy derin modele benzer şekilde `hidden_layer_sizes=(32, 16)` seçilmiştir. Eğitim tek epoch’luk artımlı `partial_fit` adımları ile yürütülmüş, böylece her epoch sonunda eğitim ve doğrulama kaybı/doğruluğu kaydedilmiştir. Optimizer olarak kararlı eğitim için `adam` seçilmiştir. Konfigürasyon:

- `sklearn_scaled`: `learning_rate_init=0.001`, `epochs=300`, `batch_size=16`, `alpha=0.0001`

PyTorch tarafında aynı derin mimari (`13 -> 32 -> 16 -> 3`) ReLU aktivasyonlarıyla kurulmuştur. Kayıp fonksiyonu `CrossEntropyLoss`, optimizer ise `SGD` seçilmiştir. Konfigürasyon:

- `pytorch_scaled`: `learning_rate=0.01`, `epochs=300`, `batch_size=16`, `weight_decay=0.0001`

Tüm deneylerde epoch bazlı `train_loss`, `val_loss`, `train_accuracy`, `val_accuracy` kaydedilir. Nihai test değerlendirmesinde `accuracy`, `macro precision`, `macro recall`, `macro F1` ve `confusion matrix` üretilir. Çıktılar `outputs/tables`, `outputs/figures` ve `outputs/reports` altında saklanır.

Test edilen ortam:

- Python `3.11.8`

Kurulum:

```bash
pip install -r requirements.txt
```

Projeyi çalıştırmak için:

```bash
python -m src.run_all
```

Testler için:

```bash
python -m unittest discover -s tests
```

## Results

`python -m src.run_all` komutu çalıştırıldığında her deney için aşağıdaki dosyalar otomatik üretilir:

- Eğitim geçmişi CSV dosyası
- Confusion matrix CSV dosyası
- Confusion matrix PNG heatmap dosyası
- Eğitim/doğrulama eğrileri PNG görseli
- Metin tabanlı deney raporu
- Tüm deneyleri birleştiren `outputs/tables/summary_results.csv`

Bu projede elde edilen test sonuçları aşağıdadır:

| Experiment | Preprocessing | Architecture | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | Loss |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NumPy Baseline | Raw | `13-16-3` | 0.6389 | 0.5560 | 0.6008 | 0.5497 | 0.7570 |
| NumPy Baseline | Scaled | `13-16-3` | 0.9722 | 0.9778 | 0.9667 | 0.9710 | 0.0861 |
| NumPy Wide | Scaled | `13-32-3` | 0.9722 | 0.9778 | 0.9667 | 0.9710 | 0.0713 |
| NumPy Deep | Scaled | `13-32-16-3` | 0.9722 | 0.9778 | 0.9667 | 0.9710 | 0.0812 |
| NumPy Deep + L2 | Scaled | `13-32-16-3` | 0.9722 | 0.9778 | 0.9667 | 0.9710 | 0.0802 |
| scikit-learn MLP | Scaled | `13-32-16-3` | 0.9722 | 0.9778 | 0.9667 | 0.9710 | 0.0714 |
| PyTorch MLP | Scaled | `13-32-16-3` | 0.9722 | 0.9778 | 0.9667 | 0.9710 | 0.0629 |

Özet tabloya göre standardizasyon kritik rol oynamıştır. Ham veri ile eğitilen NumPy temel model %63.89 doğrulukta kalırken, ölçeklenmiş veri kullanılan tüm gelişmiş deneyler %97.22 test doğruluğuna ulaşmıştır. Nihai teslim açısından en iyi model olarak `pytorch_scaled` seçilmiştir; çünkü en yüksek doğruluk grubunda yer alırken en düşük test loss değerini (`0.0629`) üretmiştir. Ölçeklenmiş deneylerde tek hata, test kümesindeki bir sınıf-2 örneğinin sınıf-1 olarak tahmin edilmesidir; bu nedenle confusion matrix yapısı çoğu deneyde şu deseni vermiştir:

```text
12 0 0
0 14 0
0 1 9
```

Repo içinde örnek artefact olarak şu dosyalar özellikle bırakılmıştır:

- [outputs/tables/summary_results.csv](/Users/elifsena/yzm304_wine_project/outputs/tables/summary_results.csv)
- [outputs/figures/numpy_baseline_raw_curves.png](/Users/elifsena/yzm304_wine_project/outputs/figures/numpy_baseline_raw_curves.png)
- [outputs/figures/pytorch_scaled_curves.png](/Users/elifsena/yzm304_wine_project/outputs/figures/pytorch_scaled_curves.png)
- [outputs/figures/numpy_baseline_raw_confusion_matrix.png](/Users/elifsena/yzm304_wine_project/outputs/figures/numpy_baseline_raw_confusion_matrix.png)
- [outputs/figures/pytorch_scaled_confusion_matrix.png](/Users/elifsena/yzm304_wine_project/outputs/figures/pytorch_scaled_confusion_matrix.png)
- [outputs/reports/numpy_baseline_raw_report.txt](/Users/elifsena/yzm304_wine_project/outputs/reports/numpy_baseline_raw_report.txt)
- [outputs/reports/pytorch_scaled_report.txt](/Users/elifsena/yzm304_wine_project/outputs/reports/pytorch_scaled_report.txt)

## Discussion

Bu proje, aynı çok sınıflı problemi üç farklı seviyede soyutlama ile çözmeyi amaçlar. Sonuçlar, küçük ve iyi ayrılabilir veri kümelerinde veri ölçeklemenin mimari değişikliklerden daha belirleyici olabildiğini göstermektedir. Basit NumPy `baseline` modelinin ham veride zayıf kalması, gradyan tabanlı yöntemlerin özellik ölçeklerine duyarlılığıyla uyumludur. Standardizasyon sonrası hem daha geniş hem daha derin NumPy modelleri belirgin iyileşme göstermiştir.

Overfitting ve underfitting yorumu için kaydedilen epoch bazlı eğriler incelendiğinde, ölçeklenmiş deneylerde eğitim ve doğrulama metriklerinin birbirine yakın seyrettiği görülmektedir; bu nedenle ciddi bir aşırı uyum oluşmamıştır. L2 düzenlileştirme son test doğruluğunu artırmamış olsa da kaybı hafifçe düşürmüş ve eğrileri daha dengeli hale getirmiştir. `scikit-learn` ve PyTorch sonuçlarının NumPy derin modele çok yakın olması, sıfırdan yazılan MLP implementasyonunun mantıksal olarak doğru çalıştığını desteklemektedir.
