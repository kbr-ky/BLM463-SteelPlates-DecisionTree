# BLM0463 Veri Madenciliğine Giriş Proje Ödevi

## Proje Başlığı
Decision Tree Algoritması ile Steel Plates Faults Veri Seti Üzerinde Hata Türü Sınıflandırması

## Öğrenci Bilgileri
- Ad Soyad: Kübra Kaya
- Öğrenci No: 23360859736
- Ders: BLM0463 Veri Madenciliğine Giriş
- Yöntem: Decision Tree Based Methods
- Veri Seti: Steel Plates Faults

## Projenin Amacı
Bu projede UCI Machine Learning Repository üzerinde yer alan Steel Plates Faults veri seti kullanılarak çelik levhalarda oluşan yüzey hata türlerinin sınıflandırılması amaçlanmıştır.

## Kullanılan Yöntem
Projede sınıflandırma yöntemi olarak Decision Tree algoritması kullanılmıştır. Model performansını artırmak için GridSearchCV ile hiperparametre optimizasyonu yapılmıştır.

## Veri Seti
Steel Plates Faults veri seti:
- 1941 örnek
- 27 bağımsız özellik
- 7 hata sınıfı

Hata sınıfları:
- Pastry
- Z_Scratch
- K_Scratch
- Stains
- Dirtiness
- Bumps
- Other_Faults

## Değerlendirme Metrikleri
Model performansı aşağıdaki metriklerle değerlendirilmiştir:
- Accuracy
- Precision
- Recall / Sensitivity
- Specificity
- F1-score

## Proje Dosyaları
- `main.py`: Projenin ana Python kod dosyası
- `requirements.txt`: Gerekli Python kütüphaneleri
- `figures/`: Kod çalıştırıldığında oluşturulan grafiklerin kaydedileceği klasör
- `model_performance_results.csv`: Model performans sonuçları
- `class_based_specificity_results.csv`: Sınıf bazlı specificity sonuçları
- `feature_importance_top_15.csv`: En önemli 15 özellik

## Çalıştırma Adımları

Önce gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

Sonra ana dosyayı çalıştırın:

```bash
python main.py
```

Kod çalıştırıldığında grafikler `figures` klasörü içine kaydedilir.

## Kaynaklar
- Buscema, M., Terzi, S., & Tastle, W. (2010). Steel Plates Faults [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5J88N.
- Kazemi, M. A. A., Hajian, S., & Kiani, N. (2018). Quality Control and Classification of Steel Plates Faults Using Data Mining. Applied Mathematics & Information Sciences Letters, 6(2), 59–67. DOI: 10.18576/amisl/060202.
