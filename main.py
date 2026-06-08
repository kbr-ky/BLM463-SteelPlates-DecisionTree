"""
BLM0463 Veri Madenciliğine Giriş - Proje Ödevi
Decision Tree Algoritması ile Steel Plates Faults Veri Seti Üzerinde Hata Türü Sınıflandırması

Öğrenci: Kübra Kaya
Öğrenci No: 23360859736
Yöntem: Decision Tree Based Methods
Veri Seti: Steel Plates Faults - UCI Machine Learning Repository
"""

# Gerekli kütüphaneler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


# ------------------------------------------------------------
# 1. Veri setinin yüklenmesi
# ------------------------------------------------------------

def load_dataset():
    """
    Steel Plates Faults veri setini UCI Machine Learning Repository üzerinden yükler.
    """
    steel_plates_faults = fetch_ucirepo(id=198)

    X = steel_plates_faults.data.features
    y = steel_plates_faults.data.targets

    # Hedef değişken veri setinde one-hot encoded yapıdadır.
    # Her satırda 1 olan sütun gerçek sınıf etiketi olarak alınır.
    y_single = y.idxmax(axis=1)

    return X, y, y_single


# ------------------------------------------------------------
# 2. Specificity hesaplama
# ------------------------------------------------------------

def calculate_specificity_per_class(y_true, y_pred, class_names):
    """
    Çok sınıflı problemde her sınıf için one-vs-rest yaklaşımıyla specificity hesaplar.
    Specificity = TN / (TN + FP)
    """
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    specificity_values = {}

    for i, class_name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)

        specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
        specificity_values[class_name] = specificity

    return specificity_values


# ------------------------------------------------------------
# 3. Grafik oluşturma fonksiyonları
# ------------------------------------------------------------

def plot_class_distribution(y_single):
    """
    Veri setindeki sınıf dağılımını görselleştirir.
    """
    class_counts = y_single.value_counts()

    plt.figure(figsize=(10, 6))
    bars = plt.bar(class_counts.index, class_counts.values)

    plt.title("Steel Plates Faults Veri Seti - Sınıf Dağılımı")
    plt.xlabel("Hata Sınıfı")
    plt.ylabel("Örnek Sayısı")
    plt.xticks(rotation=45, ha="right")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            str(int(height)),
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()
    plt.savefig("figures/class_distribution.png", dpi=300)
    plt.show()


def plot_confusion_matrix(y_test, y_pred, class_names):
    """
    Nihai model için confusion matrix grafiğini oluşturur.
    """
    cm = confusion_matrix(y_test, y_pred, labels=class_names)

    plt.figure(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", values_format="d", xticks_rotation=45)

    plt.title("Gelişmiş GridSearchCV Decision Tree Confusion Matrix")
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.tight_layout()
    plt.savefig("figures/confusion_matrix.png", dpi=300)
    plt.show()


def plot_feature_importance(model, feature_names, top_n=15):
    """
    Decision Tree modelinde en önemli özellikleri görselleştirir.
    """
    importances = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).head(top_n)

    plt.figure(figsize=(10, 7))
    plt.barh(importance_df["Feature"][::-1], importance_df["Importance"][::-1])

    plt.title("Gelişmiş GridSearchCV Decision Tree - En Önemli 15 Özellik")
    plt.xlabel("Önem Değeri")
    plt.ylabel("Özellik")

    plt.tight_layout()
    plt.savefig("figures/feature_importance.png", dpi=300)
    plt.show()

    return importance_df


def plot_decision_tree_first_levels(model, feature_names, class_names):
    """
    Nihai Decision Tree modelinin ilk üç seviyesini görselleştirir.
    """
    plt.figure(figsize=(22, 12))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=7,
        max_depth=3
    )

    plt.title("Gelişmiş GridSearchCV Decision Tree Modelinin İlk 3 Seviyesi")
    plt.tight_layout()
    plt.savefig("figures/decision_tree_first_3_levels.png", dpi=300)
    plt.show()


# ------------------------------------------------------------
# 4. Ana çalışma akışı
# ------------------------------------------------------------

def main():
    # Veri setini yükle
    X, y_one_hot, y_single = load_dataset()

    print("Veri seti boyutu:", X.shape)
    print("Hedef değişken boyutu:", y_one_hot.shape)
    print("\nSınıf dağılımı:")
    print(y_single.value_counts())

    # Eksik değer kontrolü
    print("\nBağımsız değişkenlerde eksik değer sayısı:", X.isnull().sum().sum())
    print("Hedef değişkende eksik değer sayısı:", y_single.isnull().sum())

    # Sınıf dağılımı grafiği
    plot_class_distribution(y_single)

    # Eğitim-test ayrımı
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_single,
        test_size=0.20,
        random_state=42,
        stratify=y_single
    )

    print("\nEğitim seti örnek sayısı:", X_train.shape[0])
    print("Test seti örnek sayısı:", X_test.shape[0])

    # --------------------------------------------------------
    # Varsayılan Decision Tree modeli
    # --------------------------------------------------------
    default_model = DecisionTreeClassifier(random_state=42)
    default_model.fit(X_train, y_train)

    default_pred = default_model.predict(X_test)
    default_accuracy = accuracy_score(y_test, default_pred)

    print("\nVarsayılan Decision Tree Accuracy:", default_accuracy)

    # --------------------------------------------------------
    # Manuel ayarlanmış Decision Tree modeli
    # --------------------------------------------------------
    manual_model = DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    manual_model.fit(X_train, y_train)

    manual_pred = manual_model.predict(X_test)
    manual_accuracy = accuracy_score(y_test, manual_pred)

    print("Manuel Ayarlanmış Decision Tree Accuracy:", manual_accuracy)

    # --------------------------------------------------------
    # GridSearchCV ile gelişmiş hiperparametre optimizasyonu
    # --------------------------------------------------------
    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 3, 5, 7, 10, 15, 20],
        "min_samples_split": [2, 5, 10, 15, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "class_weight": [None, "balanced"],
        "ccp_alpha": [0.0, 0.001, 0.003, 0.005, 0.01]
    }

    grid_search = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        scoring="accuracy",
        cv=5,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    print("\nEn iyi GridSearchCV parametreleri:")
    print(grid_search.best_params_)

    print("\nEn iyi cross-validation skoru:", grid_search.best_score_)

    # --------------------------------------------------------
    # Nihai model performans metrikleri
    # --------------------------------------------------------
    class_names = list(best_model.classes_)

    accuracy = accuracy_score(y_test, y_pred)

    macro_precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    weighted_precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    weighted_recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    specificity_values = calculate_specificity_per_class(y_test, y_pred, class_names)
    macro_specificity = np.mean(list(specificity_values.values()))

    print("\nNihai Model Performans Sonuçları")
    print("Accuracy:", accuracy)
    print("Macro Precision:", macro_precision)
    print("Macro Recall / Sensitivity:", macro_recall)
    print("Macro F1-score:", macro_f1)
    print("Macro Specificity:", macro_specificity)
    print("Weighted Precision:", weighted_precision)
    print("Weighted Recall / Sensitivity:", weighted_recall)
    print("Weighted F1-score:", weighted_f1)

    print("\nSınıf Bazlı Specificity Değerleri")
    for class_name, specificity in specificity_values.items():
        print(f"{class_name}: {specificity:.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, y_pred, zero_division=0))

    # --------------------------------------------------------
    # Sonuç tablolarını CSV olarak kaydet
    # --------------------------------------------------------
    performance_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Macro Precision",
            "Macro Recall / Sensitivity",
            "Macro F1-score",
            "Macro Specificity",
            "Weighted Precision",
            "Weighted Recall / Sensitivity",
            "Weighted F1-score"
        ],
        "Value": [
            accuracy,
            macro_precision,
            macro_recall,
            macro_f1,
            macro_specificity,
            weighted_precision,
            weighted_recall,
            weighted_f1
        ]
    })

    performance_df.to_csv("model_performance_results.csv", index=False)

    specificity_df = pd.DataFrame({
        "Class": list(specificity_values.keys()),
        "Specificity": list(specificity_values.values())
    })

    specificity_df.to_csv("class_based_specificity_results.csv", index=False)

    # --------------------------------------------------------
    # Görselleştirmeler
    # --------------------------------------------------------
    plot_confusion_matrix(y_test, y_pred, class_names)
    feature_importance_df = plot_feature_importance(best_model, X.columns, top_n=15)
    feature_importance_df.to_csv("feature_importance_top_15.csv", index=False)

    plot_decision_tree_first_levels(best_model, X.columns, class_names)


if __name__ == "__main__":
    main()
