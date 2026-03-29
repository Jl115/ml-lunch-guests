# 🍽️ ML Lunch Guests - Linear Regression from Scratch

**Ziel:** Vorhersage der Gästezahlen beim Mittagstisch pro Wochentag

**Methode:** Lineare Regression mit Gradientenabstieg - komplett ohne ML-Bibliotheken!

---

## 🚫 Verboten

- ❌ scikit-learn
- ❌ PyTorch
- ❌ TensorFlow
- ❌ Andere ML-Frameworks

**Ausnahme:** Nur `numpy`, `pandas`, `matplotlib` für Daten & Visualisierung

---

## 📦 Setup mit uv

### 1. Projekt initialisieren

```bash
# Navigiere zum Projekt
cd ~/.openclaw/workspace/Projects/ml-lunch-guests

# Virtuelle Umgebung erstellen
uv venv

# Aktivieren
source .venv/bin/activate  # Linux/Mac
# oder: .venv\Scripts\activate  # Windows

# Abhängigkeiten installieren
uv pip install -e .
```

### 2. Jupyter Notebook starten

```bash
jupyter notebook notebooks/01_linear_regression_from_scratch.ipynb
```

---

## 📓 Notebook Struktur

### 1. Setup & Daten ✅
- Code ist bereitgestellt
- Generiert 2 Jahre Mock-Daten (104 Wochen)
- Gästezahlen mit Trend und Rauschen

### 2. Hyperparameter ⬜
- TODO: Lernrate (alpha) definieren
- TODO: Epochen-Anzahl definieren

### 3. Parameter-Initialisierung ⬜
- TODO: Steigung (m) initialisieren
- TODO: y-Achsenabschnitt (b) initialisieren

### 4. Trainingsschleife ⬜
- TODO: Forward Pass (y_pred = m * X + b)
- TODO: Loss-Berechnung (MSE)
- TODO: Gradienten-Berechnung (dm, db)
- TODO: Parameter-Update (m, b)

### 5. Evaluierung ⬜
- TODO: Vorhersage für Woche 105

### 6. Visualisierung ⬜
- TODO: Plot der Daten + Regressionsgerade
- TODO: Loss über Epochen

---

## 📐 Mathematische Formeln

### Vorhersage
```
y_pred = m * x + b
```

### Loss (Mean Squared Error)
```
loss = (1/n) * Σ(y_pred - y)²
```

### Gradienten
```
dm = (2/n) * Σ((y_pred - y) * X)
db = (2/n) * Σ(y_pred - y)
```

### Parameter-Update
```
m = m - alpha * dm
b = b - alpha * db
```

---

## 🎯 Lernziele

Nach diesem Projekt verstehst du:
- ✅ Wie Lineare Regression funktioniert
- ✅ Wie Gradientenabstieg optimiert
- ✅ Was Loss, Gradienten und Learning Rate bedeuten
- ✅ Wie man ML-Algorithmen from scratch implementiert

---

## 📊 Daten-Details

**Mock-Daten (2 Jahre):**
- Woche 1-104: Trainingsdaten
- Woche 105: Test/Vorhersage
- Echte Parameter: m=0.3, b=45
- Rauschen: Normalverteilt (Std=5)

**Deine Aufgabe:** Die echten Parameter durch Training finden!

---

## 🚀 Next Steps

1. Notebook öffnen
2. TODOs Schritt für Schritt implementieren
3. Mit Hyperparametern experimentieren
4. Visualisierung analysieren
5. Auf andere Wochentage erweitern

---

*Erstellt: 2026-03-29*  
*Projekt: ML from Scratch Learning*  
*Paketmanager: uv*
