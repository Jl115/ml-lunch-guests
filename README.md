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

## 📁 Projektstruktur

```
ml-lunch-guests/
├── pyproject.toml              # ✅ uv Konfiguration
├── README.md                   # ✅ Diese Datei
├── notebooks/
│   └── 01_linear_regression_from_scratch.ipynb  # ✅ TODO-Notebook
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_generator.py   # ✅ Daten-Generierung
│   │   └── data_loader.py      # ⬜ DataLoader mit TODOs
│   ├── models/
│   │   ├── __init__.py
│   │   └── linear_regression.py  # ⬜ Modell mit TODOs
│   └── utils/
│       └── __init__.py
├── data/
│   ├── raw/                    # ✅ Generierte Daten
│   │   ├── lunch_guests_all_weekdays.csv
│   │   ├── lunch_guests_tuesday.csv
│   │   └── lunch_guests_wednesday.csv
│   └── processed/              # (für deine Verarbeitung)
└── tests/                      # (für deine Tests)
```

---

## 📓 Notebook Struktur

### 0. Setup & Imports ✅
- Eigene Module importieren
- Daten-Pfade einrichten

### 1. Setup & Daten ✅
- Daten generieren oder laden
- Visualisierung der Rohdaten

### 2. Hyperparameter ⬜
- Lernrate (alpha) definieren
- Epochen-Anzahl definieren

### 3. Modell Initialisierung ⬜
- LinearRegression-Modell erstellen
- Parameter initialisieren (m, b)

### 4. Trainingsschleife ⬜
- Forward Pass
- Loss-Berechnung (MSE)
- Gradienten-Berechnung (dm, db)
- Parameter-Update

### 5. Evaluierung ⬜
- Vorhersage für Woche 105
- R² Score berechnen

### 6. Visualisierung ⬜
- Daten + Regressionsgerade
- Loss über Epochen
- Parameter-Entwicklung

---

## 🧱 Klassen die du implementieren musst

### 1. `src/models/linear_regression.py` - LinearRegression Class

**Methoden mit TODOs:**

```python
class LinearRegression:
    def initialize_parameters(self, seed=42) -> None:
        # TODO: m und b initialisieren
        self.m = None
        self.b = None
    
    def forward_pass(self, X: np.ndarray) -> np.ndarray:
        # TODO: y_pred = m * X + b
        return None
    
    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        # TODO: MSE = (1/n) * Σ(y_pred - y)²
        return None
    
    def compute_gradients(self, X, y_pred, y_true) -> Tuple[float, float]:
        # TODO: dm = (2/n) * Σ((y_pred - y) * X)
        # TODO: db = (2/n) * Σ(y_pred - y)
        return None, None
    
    def update_parameters(self, dm: float, db: float) -> None:
        # TODO: m = m - alpha * dm
        # TODO: b = b - alpha * db
        pass
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        # TODO: Trainingsschleife vervollständigen
        pass
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        # TODO: y_pred = m * X + b
        return None
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        # TODO: R² = 1 - (SS_res / SS_tot)
        return None
```

### 2. `src/data/data_loader.py` - DataLoader Class

**Methoden mit TODOs:**

```python
class DataLoader:
    def train_test_split(self, test_size=0.2, random_state=42):
        # TODO: Split-Index berechnen
        split_idx = None
        
        # TODO: Train/Test Sets erstellen
        X_train = None
        X_test = None
        y_train = None
        y_test = None
        
        return X_train, X_test, y_train, y_test
```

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

### R² Score
```
SS_res = Σ(y - y_pred)²
SS_tot = Σ(y - y_mean)²
R² = 1 - (SS_res / SS_tot)
```

---

## 🎯 Lernziele

Nach diesem Projekt verstehst du:
- ✅ Wie Lineare Regression funktioniert
- ✅ Wie Gradientenabstieg optimiert
- ✅ Was Loss, Gradienten und Learning Rate bedeuten
- ✅ Wie man ML-Algorithmen from scratch implementiert
- ✅ Wie man Daten-Generierung und -Ladung strukturiert
- ✅ Wie man Klassen für ML-Modelle designed

---

## 📊 Daten-Details

**Mock-Daten (2 Jahre):**
- Woche 1-104: Trainingsdaten
- Woche 105: Test/Vorhersage
- Echte Parameter (Tuesday): m=0.3, b=45
- Rauschen: Normalverteilt (Std=5)

**Verfügbare Datensätze:**
- `lunch_guests_tuesday.csv` - 104 Datensätze
- `lunch_guests_wednesday.csv` - 104 Datensätze
- `lunch_guests_all_weekdays.csv` - 520 Datensätze (alle Tage)

**Deine Aufgabe:** Die echten Parameter durch Training finden!

---

## 🚀 Next Steps

1. **Öffne das Notebook:**
   ```bash
   jupyter notebook notebooks/01_linear_regression_from_scratch.ipynb
   ```

2. **Implementiere die TODOs:**
   - Öffne `src/models/linear_regression.py`
   - Fülle alle TODO-Kommentare aus
   - Verwende die Formeln aus diesem README

3. **Teste dein Code:**
   - Führe alle Notebook-Zellen aus
   - Analysiere die Visualisierungen
   - Vergleiche mit echten Parametern (m=0.3, b=45)

4. **Erweitere das Projekt:**
   - Implementiere `train_test_split()` in DataLoader
   - Teste mit verschiedenen Wochentagen
   - Experimentiere mit Hyperparametern

---

## 📚 Ressourcen

**Empfohlene Videos:**
- [StatQuest: Linear Regression](https://www.youtube.com/watch?v=nk2CQITm_eo)
- [StatQuest: Gradient Descent](https://www.youtube.com/watch?v=sDv4f4s2SB8)

**Dokumentation:**
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/contents.html)

---

*Erstellt: 2026-03-29*  
*Projekt: ML from Scratch Learning*  
*Paketmanager: uv*  
*GitHub: https://github.com/Jl115/ml-lunch-guests*
