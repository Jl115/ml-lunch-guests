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
│   ├── data/
│   │   ├── data_generator.py   # ✅ Daten-Generierung (neues Format)
│   │   └── data_loader.py      # ⬜ DataLoader mit TODOs
│   └── models/
│       └── linear_regression.py  # ⬜ Modell mit TODOs
├── data/
│   └── raw/                    # ✅ Generierte Daten
│       └── lunch_guests_weekly.csv  # ✅ Neues Format
└── tests/                      # (leer für deine Tests)
```

---

## 📊 Daten-Format

**Dein Format:**
```csv
kw,monday,tuesday,wednesday,thursday,friday,total
01,23,33,45,22,11,88
02,25,35,47,24,12,93
03,24,36,44,23,13,89
...
```

**Spalten:**
- `kw` - Kalenderwoche (1-104)
- `monday` - Gäste am Montag
- `tuesday` - Gäste am Dienstag
- `wednesday` - Gäste am Mittwoch
- `thursday` - Gäste am Donnerstag
- `friday` - Gäste am Freitag
- `total` - Gesamte Gäste pro Woche

**Statistik (104 Wochen, Seed=42):**
- Montag: Ø 35.0 Gäste
- Dienstag: Ø 51.1 Gäste
- Mittwoch: Ø 56.1 Gäste (meiste Gäste)
- Donnerstag: Ø 51.4 Gäste
- Freitag: Ø 27.7 Gäste (wenigste Gäste)
- Total pro Woche: Ø 221.3 Gäste

---

## 📓 Notebook Struktur

### 0. Setup & Imports ✅
- Eigene Module importieren
- Daten-Pfade einrichten

### 1. Setup & Daten ✅
- Daten generieren im neuen Format
- Visualisierung aller Wochentage

### 2. Wochentag auswählen ⬜
- Wochentag wählen (monday, tuesday, etc.)
- Daten für Training extrahieren

### 3. Hyperparameter ⬜
- Lernrate (alpha) definieren
- Epochen-Anzahl definieren

### 4. Modell Initialisierung ⬜
- LinearRegression-Modell erstellen
- Parameter initialisieren (m, b)

### 5. Trainingsschleife ⬜
- Forward Pass
- Loss-Berechnung (MSE)
- Gradienten-Berechnung (dm, db)
- Parameter-Update

### 6. Evaluierung ⬜
- Vorhersage für KW 105
- R² Score berechnen

### 7. Visualisierung ⬜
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
- ✅ Wie man mit tabellarischen Daten arbeitet (kw, monday, tuesday, ...)

---

## 🚀 Next Steps

1. **Öffne das Notebook:**
   ```bash
   jupyter notebook notebooks/01_linear_regression_from_scratch.ipynb
   ```

2. **Wähle einen Wochentag:**
   - Tuesday (Ø 51 Gäste) - gute Wahl für Start
   - Wednesday (Ø 56 Gäste) - die meisten Gäste
   - Friday (Ø 28 Gäste) - die wenigsten Gäste

3. **Implementiere die TODOs:**
   - Öffne `src/models/linear_regression.py`
   - Fülle alle TODO-Kommentare aus
   - Verwende die Formeln aus diesem README

4. **Teste dein Code:**
   - Führe alle Notebook-Zellen aus
   - Analysiere die Visualisierungen
   - Vergleiche mit den echten Daten

5. **Erweitere das Projekt:**
   - Trainiere für alle Wochentage
   - Vergleiche die Parameter (m, b) pro Tag
   - Sage Gesamte pro Woche vorher (total Spalte)

---

## 📚 Ressourcen

**Empfohlene Videos:**
- [StatQuest: Linear Regression](https://www.youtube.com/watch?v=nk2CQITm_eo)
- [StatQuest: Gradient Descent](https://www.youtube.com/watch?v=sDv4f4s2SB8)

**Dokumentation:**
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/contents.html)

---

## 🤖 Automated PR Review

Dieses Projekt hat einen automatischen PR Review Bot!

**Bei jedem Pull Request:**
- ✅ Python Syntax Check
- ✅ TODO Counter & Locations
- ✅ Notebook Validation
- ✅ Data Files Check
- ✅ Project Structure Check
- ✅ Educational Feedback

Der Bot postet automatisch Kommentare mit:
- Status aller Checks
- Liste der offenen TODOs
- Implementierungs-Anleitung
- Nächste Schritte

---

*Erstellt: 2026-03-30*  
*Projekt: ML from Scratch Learning*  
*Paketmanager: uv*  
*GitHub: https://github.com/Jl115/ml-lunch-guests*  
*Daten-Format: kw, monday, tuesday, wednesday, thursday, friday, total*
