"""
ML Lunch Guests - Linear Regression Model

Lineare Regression from Scratch mit Gradientenabstieg.
"""

import numpy as np
from typing import Tuple, List, Dict


class LinearRegression:
    """
    Lineare Regression mit Gradientenabstieg.
    
    Implementiert von Grund auf ohne scikit-learn, PyTorch oder TensorFlow.
    
    Attributes
    ----------
    alpha : float
        Lernrate
    epochs : int
        Anzahl der Trainingsepochen
    m : float
        Steigung (weight)
    b : float
        y-Achsenabschnitt (bias)
    loss_history : List[float]
        Loss-Werte über die Epochen
    """
    
    def __init__(self, alpha: float = 0.001, epochs: int = 1000):
        """
        Initialisiert die Lineare Regression.
        
        Parameters
        ----------
        alpha : float
            Lernrate (learning rate)
        epochs : int
            Anzahl der Epochen
        """
        self.alpha = alpha
        self.epochs = epochs
        self.m = None
        self.b = None
        self.loss_history = []
        self.m_history = []
        self.b_history = []
    
    def initialize_parameters(self, seed: int = 42) -> None:
        """
        Initialisiert Parameter m und b mit Startwerten.
        
        TODO: Implementiere die Initialisierung
        
        Parameters
        ----------
        seed : int
            Random Seed für Reproduzierbarkeit
        """
        np.random.seed(seed)
        
        # TODO: Initialisiere m und b
        # Hinweis: Du kannst 0 oder kleine zufällige Werte verwenden
        self.m = None  # TODO: Startwert für Steigung
        self.b = None  # TODO: Startwert für y-Achsenabschnitt
        
        print(f"🔧 Parameter initialisiert: m={self.m}, b={self.b}")
    
    def forward_pass(self, X: np.ndarray) -> np.ndarray:
        """
        Berechnet Vorhersagen für alle Datenpunkte.
        
        TODO: Implementiere den Forward Pass
        
        Parameters
        ----------
        X : np.ndarray
            Feature-Vektor (Wochennummern)
        
        Returns
        -------
        np.ndarray
            Vorhergesagte Gästezahlen
        """
        # TODO: Berechne y_pred = m * X + b
        y_pred = None  # TODO: Vorhersage berechnen
        
        return y_pred
    
    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Berechnet den Mean Squared Error (MSE) Loss.
        
        TODO: Implementiere die Loss-Berechnung
        
        Parameters
        ----------
        y_pred : np.ndarray
            Vorhergesagte Werte
        y_true : np.ndarray
            Echte Werte
        
        Returns
        -------
        float
            MSE Loss
        """
        n = len(y_true)
        
        # TODO: Berechne MSE = (1/n) * Σ(y_pred - y)²
        loss = None  # TODO: Loss berechnen
        
        return loss
    
    def compute_gradients(
        self, X: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray
    ) -> Tuple[float, float]:
        """
        Berechnet die Gradienten für m und b.
        
        TODO: Implementiere die Gradienten-Berechnung
        
        Parameters
        ----------
        X : np.ndarray
            Feature-Vektor
        y_pred : np.ndarray
            Vorhergesagte Werte
        y_true : np.ndarray
            Echte Werte
        
        Returns
        -------
        Tuple[float, float]
            (dm, db) - Gradienten für m und b
        """
        n = len(y_true)
        
        # TODO: Berechne Gradient für m
        # Formel: dm = (2/n) * Σ((y_pred - y) * X)
        dm = None  # TODO: Gradient für m
        
        # TODO: Berechne Gradient für b
        # Formel: db = (2/n) * Σ(y_pred - y)
        db = None  # TODO: Gradient für b
        
        return dm, db
    
    def update_parameters(
        self, dm: float, db: float
    ) -> None:
        """
        Aktualisiert Parameter m und b mit Gradientenabstieg.
        
        TODO: Implementiere das Parameter-Update
        
        Parameters
        ----------
        dm : float
            Gradient für m
        db : float
            Gradient für b
        """
        # TODO: Aktualisiere m und b
        # Formel: m = m - alpha * dm
        #         b = b - alpha * db
        self.m = None  # TODO: m aktualisieren
        self.b = None  # TODO: b aktualisieren
    
    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> None:
        """
        Trainiert das Modell mit Gradientenabstieg.
        
        TODO: Implementiere die Trainingsschleife
        
        Parameters
        ----------
        X : np.ndarray
            Feature-Vektor (Wochennummern)
        y : np.ndarray
            Target-Vektor (Gästezahlen)
        verbose : bool
            Wenn True, gebe Fortschritt aus
        """
        # Initialisiere Parameter
        self.initialize_parameters()
        
        print(f"🚀 Starte Training ({self.epochs} Epochen, alpha={self.alpha})...")
        
        # TODO: Trainingsschleife über alle Epochen
        for epoch in range(None):  # TODO: self.epochs einsetzen
            
            # --------------------------------------------------------
            # TODO: Forward Pass
            y_pred = None  # TODO: Vorhersage berechnen
            
            # --------------------------------------------------------
            # TODO: Loss-Berechnung
            loss = None  # TODO: MSE berechnen
            
            # --------------------------------------------------------
            # TODO: Gradienten-Berechnung
            dm, db = None, None  # TODO: Gradienten berechnen
            
            # --------------------------------------------------------
            # TODO: Parameter-Update
            # TODO: m und b aktualisieren
            
            # --------------------------------------------------------
            # Logging (nicht ändern)
            self.loss_history.append(loss)
            self.m_history.append(self.m)
            self.b_history.append(self.b)
            
            # Ausgabe alle 100 Epochen
            if verbose and (epoch % 100 == 0 or epoch == self.epochs - 1):
                print(
                    f"Epoche {epoch:4d} | "
                    f"Loss: {loss:8.2f} | "
                    f"m: {self.m:6.3f} | "
                    f"b: {self.b:6.3f}"
                )
        
        print(f"\n✅ Training abgeschlossen!")
        print(f"   - Finales Loss: {self.loss_history[-1]:.4f}")
        print(f"   - Finale Steigung (m): {self.m:.4f}")
        print(f"   - Finaler y-Achsenabschnitt (b): {self.b:.4f}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Macht Vorhersagen mit dem trainierten Modell.
        
        Parameters
        ----------
        X : np.ndarray
            Feature-Vektor (Wochennummern)
        
        Returns
        -------
        np.ndarray
            Vorhergesagte Gästezahlen
        """
        if self.m is None or self.b is None:
            raise ValueError(
                "Modell wurde noch nicht trainiert! "
                "Rufe zuerst fit() auf."
            )
        
        # TODO: Vorhersage berechnen (y_pred = m * X + b)
        y_pred = None  # TODO: Vorhersage berechnen
        
        return y_pred
    
    def score(
        self, X: np.ndarray, y: np.ndarray
    ) -> float:
        """
        Berechnet R² Score (Bestimmtheitsmaß).
        
        Parameters
        ----------
        X : np.ndarray
            Feature-Vektor
        y : np.ndarray
            Echte Werte
        
        Returns
        -------
        float
            R² Score (0-1, höher ist besser)
        """
        y_pred = self.predict(X)
        
        # TODO: Berechne R² Score
        # Formel: R² = 1 - (SS_res / SS_tot)
        # SS_res = Σ(y - y_pred)²
        # SS_tot = Σ(y - y_mean)²
        r2 = None  # TODO: R² berechnen
        
        return r2
    
    def get_params(self) -> Dict[str, float]:
        """
        Gibt die trainierten Parameter zurück.
        
        Returns
        -------
        Dict[str, float]
            Dictionary mit m und b
        """
        return {'m': self.m, 'b': self.b}
    
    def __str__(self) -> str:
        """
        Gibt eine String-Repräsentation des Modells.
        """
        if self.m is None or self.b is None:
            return "LinearRegression(nicht trainiert)"
        
        return f"LinearRegression(m={self.m:.4f}, b={self.b:.4f})"
