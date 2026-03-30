"""
ML Lunch Guests - Data Loader Module

Lädt und verarbeitet Daten für das Training.
Format: kw, monday, tuesday, wednesday, thursday, friday, total
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, List


class DataLoader:
    """
    Lädt und vorbereitet Daten für Lineare Regression.
    
    Attributes
    ----------
    data_path : str
        Pfad zu den Daten
    df : pd.DataFrame
        Geladener DataFrame
    """
    
    def __init__(self, data_path: str):
        """
        Initialisiert den DataLoader.
        
        Parameters
        ----------
        data_path : str
            Pfad zur CSV-Datei
        """
        self.data_path = data_path
        self.df = None
    
    def load(self) -> pd.DataFrame:
        """
        Lädt die Daten aus der CSV-Datei.
        
        Returns
        -------
        pd.DataFrame
            Geladener DataFrame
        """
        if not Path(self.data_path).exists():
            raise FileNotFoundError(f"Datei nicht gefunden: {self.data_path}")
        
        self.df = pd.read_csv(self.data_path)
        print(f"✅ Daten geladen: {len(self.df)} Wochen aus {self.data_path}")
        
        return self.df
    
    def describe(self) -> None:
        """
        Gibt statistische Beschreibung der Daten aus.
        """
        if self.df is None:
            raise ValueError("Keine Daten geladen!")
        
        print("📊 Daten-Beschreibung:")
        print(f"   - Spalten: {self.df.columns.tolist()}")
        print(f"   - Zeilen: {len(self.df)}")
        print(f"\nStatistiken:")
        print(self.df.describe())
    
    def get_weekday_data(self, weekday: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrahiert Features und Target für einen Wochentag.
        
        Parameters
        ----------
        weekday : str
            Wochentag ('monday', 'tuesday', 'wednesday', 'thursday', 'friday')
        
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (X, y) - Kalenderwochen und Gästezahlen
        """
        if self.df is None:
            raise ValueError("Keine Daten geladen!")
        
        weekday = weekday.lower()
        
        if weekday not in ['monday', 'tuesday', 'wednesday', 'thursday', 'friday']:
            raise ValueError(f"Ungültiger Wochentag: {weekday}")
        
        if weekday not in self.df.columns:
            raise ValueError(f"Spalte '{weekday}' nicht im DataFrame")
        
        X = self.df['kw'].values
        y = self.df[weekday].values
        
        print(f"✅ Daten extrahiert für {weekday.capitalize()}:")
        print(f"   - Wochen: {X.min()} bis {X.max()}")
        print(f"   - Gäste: {y.min()} bis {y.max()} (Ø {y.mean():.1f})")
        
        return X, y
    
    def get_total_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrahiert Features und Target für Gesamte pro Woche.
        
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (X, y) - Kalenderwochen und Gesamte
        """
        if self.df is None:
            raise ValueError("Keine Daten geladen!")
        
        if 'total' not in self.df.columns:
            raise ValueError("Spalte 'total' nicht im DataFrame")
        
        X = self.df['kw'].values
        y = self.df['total'].values
        
        print(f"✅ Gesamte Daten extrahiert:")
        print(f"   - Wochen: {X.min()} bis {X.max()}")
        print(f"   - Gäste: {y.min()} bis {y.max()} (Ø {y.mean():.1f})")
        
        return X, y
    
    def get_all_weekdays(self) -> dict:
        """
        Extrahiert Daten für alle Wochentage.
        
        Returns
        -------
        dict
            Dictionary mit Daten für jeden Wochentag
        """
        if self.df is None:
            raise ValueError("Keine Daten geladen!")
        
        weekdays = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday']
        data = {}
        
        for day in weekdays:
            if day in self.df.columns:
                X = self.df['kw'].values
                y = self.df[day].values
                data[day] = {
                    'X': X,
                    'y': y,
                    'mean': y.mean(),
                    'std': y.std(),
                    'min': y.min(),
                    'max': y.max()
                }
        
        return data
    
    def train_test_split(
        self,
        weekday: str,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Teilt Daten in Trainings- und Testdaten für einen Wochentag.
        
        Parameters
        ----------
        weekday : str
            Wochentag ('monday', 'tuesday', etc.)
        test_size : float
            Anteil der Testdaten (0-1)
        random_state : int
            Seed für Reproduzierbarkeit
        
        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            (X_train, X_test, y_train, y_test)
        """
        if self.df is None:
            raise ValueError("Keine Daten geladen!")
        
        X, y = self.get_weekday_data(weekday)
        
        np.random.seed(random_state)
        
        n = len(X)
        indices = np.random.permutation(n)
        
        # TODO: Berechne Split-Index
        split_idx = int(n * (1 - test_size))
        
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]
        
        # TODO: Erstelle Train/Test Sets
        X_train = X[train_indices]
        X_test = X[test_indices]
        y_train = y[train_indices]
        y_test = y[test_indices]
        
        print(f"📊 Daten aufgeteilt für {weekday.capitalize()}:")
        print(f"   - Training: {len(X_train)} Wochen")
        print(f"   - Test: {len(X_test)} Wochen")
        
        return X_train, X_test, y_train, y_test
    
    def get_weekday_list(self) -> List[str]:
        """
        Gibt Liste der verfügbaren Wochentage zurück.
        
        Returns
        -------
        List[str]
            Liste der Wochentage
        """
        if self.df is None:
            raise ValueError("Keine Daten geladen!")
        
        weekdays = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday']
        available = [day for day in weekdays if day in self.df.columns]
        
        return available


def prepare_data(
    X: np.ndarray,
    y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bereitet Daten für das Training vor (optional).
    
    Parameters
    ----------
    X : np.ndarray
        Features (Kalenderwochen)
    y : np.ndarray
        Target (Gästezahlen)
    
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Vorbereitete (X, y)
    """
    # TODO: Hier kannst du später Feature-Engineering hinzufügen
    # Zum Beispiel: Normalisierung, Skalierung, etc.
    
    # Für jetzt: Einfach zurückgeben
    return X, y
