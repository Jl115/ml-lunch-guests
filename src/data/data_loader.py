"""
ML Lunch Guests - Data Loader Module

Lädt und verarbeitet Daten für das Training.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional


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
        print(f"✅ Daten geladen: {len(self.df)} Datensätze aus {self.data_path}")
        
        return self.df
    
    def get_features_and_target(
        self,
        feature_col: str = 'week',
        target_col: str = 'guests'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrahiert Features und Target als NumPy Arrays.
        
        Parameters
        ----------
        feature_col : str
            Name der Feature-Spalte
        target_col : str
            Name der Target-Spalte
        
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (X, y) - Features und Target
        """
        if self.df is None:
            raise ValueError("Keine Daten geladen! Rufe zuerst load() auf.")
        
        X = self.df[feature_col].values
        y = self.df[target_col].values
        
        return X, y
    
    def train_test_split(
        self,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Teilt Daten in Trainings- und Testdaten.
        
        TODO: Implementiere die Aufteilung
        
        Parameters
        ----------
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
        
        np.random.seed(random_state)
        
        n = len(self.df)
        indices = np.random.permutation(n)
        
        # TODO: Berechne Split-Index
        split_idx = None  # TODO: test_size * n
        
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]
        
        X = self.df['week'].values
        y = self.df['guests'].values
        
        # TODO: Erstelle Train/Test Sets
        X_train = None  # TODO: Train Features
        X_test = None   # TODO: Test Features
        y_train = None  # TODO: Train Target
        y_test = None   # TODO: Test Target
        
        print(f"📊 Daten aufgeteilt:")
        print(f"   - Training: {len(X_train)} Datensätze")
        print(f"   - Test: {len(X_test)} Datensätze")
        
        return X_train, X_test, y_train, y_test
    
    def get_weekday_data(self, weekday: str) -> pd.DataFrame:
        """
        Filtert Daten für einen spezifischen Wochentag.
        
        Parameters
        ----------
        weekday : str
            Wochentag ('Monday', 'Tuesday', etc.)
        
        Returns
        -------
        pd.DataFrame
            Gefilterter DataFrame
        """
        if self.df is None:
            raise ValueError("Keine Daten geladen!")
        
        if 'weekday' not in self.df.columns:
            raise ValueError("Spalte 'weekday' nicht im DataFrame!")
        
        df_filtered = self.df[self.df['weekday'] == weekday].copy()
        print(f"✅ Gefiltert: {len(df_filtered)} Datensätze für {weekday}")
        
        return df_filtered
    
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


def prepare_data(
    X: np.ndarray,
    y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bereitet Daten für das Training vor (optional).
    
    Parameters
    ----------
    X : np.ndarray
        Features
    y : np.ndarray
        Target
    
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Vorbereitete (X, y)
    """
    # TODO: Hier kannst du später Feature-Engineering hinzufügen
    # Zum Beispiel: Normalisierung, Skalierung, etc.
    
    # Für jetzt: Einfach zurückgeben
    return X, y
