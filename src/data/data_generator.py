"""
ML Lunch Guests - Data Generation Module

Generiert Mock-Daten für Gästezahlen beim Mittagstisch.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_lunch_data(
    n_weeks: int = 104,
    true_slope: float = 0.3,
    true_intercept: float = 45,
    noise_std: float = 5,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generiert Mock-Daten für Gästezahlen beim Mittagstisch.
    
    Parameters
    ----------
    n_weeks : int
        Anzahl der Wochen (default: 104 = 2 Jahre)
    true_slope : float
        Echte Steigung (Gäste pro Woche)
    true_intercept : float
        Echter y-Achsenabschnitt (Basis-Gästezahl)
    noise_std : float
        Standardabweichung des Rauschens
    seed : int
        Random Seed für Reproduzierbarkeit
    
    Returns
    -------
    pd.DataFrame
        DataFrame mit Spalten: week, guests
    """
    # Set seed for reproducibility
    np.random.seed(seed)
    
    # Feature: Wochennummer (x)
    weeks = np.arange(1, n_weeks + 1)
    
    # Target: Gästezahlen (y) mit Trend und Rauschen
    noise = np.random.normal(0, noise_std, n_weeks)
    guests = true_intercept + true_slope * weeks + noise
    
    # Auf ganze Zahlen runden (keine halben Personen)
    guests = np.round(guests).astype(int)
    
    # Ins positive Bereich bringen (Minimum 10 Gäste)
    guests = np.maximum(guests, 10)
    
    # DataFrame erstellen
    df = pd.DataFrame({
        'week': weeks,
        'guests': guests
    })
    
    return df


def generate_weekday_data(
    n_weeks: int = 104,
    weekday: str = 'Monday',
    seed: int = 42
) -> pd.DataFrame:
    """
    Generiert Mock-Daten für einen spezifischen Wochentag.
    
    Parameters
    ----------
    n_weeks : int
        Anzahl der Wochen
    weekday : str
        Wochentag ('Monday', 'Tuesday', etc.)
    seed : int
        Random Seed
    
    Returns
    -------
    pd.DataFrame
        DataFrame mit Spalten: week, guests, weekday
    """
    # Wochentag-spezifische Parameter
    weekday_params = {
        'Monday': {'intercept': 40, 'slope': 0.2},
        'Tuesday': {'intercept': 45, 'slope': 0.3},
        'Wednesday': {'intercept': 50, 'slope': 0.3},
        'Thursday': {'intercept': 48, 'slope': 0.25},
        'Friday': {'intercept': 35, 'slope': 0.1},
    }
    
    params = weekday_params.get(weekday, {'intercept': 45, 'slope': 0.3})
    
    df = generate_lunch_data(
        n_weeks=n_weeks,
        true_slope=params['slope'],
        true_intercept=params['intercept'],
        seed=seed
    )
    
    df['weekday'] = weekday
    
    return df


def generate_all_weekdays(n_weeks: int = 104, seed: int = 42) -> pd.DataFrame:
    """
    Generiert Daten für alle Wochentage.
    
    Parameters
    ----------
    n_weeks : int
        Anzahl der Wochen
    seed : int
        Random Seed
    
    Returns
    -------
    pd.DataFrame
        DataFrame mit allen Wochentagen
    """
    weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    
    dfs = []
    for i, weekday in enumerate(weekdays):
        df = generate_weekday_data(n_weeks=n_weeks, weekday=weekday, seed=seed + i)
        dfs.append(df)
    
    return pd.concat(dfs, ignore_index=True)


def save_data(df: pd.DataFrame, output_path: str) -> None:
    """
    Speichert Daten als CSV.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame zum Speichern
    output_path : str
        Pfad zur Ausgabedatei
    """
    # Verzeichnis erstellen falls nicht existent
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Speichern
    df.to_csv(output_path, index=False)
    print(f"✅ Daten gespeichert: {output_path}")


if __name__ == "__main__":
    # Beispiel: Daten für alle Wochentage generieren
    print("🍽️ Generiere Lunch-Gäste Daten...")
    
    # Alle Wochentage
    df_all = generate_all_weekdays(n_weeks=104)
    print(f"   - Alle Wochentage: {len(df_all)} Datensätze")
    
    # Speichern
    save_data(df_all, "data/raw/lunch_guests_all_weekdays.csv")
    
    # Nur Tuesday (für erstes Training)
    df_tuesday = generate_weekday_data(n_weeks=104, weekday='Tuesday')
    print(f"   - Tuesday: {len(df_tuesday)} Datensätze")
    
    save_data(df_tuesday, "data/raw/lunch_guests_tuesday.csv")
    
    print("\n✅ Daten-Generierung abgeschlossen!")
