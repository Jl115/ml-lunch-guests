"""
ML Lunch Guests - Data Generation Module

Generiert Mock-Daten für Gästezahlen beim Mittagstisch.
Format: KW, Monday, Tuesday, Wednesday, Thursday, Friday, Total
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_lunch_data(
    n_weeks: int = 104,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generiert Mock-Daten für Gästezahlen pro Wochentag über n Wochen.
    
    Parameters
    ----------
    n_weeks : int
        Anzahl der Wochen (default: 104 = 2 Jahre)
    seed : int
        Random Seed für Reproduzierbarkeit
    
    Returns
    -------
    pd.DataFrame
        DataFrame mit Spalten: kw, monday, tuesday, wednesday, thursday, friday, total
    """
    # Set seed for reproducibility
    np.random.seed(seed)
    
    # Kalenderwochen (KW)
    kw = np.arange(1, n_weeks + 1)
    
    # Generiere Gästezahlen für jeden Wochentag mit unterschiedlichen Mustern
    # Montag: Weniger Gäste (Start in die Woche)
    monday = np.round(25 + 0.2 * kw + np.random.normal(0, 4, n_weeks)).astype(int)
    
    # Dienstag: Mehr Gäste
    tuesday = np.round(35 + 0.3 * kw + np.random.normal(0, 5, n_weeks)).astype(int)
    
    # Mittwoch: Die meisten Gäste (Mitte der Woche)
    wednesday = np.round(40 + 0.3 * kw + np.random.normal(0, 5, n_weeks)).astype(int)
    
    # Donnerstag: Etwas weniger als Mittwoch
    thursday = np.round(38 + 0.25 * kw + np.random.normal(0, 5, n_weeks)).astype(int)
    
    # Freitag: Die wenigsten Gäste (Wochenende kommt)
    friday = np.round(20 + 0.15 * kw + np.random.normal(0, 4, n_weeks)).astype(int)
    
    # Ins positive Bereich bringen (Minimum 5 Gäste pro Tag)
    monday = np.maximum(monday, 5)
    tuesday = np.maximum(tuesday, 5)
    wednesday = np.maximum(wednesday, 5)
    thursday = np.maximum(thursday, 5)
    friday = np.maximum(friday, 5)
    
    # Gesamte pro Woche berechnen
    total = monday + tuesday + wednesday + thursday + friday
    
    # DataFrame erstellen
    df = pd.DataFrame({
        'kw': kw,
        'monday': monday,
        'tuesday': tuesday,
        'wednesday': wednesday,
        'thursday': thursday,
        'friday': friday,
        'total': total
    })
    
    return df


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


def load_data(data_path: str) -> pd.DataFrame:
    """
    Lädt Daten aus CSV.
    
    Parameters
    ----------
    data_path : str
        Pfad zur CSV-Datei
    
    Returns
    -------
    pd.DataFrame
        Geladener DataFrame
    """
    if not Path(data_path).exists():
        raise FileNotFoundError(f"Datei nicht gefunden: {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"✅ Daten geladen: {len(df)} Wochen aus {data_path}")
    
    return df


def get_weekday_data(df: pd.DataFrame, weekday: str) -> pd.DataFrame:
    """
    Extrahiert Daten für einen spezifischen Wochentag.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame mit allen Wochentagen
    weekday : str
        Wochentag ('monday', 'tuesday', 'wednesday', 'thursday', 'friday')
    
    Returns
    -------
    pd.DataFrame
        DataFrame mit Spalten: kw, guests, weekday
    """
    weekday = weekday.lower()
    
    if weekday not in ['monday', 'tuesday', 'wednesday', 'thursday', 'friday']:
        raise ValueError(f"Ungültiger Wochentag: {weekday}")
    
    if weekday not in df.columns:
        raise ValueError(f"Spalte '{weekday}' nicht im DataFrame")
    
    result = pd.DataFrame({
        'kw': df['kw'],
        'guests': df[weekday],
        'weekday': weekday.capitalize()
    })
    
    return result


if __name__ == "__main__":
    # Beispiel: Daten für 2 Jahre generieren
    print("🍽️ Generiere Lunch-Gäste Daten...")
    
    # Alle Wochentage in einem DataFrame
    df = generate_lunch_data(n_weeks=104, seed=42)
    print(f"   - {len(df)} Wochen generiert")
    
    # Speichern
    save_data(df, "data/raw/lunch_guests_weekly.csv")
    
    # Statistik anzeigen
    print(f"\n📊 Statistik:")
    print(f"   - Montag: Ø {df['monday'].mean():.1f} Gäste")
    print(f"   - Dienstag: Ø {df['tuesday'].mean():.1f} Gäste")
    print(f"   - Mittwoch: Ø {df['wednesday'].mean():.1f} Gäste")
    print(f"   - Donnerstag: Ø {df['thursday'].mean():.1f} Gäste")
    print(f"   - Freitag: Ø {df['friday'].mean():.1f} Gäste")
    print(f"   - Total pro Woche: Ø {df['total'].mean():.1f} Gäste")
    
    # Beispiel: Erster Wochentag extrahieren
    print(f"\n📅 Beispiel-Daten (erste 5 Wochen):")
    print(df.head())
    
    # Einzelnen Wochentag extrahieren
    tuesday_data = get_weekday_data(df, 'tuesday')
    print(f"\n📅 Dienstag Daten (erste 5 Wochen):")
    print(tuesday_data.head())
    
    print("\n✅ Daten-Generierung abgeschlossen!")
