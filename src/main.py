from pathlib import Path

# Explicitly import from src since your entry point is at the root level via uv
from src.data.data_loader import DataLoader


def main():
    project_root = Path(__file__).resolve().parent.parent

    data_path = project_root / "data" / "raw" / "lunch_guests_weekly.csv"

    data_loader = DataLoader(str(data_path))
    data_loader.load()
    data_loader.describe()


if __name__ == "__main__":
    main()
