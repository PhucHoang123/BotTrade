import csv
from pathlib import Path


def main():
    data_path = Path(__file__).parent / "data" / "sample_prices.csv"

    with data_path.open(newline="", encoding="utf-8") as file:
        candles = list(csv.DictReader(file))

    print(f"Loaded {len(candles)} candles")

    for candle in candles:
        close = float(candle["close"])
        print(f"{candle['timestamp']} | Close: {close:.2f}")


if __name__ == "__main__":
    main()