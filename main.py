import argparse
import csv
from pathlib import Path


def load_candles(data_path):
    with data_path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def print_summary(result):
    trades = result["trades"]

    print("\nTrade summary")
    print(f"Completed trades: {len(trades)}")

    if trades:
        wins = sum(1 for trade in trades if trade["net_profit"] > 0)
        win_rate = wins / len(trades) * 100
        total_profit = sum(trade["net_profit"] for trade in trades)

        print(f"Total realized P/L: {total_profit:.2f} price points")
        print(f"Win rate: {win_rate:.1f}%")
    else:
        print("No completed trades to summarize.")

    position = result["open_position"]

    if position is not None:
        print(
            f"Open position: entered at {position['entry_price']:.2f}"
            f" on {position['entry_time']}"
        )
        print(
            f"Unrealized P/L at last close: "
            f"{position['unrealized_profit']:.2f} price points"
            " (before commissions and exit costs)"
        )

    if result["pending_order"] is not None:
        print(
            f"Unfilled {result['pending_order']} order:"
            " no next candle available."
        )


def save_trades(trades, output_path):
    fieldnames = [
        "entry_time",
        "exit_time",
        "entry_price",
        "exit_price",
        "net_profit",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for trade in trades:
            writer.writerow({
                "entry_time": trade["entry_time"],
                "exit_time": trade["exit_time"],
                "entry_price": f"{trade['entry_price']:.2f}",
                "exit_price": f"{trade['exit_price']:.2f}",
                "net_profit": f"{trade['net_profit']:.2f}",
            })

    print(f"\nSaved trade log to {output_path}")


def run_backtest(
    candles,
    window=3,
    slippage=0.10,
    commission_per_side=0.05,
    verbose=False,
):
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")

    def log(message):
        if verbose:
            print(message)

    closes = [float(candle["close"]) for candle in candles]
    previous_difference = None

    pending_order = None
    entry_price = None
    entry_time = None
    trades = []

    log(f"Loaded {len(candles)} candles")

    for index, candle in enumerate(candles):
        timestamp = candle["timestamp"]
        open_price = float(candle["open"])
        close = closes[index]

        # Execute the previous candle's order at this candle's open.
        if pending_order == "BUY":
            entry_price = open_price + slippage
            entry_time = timestamp
            log(f"{timestamp} | BOUGHT at {entry_price:.2f}")

        elif pending_order == "EXIT":
            exit_price = open_price - slippage
            gross_profit = exit_price - entry_price
            commission = commission_per_side * 2
            profit = gross_profit - commission

            trades.append({
                "entry_time": entry_time,
                "exit_time": timestamp,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "net_profit": profit,
            })

            log(
                f"{timestamp} | SOLD at {exit_price:.2f}"
                f" | P/L: {profit:.2f} price points"
            )

            entry_price = None
            entry_time = None

        pending_order = None

        if index + 1 < window:
            log(f"{timestamp} | Close: {close:.2f} | SMA: waiting")
            continue

        recent_closes = closes[index - window + 1 : index + 1]
        sma = sum(recent_closes) / window

        log(f"{timestamp} | Close: {close:.2f} | SMA: {sma:.2f}")

        difference = close - sma

        if previous_difference is not None:
            if (
                previous_difference <= 0
                and difference > 0
                and entry_price is None
            ):
                pending_order = "BUY"
                log("  BUY SIGNAL: buy at next candle's open")

            elif (
                previous_difference >= 0
                and difference < 0
                and entry_price is not None
            ):
                pending_order = "EXIT"
                log("  EXIT SIGNAL: sell at next candle's open")

        previous_difference = difference

    open_position = None

    if entry_price is not None:
        open_position = {
            "entry_time": entry_time,
            "entry_price": entry_price,
            "last_close": closes[-1],
            "unrealized_profit": closes[-1] - entry_price,
        }

    return {
        "trades": trades,
        "open_position": open_position,
        "pending_order": pending_order,
    }


def main():
    parser = argparse.ArgumentParser(description="Run the SMA backtest.")
    parser.add_argument(
        "--window",
        type=int,
        default=3,
        help="Number of candles used for the SMA (default: 3)",
    )
    args = parser.parse_args()

    if args.window < 1:
        parser.error("--window must be a positive integer")

    base_path = Path(__file__).parent
    data_path = base_path / "data" / "sample_prices.csv"

    candles = load_candles(data_path)
    result = run_backtest(candles, window=args.window, verbose=True)
    trades = result["trades"]

    print_summary(result)

    print("\nCompleted trade log")

    for trade in trades:
        print(
            f"{trade['entry_time']} -> {trade['exit_time']}"
            f" | Entry: {trade['entry_price']:.2f}"
            f" | Exit: {trade['exit_price']:.2f}"
            f" | Net P/L: {trade['net_profit']:.2f} points"
        )

    output_path = base_path / "outputs" / "trades.csv"
    save_trades(trades, output_path)


if __name__ == "__main__":
    main()
