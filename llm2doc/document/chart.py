import io
from datetime import date
from decimal import Decimal
from typing import Dict

import matplotlib.pyplot as plt
from PIL import Image


def render_stock_comparison_chart(
    stock_data: Dict[date, Decimal],
    kospi_data: Dict[date, Decimal],
    width_inch: float = 6.0,
    height_inch: float = 3.5,
) -> Image.Image:
    """
    Renders a comparison chart between stock price and KOSPI index.
    Data is normalized to 100 at the start of the period.
    Returns a PIL Image.
    """
    # Sort dates and filter for intersection
    common_dates = sorted(set(stock_data.keys()) & set(kospi_data.keys()))
    if not common_dates:
        # Fallback to empty image if no data
        return Image.new("RGB", (int(width_inch * 100), int(height_inch * 100)), (255, 255, 255))

    stock_values = [float(stock_data[d]) for d in common_dates]
    kospi_values = [float(kospi_data[d]) for d in common_dates]

    # Normalize to 100
    stock_norm = [v / stock_values[0] * 100 for v in stock_values]
    kospi_norm = [v / kospi_values[0] * 100 for v in kospi_values]

    fig, ax = plt.subplots(figsize=(width_inch, height_inch), dpi=100)

    # Plot lines
    ax.plot(common_dates, stock_norm, label="Stock", color="#e6194b", linewidth=2)  # type: ignore
    ax.plot(common_dates, kospi_norm, label="KOSPI", color="#4363d8", linewidth=1.5, linestyle="--")  # type: ignore

    # Styling - Remove most labels as per user feedback "no text"
    # But keep it clean
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    # Grid for readability
    ax.grid(True, linestyle=":", alpha=0.6)

    # Tight layout to maximize space
    plt.tight_layout()

    # Save to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)

    return Image.open(buf)
