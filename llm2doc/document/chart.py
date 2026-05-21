import io
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from datetime import date
from decimal import Decimal
from typing import Dict
from PIL import Image


FONT_PATH = "data/font/NanumGothicLight.ttf"


def render_stock_comparison_chart(
    stock_data: Dict[date, Decimal],
    kospi_data: Dict[date, Decimal],
    stock_name: str = "Stock",
    width_inch: float = 6.0,
    height_inch: float = 3.5,
) -> Image.Image:
    """
    Renders a comparison chart between stock price and KOSPI index.
    Data is normalized to 100 at the start of the period.
    Returns a PIL Image.
    """
    # Load font
    prop = fm.FontProperties(fname=FONT_PATH)

    # Sort dates and filter for intersection
    common_dates = sorted(set(stock_data.keys()) & set(kospi_data.keys()))
    if not common_dates:
        # Fallback to empty image if no data
        return Image.new("RGB", (int(width_inch * 600), int(height_inch * 600)), (255, 255, 255))

    stock_values = [float(stock_data[d]) for d in common_dates]
    kospi_values = [float(kospi_data[d]) for d in common_dates]

    # Normalize to 100
    stock_norm = [v / stock_values[0] * 100 for v in stock_values]
    kospi_norm = [v / kospi_values[0] * 100 for v in kospi_values]

    fig, ax = plt.subplots(figsize=(width_inch, height_inch), dpi=600)

    # Plot lines
    ax.plot(common_dates, stock_norm, label=stock_name, color="#ff7f0e", linewidth=1.5, zorder=3)  # type: ignore
    ax.plot(common_dates, kospi_norm, label="KOSPI", color="#8c8c8c", linewidth=1.5, zorder=2)  # type: ignore

    # Styling
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")

    ax.tick_params(axis="both", colors="#666666", labelsize=9, direction="in")
    for label in ax.get_xticklabels():
        label.set_fontproperties(prop)
    for label in ax.get_yticklabels():
        label.set_fontproperties(prop)

    # X-axis date formatting (YY.MM)
    from matplotlib.dates import DateFormatter

    ax.xaxis.set_major_formatter(DateFormatter("%y.%m"))

    # Legend at the top
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, prop=prop)
    for text in leg.get_texts():
        text.set_color("#666666")

    # Tight layout with adjustment for legend
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    # Save to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    buf.seek(0)

    return Image.open(buf)
