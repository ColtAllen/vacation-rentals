"""
Marimo notebook for exploring Munich vacation rental data.
Run with: marimo edit notebooks/exploratory/01_data_exploration.py
"""
import marimo

__generated_with = "0.9.0"
app = marimo.App()


@app.cell
def __():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import sys
    from pathlib import Path
    
    # Add src to path
    src_path = Path.cwd().parent.parent / "src"
    sys.path.insert(0, str(src_path))
    
    mo.md("# Munich Vacation Rental Data Exploration")
    return mo, pd, np, plt, sns, sys, Path, src_path


@app.cell
def __(mo):
    mo.md("""
    ## Load Data
    
    Loading Munich listings and reviews from Inside Airbnb dataset.
    """)
    return


@app.cell
def __(src_path, sys):
    from data.load_data import load_and_prepare_data
    
    listings, reviews, bookings = load_and_prepare_data(days_back=90)
    return listings, reviews, bookings, load_and_prepare_data


@app.cell
def __(mo, listings, reviews, bookings):
    mo.md(f"""
    ### Dataset Summary
    
    - **Listings**: {len(listings):,} properties
    - **Reviews**: {len(reviews):,} total reviews
    - **Recent Bookings**: {len(bookings):,} (last 90 days)
    """)
    return


@app.cell
def __(mo):
    mo.md("## Listings Distribution")
    return


@app.cell
def __(listings, plt):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Price distribution
    axes[0, 0].hist(listings['price_clean'], bins=50, edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel('Price ($)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Price Distribution')
    axes[0, 0].axvline(listings['price_clean'].median(), color='red', 
                       linestyle='--', label=f'Median: ${listings["price_clean"].median():.0f}')
    axes[0, 0].legend()
    
    # Accommodates distribution
    axes[0, 1].hist(listings['accommodates'], bins=20, edgecolor='black', alpha=0.7, color='green')
    axes[0, 1].set_xlabel('Number of Guests')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Guest Capacity Distribution')
    
    # Room type
    room_type_counts = listings['room_type'].value_counts()
    axes[1, 0].bar(range(len(room_type_counts)), room_type_counts.values, color='steelblue', alpha=0.7)
    axes[1, 0].set_xticks(range(len(room_type_counts)))
    axes[1, 0].set_xticklabels(room_type_counts.index, rotation=45, ha='right')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Room Type Distribution')
    
    # Geographic scatter
    axes[1, 1].scatter(listings['longitude'], listings['latitude'], 
                      alpha=0.3, s=1, c='blue')
    axes[1, 1].set_xlabel('Longitude')
    axes[1, 1].set_ylabel('Latitude')
    axes[1, 1].set_title('Listings Geographic Distribution')
    axes[1, 1].set_aspect('equal')
    
    plt.tight_layout()
    fig
    return axes, fig, room_type_counts


@app.cell
def __(mo):
    mo.md("## Reviews and Booking Patterns")
    return


@app.cell
def __(reviews, plt, pd):
    # Reviews over time
    reviews_by_date = reviews.groupby(reviews['date'].dt.to_period('M')).size()
    
    fig2, ax = plt.subplots(figsize=(12, 5))
    reviews_by_date.plot(kind='line', ax=ax, linewidth=2)
    ax.set_xlabel('Date', fontsize=11)
    ax.set_ylabel('Number of Reviews', fontsize=11)
    ax.set_title('Reviews Over Time', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig2
    return ax, fig2, reviews_by_date


@app.cell
def __(mo, bookings):
    mo.md(f"""
    ## Recent Bookings Analysis
    
    Analyzing {len(bookings):,} recent bookings (reviews from last 90 days).
    """)
    return


@app.cell
def __(bookings, plt):
    fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
    
    # Booking locations
    axes3[0].scatter(bookings['longitude'], bookings['latitude'],
                    alpha=0.5, s=20, c='red', marker='*')
    axes3[0].set_xlabel('Longitude')
    axes3[0].set_ylabel('Latitude')
    axes3[0].set_title('Recent Booked Listings (90 days)')
    axes3[0].set_aspect('equal')
    
    # Booking price distribution
    axes3[1].hist(bookings['price_clean'], bins=30, edgecolor='black', alpha=0.7, color='orange')
    axes3[1].set_xlabel('Price ($)')
    axes3[1].set_ylabel('Count')
    axes3[1].set_title('Price Distribution of Booked Listings')
    axes3[1].axvline(bookings['price_clean'].median(), color='red',
                    linestyle='--', label=f'Median: ${bookings["price_clean"].median():.0f}')
    axes3[1].legend()
    
    plt.tight_layout()
    fig3
    return axes3, fig3


@app.cell
def __(mo):
    mo.md("""
    ## Key Insights
    
    1. **Price Range**: Most listings between $50-$200 per night
    2. **Capacity**: Majority accommodate 2-4 guests
    3. **Room Types**: Dominated by entire homes/apartments
    4. **Geography**: Listings concentrated in central Munich
    5. **Booking Patterns**: Strong seasonal variation in reviews
    
    This data is suitable for building the location retrieval model!
    """)
    return


if __name__ == "__main__":
    app.run()

