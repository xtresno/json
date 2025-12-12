#!/usr/bin/env python3
"""
Cryptocurrency Social Risk Analysis Tool

This tool analyzes social and market sentiment data from multiple sources
and calculates a risk index (0-1) for Bitcoin, overlaid on historical price data.

Data Sources (Real Historical Data):
- Bitcoin Historical Price Data (2010-2024)
- Fear and Greed Index (2011-2023)
- Google Trends Bitcoin Search Interest
- Bitcoin Market Metrics (hashrate, difficulty, volume, etc.)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import json
import os
from scipy.signal import savgol_filter

# Configuration
DATA_DIR = "data"
OUTPUT_DIR = "output"


def load_btc_price_data():
    """Load Bitcoin historical price data from CSV."""
    print("\n[1/4] Loading Bitcoin price data...")

    filepath = os.path.join(DATA_DIR, "btc_price.csv")
    if not os.path.exists(filepath):
        print(f"  [Error] File not found: {filepath}")
        return pd.DataFrame()

    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.rename(columns={'Date': 'date', 'Price': 'price'})
    df = df.sort_values('date').reset_index(drop=True)

    print(f"  [OK] Loaded {len(df)} days of BTC price data")
    print(f"  [Range] {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
    print(f"  [Price] ${df['price'].min():.2f} - ${df['price'].max():.2f}")

    return df


def load_fear_greed_data():
    """Load Fear and Greed Index historical data from CSV."""
    print("\n[2/4] Loading Fear and Greed Index data...")

    filepath = os.path.join(DATA_DIR, "fear_greed_full.csv")
    if not os.path.exists(filepath):
        print(f"  [Error] File not found: {filepath}")
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    # Handle date parsing (format: 1/3/2011)
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
    df = df.rename(columns={'Date': 'date', 'Fear Greed': 'fear_greed_value'})
    df = df.sort_values('date').reset_index(drop=True)

    print(f"  [OK] Loaded {len(df)} days of Fear/Greed data")
    print(f"  [Range] {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
    print(f"  [Values] {df['fear_greed_value'].min()} - {df['fear_greed_value'].max()}")

    return df


def load_google_trends_data():
    """Load Google Trends Bitcoin search data from CSV."""
    print("\n[3/4] Loading Google Trends data...")

    filepath = os.path.join(DATA_DIR, "google_trends_btc.csv")
    if not os.path.exists(filepath):
        print(f"  [Warning] File not found: {filepath}")
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    # Handle monthly data (format: 2014-09)
    df['date'] = pd.to_datetime(df['MONTH'], format='%Y-%m')
    df = df.rename(columns={'BTC_NEWS_SEARCH': 'google_trends_value'})
    df = df[['date', 'google_trends_value']]
    df = df.sort_values('date').reset_index(drop=True)

    print(f"  [OK] Loaded {len(df)} months of Google Trends data")
    print(f"  [Range] {df['date'].min().strftime('%Y-%m')} to {df['date'].max().strftime('%Y-%m')}")

    return df


def load_btc_comprehensive_data():
    """Load comprehensive Bitcoin metrics data."""
    print("\n[4/4] Loading comprehensive Bitcoin metrics...")

    filepath = os.path.join(DATA_DIR, "btc_comprehensive.csv")
    if not os.path.exists(filepath):
        print(f"  [Warning] File not found: {filepath}")
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    # Parse date (format: 2/17/2010 0:00)
    df['date'] = pd.to_datetime(df['Date'].str.split(' ').str[0], format='%m/%d/%Y')

    # Select relevant columns
    columns_map = {
        'btc_market_price': 'market_price',
        'btc_trade_volume': 'trade_volume',
        'btc_hash_rate': 'hash_rate',
        'btc_difficulty': 'difficulty',
        'btc_n_transactions': 'n_transactions',
        'btc_n_unique_addresses': 'n_unique_addresses'
    }

    for old, new in columns_map.items():
        if old in df.columns:
            df[new] = pd.to_numeric(df[old], errors='coerce')

    df = df[['date'] + [new for old, new in columns_map.items() if old in df.columns]]
    df = df.sort_values('date').reset_index(drop=True)

    print(f"  [OK] Loaded {len(df)} days of comprehensive BTC metrics")

    return df


class RiskCalculator:
    """Calculate social risk index from collected data."""

    def __init__(self):
        self.weights = {
            'fear_greed': 0.35,        # Fear/Greed is primary sentiment indicator
            'google_trends': 0.20,     # Search interest
            'price_volatility': 0.25,  # Price volatility
            'price_momentum': 0.20     # Price momentum (trend strength)
        }

    def calculate(self, price_df, fear_greed_df, trends_df, comprehensive_df):
        """Calculate composite social risk index."""
        print("\n[Risk Calculator] Computing social risk index...")

        if price_df.empty:
            print("  [Error] No price data available")
            return pd.DataFrame()

        df = price_df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)

        # Calculate price-based metrics
        df['returns'] = df['price'].pct_change()
        df['volatility'] = df['returns'].rolling(window=30, min_periods=1).std()
        df['volatility_norm'] = self._normalize(df['volatility'])

        # Price momentum (rate of change)
        df['price_ma_50'] = df['price'].rolling(window=50, min_periods=1).mean()
        df['price_ma_200'] = df['price'].rolling(window=200, min_periods=1).mean()
        df['momentum'] = (df['price'] - df['price_ma_200']) / df['price_ma_200']
        df['momentum_norm'] = self._normalize(df['momentum'])

        # Merge Fear/Greed data
        if not fear_greed_df.empty:
            fear_greed_df = fear_greed_df.copy()
            fear_greed_df['date'] = pd.to_datetime(fear_greed_df['date'])
            df = pd.merge_asof(
                df.sort_values('date'),
                fear_greed_df[['date', 'fear_greed_value']].sort_values('date'),
                on='date',
                direction='nearest',
                tolerance=pd.Timedelta('7 days')
            )
            # High greed = high risk (inverted fear/greed)
            df['fear_greed_norm'] = df['fear_greed_value'].fillna(50) / 100
        else:
            df['fear_greed_norm'] = 0.5

        # Merge Google Trends data (interpolate monthly to daily)
        if not trends_df.empty:
            trends_df = trends_df.copy()
            trends_df['date'] = pd.to_datetime(trends_df['date'])
            df = pd.merge_asof(
                df.sort_values('date'),
                trends_df[['date', 'google_trends_value']].sort_values('date'),
                on='date',
                direction='nearest',
                tolerance=pd.Timedelta('45 days')
            )
            df['trends_norm'] = df['google_trends_value'].fillna(50) / 100
        else:
            df['trends_norm'] = 0.5

        # Calculate composite risk index
        df['social_risk'] = (
            self.weights['fear_greed'] * df['fear_greed_norm'].fillna(0.5) +
            self.weights['google_trends'] * df['trends_norm'].fillna(0.5) +
            self.weights['price_volatility'] * df['volatility_norm'].fillna(0.5) +
            self.weights['price_momentum'] * df['momentum_norm'].fillna(0.5)
        )

        # Smooth the risk index
        window = min(91, len(df) // 4)
        if window >= 5 and window % 2 == 0:
            window -= 1
        if window >= 5:
            df['social_risk_smooth'] = savgol_filter(
                df['social_risk'].fillna(0.5),
                window_length=window,
                polyorder=3
            )
        else:
            df['social_risk_smooth'] = df['social_risk']

        # Clip to 0-1 range
        df['social_risk'] = df['social_risk'].clip(0, 1)
        df['social_risk_smooth'] = df['social_risk_smooth'].clip(0, 1)

        print(f"  [OK] Calculated risk index for {len(df)} days")
        print(f"  [Stats] Mean risk: {df['social_risk'].mean():.3f}, "
              f"Max: {df['social_risk'].max():.3f}, Min: {df['social_risk'].min():.3f}")

        return df

    def _normalize(self, series):
        """Normalize series to 0-1 range using percentile ranking."""
        return series.rank(pct=True)


class Visualizer:
    """Generate visualizations for the risk analysis."""

    def __init__(self, output_dir=OUTPUT_DIR):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_risk_overlay(self, df):
        """Create main visualization with risk overlay on BTC price (log scale)."""
        print("\n[Visualizer] Generating risk overlay chart...")

        if df.empty:
            print("  [Error] No data to visualize")
            return None

        # Create figure with two y-axes
        fig, ax1 = plt.subplots(figsize=(20, 12))

        # Set dark theme
        fig.patch.set_facecolor('#0d1117')
        ax1.set_facecolor('#0d1117')

        # Plot Bitcoin price on log scale (left axis)
        color_btc = '#f7931a'  # Bitcoin orange
        ax1.set_xlabel('Date', fontsize=12, color='white')
        ax1.set_ylabel('Bitcoin Price (USD) - Log Scale', color=color_btc, fontsize=12)

        ax1.semilogy(df['date'], df['price'], color=color_btc, linewidth=1.5,
                    label='BTC Price', alpha=0.95)
        ax1.tick_params(axis='y', labelcolor=color_btc)
        ax1.tick_params(axis='x', colors='white')

        # Format price axis
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

        # Create second y-axis for risk
        ax2 = ax1.twinx()
        ax2.set_ylabel('Social Risk Index (0-1)', color='#58a6ff', fontsize=12)

        # Create color gradient for risk based on risk level
        risk_smooth = df['social_risk_smooth'].values
        dates = df['date'].values

        # Fill area under risk curve with gradient
        for i in range(len(dates) - 1):
            risk_val = risk_smooth[i]
            if risk_val < 0.3:
                color = '#238636'  # Green - low risk
                alpha = 0.25
            elif risk_val < 0.5:
                color = '#d29922'  # Yellow - moderate risk
                alpha = 0.30
            elif risk_val < 0.7:
                color = '#db6d28'  # Orange - elevated risk
                alpha = 0.35
            else:
                color = '#f85149'  # Red - high risk
                alpha = 0.40

            ax2.fill_between(dates[i:i+2], 0, risk_smooth[i:i+2],
                           color=color, alpha=alpha)

        # Plot risk line
        ax2.plot(df['date'], df['social_risk_smooth'], color='#58a6ff',
                linewidth=1.2, label='Social Risk Index', alpha=0.9)

        ax2.set_ylim(0, 1)
        ax2.tick_params(axis='y', labelcolor='#58a6ff')

        # Add risk level lines
        ax2.axhline(y=0.3, color='#238636', linestyle='--', alpha=0.4, linewidth=0.8)
        ax2.axhline(y=0.5, color='#d29922', linestyle='--', alpha=0.4, linewidth=0.8)
        ax2.axhline(y=0.7, color='#f85149', linestyle='--', alpha=0.4, linewidth=0.8)

        # Add risk level labels on the right side
        ax2.text(df['date'].iloc[-1] + pd.Timedelta(days=30), 0.15, 'LOW', color='#238636',
                fontsize=10, ha='left', alpha=0.9, fontweight='bold')
        ax2.text(df['date'].iloc[-1] + pd.Timedelta(days=30), 0.4, 'MODERATE', color='#d29922',
                fontsize=10, ha='left', alpha=0.9, fontweight='bold')
        ax2.text(df['date'].iloc[-1] + pd.Timedelta(days=30), 0.6, 'ELEVATED', color='#db6d28',
                fontsize=10, ha='left', alpha=0.9, fontweight='bold')
        ax2.text(df['date'].iloc[-1] + pd.Timedelta(days=30), 0.85, 'HIGH', color='#f85149',
                fontsize=10, ha='left', alpha=0.9, fontweight='bold')

        # Title
        plt.title('Bitcoin Social Risk Analysis\nHistorical Price (Log Scale) with Social Risk Overlay',
                 fontsize=18, color='white', pad=20, fontweight='bold')

        # Add info text
        current_risk = df['social_risk_smooth'].iloc[-1]
        current_price = df['price'].iloc[-1]
        risk_label = self._get_risk_label(current_risk)

        # Data range info
        date_range = f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}"

        info_text = (f"Latest: ${current_price:,.2f} | Risk: {current_risk:.2f} ({risk_label})\n"
                    f"Data Range: {date_range} | Sources: GitHub Historical Data, Fear/Greed Index, Google Trends")

        fig.text(0.5, 0.02, info_text, ha='center', fontsize=10, color='#8b949e',
                style='italic')

        # Format x-axis dates
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax1.xaxis.set_major_locator(mdates.YearLocator())
        plt.xticks(rotation=0)

        # Add grid
        ax1.grid(True, alpha=0.15, color='#30363d')

        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left',
                  facecolor='#161b22', edgecolor='#30363d', labelcolor='white',
                  fontsize=11)

        plt.tight_layout()
        plt.subplots_adjust(bottom=0.1, top=0.92, right=0.88)

        # Save figure
        output_path = os.path.join(self.output_dir, 'btc_social_risk_analysis.png')
        plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none',
                   bbox_inches='tight')
        plt.close()

        print(f"  [OK] Chart saved to: {output_path}")
        return output_path

    def _get_risk_label(self, risk):
        """Get human-readable risk label."""
        if risk < 0.3:
            return "Low"
        elif risk < 0.5:
            return "Moderate"
        elif risk < 0.7:
            return "Elevated"
        else:
            return "High"

    def create_component_breakdown(self, df):
        """Create breakdown chart of risk components."""
        print("\n[Visualizer] Generating component breakdown chart...")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.patch.set_facecolor('#0d1117')

        for ax in axes.flat:
            ax.set_facecolor('#0d1117')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('#30363d')

        # Plot 1: Fear/Greed contribution
        if 'fear_greed_norm' in df.columns:
            axes[0, 0].fill_between(df['date'], df['fear_greed_norm'],
                                   alpha=0.7, color='#f85149')
            axes[0, 0].plot(df['date'], df['fear_greed_norm'], color='#f85149', linewidth=0.5)
            axes[0, 0].set_title('Fear/Greed Index (35% weight)', color='white', fontsize=12)
            axes[0, 0].set_ylim(0, 1)

        # Plot 2: Volatility contribution
        if 'volatility_norm' in df.columns:
            axes[0, 1].fill_between(df['date'], df['volatility_norm'],
                                   alpha=0.7, color='#58a6ff')
            axes[0, 1].plot(df['date'], df['volatility_norm'], color='#58a6ff', linewidth=0.5)
            axes[0, 1].set_title('Price Volatility (25% weight)', color='white', fontsize=12)
            axes[0, 1].set_ylim(0, 1)

        # Plot 3: Google Trends
        if 'trends_norm' in df.columns:
            axes[1, 0].fill_between(df['date'], df['trends_norm'],
                                   alpha=0.7, color='#d29922')
            axes[1, 0].plot(df['date'], df['trends_norm'], color='#d29922', linewidth=0.5)
            axes[1, 0].set_title('Google Trends Interest (20% weight)', color='white', fontsize=12)
            axes[1, 0].set_ylim(0, 1)

        # Plot 4: Price Momentum
        if 'momentum_norm' in df.columns:
            axes[1, 1].fill_between(df['date'], df['momentum_norm'],
                                   alpha=0.7, color='#238636')
            axes[1, 1].plot(df['date'], df['momentum_norm'], color='#238636', linewidth=0.5)
            axes[1, 1].set_title('Price Momentum (20% weight)', color='white', fontsize=12)
            axes[1, 1].set_ylim(0, 1)

        for ax in axes.flat:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.15, color='#30363d')

        plt.suptitle('Social Risk Components Breakdown', fontsize=16, color='white', fontweight='bold')
        plt.tight_layout()

        output_path = os.path.join(self.output_dir, 'risk_components.png')
        plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none',
                   bbox_inches='tight')
        plt.close()

        print(f"  [OK] Components chart saved to: {output_path}")
        return output_path


def save_data_summary(df, output_dir=OUTPUT_DIR):
    """Save a JSON summary of the analysis."""
    if df.empty:
        return None

    summary = {
        'generated_at': datetime.now().isoformat(),
        'data_points': len(df),
        'date_range': {
            'start': df['date'].min().isoformat(),
            'end': df['date'].max().isoformat()
        },
        'current_metrics': {
            'btc_price': float(df['price'].iloc[-1]),
            'social_risk': float(df['social_risk_smooth'].iloc[-1]),
            'risk_label': 'High' if df['social_risk_smooth'].iloc[-1] > 0.7 else
                         'Elevated' if df['social_risk_smooth'].iloc[-1] > 0.5 else
                         'Moderate' if df['social_risk_smooth'].iloc[-1] > 0.3 else 'Low'
        },
        'statistics': {
            'mean_risk': float(df['social_risk'].mean()),
            'max_risk': float(df['social_risk'].max()),
            'min_risk': float(df['social_risk'].min()),
            'price_min': float(df['price'].min()),
            'price_max': float(df['price'].max())
        },
        'risk_weights': {
            'fear_greed': 0.35,
            'google_trends': 0.20,
            'price_volatility': 0.25,
            'price_momentum': 0.20
        },
        'data_sources': [
            'Bitcoin Historical Price (GitHub: Habrador/Bitcoin-price-visualization)',
            'Fear and Greed Index (GitHub: whit3rabbit/fear-greed-data)',
            'Google Trends Bitcoin Search (GitHub: guptamadhav/Google-Trends-Data)',
            'Bitcoin Comprehensive Metrics (GitHub: Yrzxiong/Bitcoin-Dataset)'
        ]
    }

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'analysis_summary.json')
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n[Summary] Analysis saved to: {output_path}")
    return summary


def main():
    """Main execution function."""
    print("=" * 70)
    print("  CRYPTOCURRENCY SOCIAL RISK ANALYSIS")
    print("  Analyzing Bitcoin sentiment using real historical data")
    print("=" * 70)

    # Ensure directories exist
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load all data from CSV files
    btc_df = load_btc_price_data()
    fear_greed_df = load_fear_greed_data()
    trends_df = load_google_trends_data()
    comprehensive_df = load_btc_comprehensive_data()

    if btc_df.empty:
        print("\n[Error] Cannot proceed without Bitcoin price data")
        return None, None

    # Calculate risk index
    calculator = RiskCalculator()
    risk_df = calculator.calculate(btc_df, fear_greed_df, trends_df, comprehensive_df)

    # Generate visualizations
    visualizer = Visualizer()
    main_chart = visualizer.plot_risk_overlay(risk_df)
    component_chart = visualizer.create_component_breakdown(risk_df)

    # Save summary
    summary = save_data_summary(risk_df)

    # Print final summary
    print("\n" + "=" * 70)
    print("  ANALYSIS COMPLETE")
    print("=" * 70)

    if not risk_df.empty:
        current_risk = risk_df['social_risk_smooth'].iloc[-1]
        current_price = risk_df['price'].iloc[-1]

        print(f"\n  Current BTC Price: ${current_price:,.2f}")
        print(f"  Social Risk Index: {current_risk:.3f}")
        print(f"  Risk Level: {summary['current_metrics']['risk_label']}")

        print(f"\n  Historical Range:")
        print(f"    Price: ${risk_df['price'].min():.2f} - ${risk_df['price'].max():.2f}")
        print(f"    Risk:  {risk_df['social_risk'].min():.3f} - {risk_df['social_risk'].max():.3f}")

    print(f"\n  Output files:")
    print(f"    - {main_chart}")
    print(f"    - {component_chart}")
    print(f"    - output/analysis_summary.json")
    print("\n" + "=" * 70)

    return risk_df, summary


if __name__ == "__main__":
    main()
