#!/usr/bin/env python3
"""
Examine the 49 immortal topics that span all 21 windows
"""

import pandas as pd
import json
from pathlib import Path

# Load data
lineages = pd.read_csv('results/topic_alignment/topic_lineages.csv')
WINDOW_DIR = Path("results/topics/moving_windows")

# Get the 49 immortal lineages
immortal_lineages = lineages.groupby('lineage_id')['lineage_length'].first()
immortal_lineages = immortal_lineages[immortal_lineages == 21].index.tolist()

print("="*80)
print(f"THE 49 IMMORTAL TOPICS OF ALGEBRAIC GEOMETRY (2015-2025)")
print("="*80)
print()

# For each immortal lineage, get keywords from first and last window
for i, lineage_id in enumerate(sorted(immortal_lineages), 1):
    lineage_data = lineages[lineages['lineage_id'] == lineage_id]
    
    # First window (Window 0)
    first_row = lineage_data[lineage_data['window_id'] == 0].iloc[0]
    first_topic_id = str(int(first_row['topic_id']))
    
    # Last window (Window 20)
    last_row = lineage_data[lineage_data['window_id'] == 20].iloc[0]
    last_topic_id = str(int(last_row['topic_id']))
    
    # Load keywords from first window
    first_window_dir = WINDOW_DIR / "window_000_2015Q1-2020Q1"
    with open(first_window_dir / "topic_keywords.json", 'r') as f:
        first_keywords = json.load(f)
    
    # Load keywords from last window
    last_window_dir = WINDOW_DIR / "window_020_2020Q1-2025Q1"
    with open(last_window_dir / "topic_keywords.json", 'r') as f:
        last_keywords = json.load(f)
    
    # Get topic size from first and last window
    first_topic_info = pd.read_csv(first_window_dir / "topic_info.csv")
    last_topic_info = pd.read_csv(last_window_dir / "topic_info.csv")
    
    first_size = first_topic_info[first_topic_info['Topic'] == int(first_topic_id)]['Count'].values[0]
    last_size = last_topic_info[last_topic_info['Topic'] == int(last_topic_id)]['Count'].values[0]
    
    # Get top 5 keywords
    first_top5 = [word for word, weight in first_keywords[first_topic_id][:5]]
    last_top5 = [word for word, weight in last_keywords[last_topic_id][:5]]
    
    # Calculate growth
    growth_pct = ((last_size - first_size) / first_size) * 100
    growth_marker = "📈" if growth_pct > 50 else "📉" if growth_pct < -20 else "➡️"
    
    print(f"{i:2d}. {lineage_id} {growth_marker}")
    print(f"    2015 ({first_size:3d} papers): {', '.join(first_top5)}")
    print(f"    2025 ({last_size:3d} papers): {', '.join(last_top5)}")
    print(f"    Growth: {growth_pct:+.0f}%")
    print()

print("="*80)
print("Legend: 📈 Growing (>50%), ➡️ Stable (-20% to +50%), 📉 Declining (<-20%)")
print("="*80)