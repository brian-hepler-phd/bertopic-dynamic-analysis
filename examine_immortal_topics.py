#!/usr/bin/env python3
"""
Examine the 7 immortal topics that span all 31 windows (2007-2025)
"""

import pandas as pd
import json
from pathlib import Path

# Load data
lineages = pd.read_csv('results/topic_alignment/topic_lineages.csv')
WINDOW_DIR = Path("results/topics/moving_windows")

# Get the 7 immortal lineages (span all 31 windows)
immortal_lineages = lineages.groupby('lineage_id')['lineage_length'].first()
immortal_lineages = immortal_lineages[immortal_lineages == 31].index.tolist()

print("="*80)
print(f"THE {len(immortal_lineages)} IMMORTAL TOPICS OF ALGEBRAIC GEOMETRY (2007-2025)")
print("="*80)
print()

# For each immortal lineage, get keywords from first, middle, and last window
for i, lineage_id in enumerate(sorted(immortal_lineages), 1):
    lineage_data = lineages[lineages['lineage_id'] == lineage_id]
    
    # First window (Window 0)
    first_row = lineage_data[lineage_data['window_id'] == 0].iloc[0]
    first_topic_id = str(int(first_row['topic_id']))
    
    # Middle window (Window 15 - around 2014-2017)
    middle_row = lineage_data[lineage_data['window_id'] == 15].iloc[0]
    middle_topic_id = str(int(middle_row['topic_id']))
    
    # Last window (Window 30)
    last_row = lineage_data[lineage_data['window_id'] == 30].iloc[0]
    last_topic_id = str(int(last_row['topic_id']))
    
    # Load keywords from first window
    first_window_dir = WINDOW_DIR / "window_000_2007Q1-2010Q1"
    with open(first_window_dir / "topic_keywords.json", 'r') as f:
        first_keywords = json.load(f)
    
    # Load keywords from middle window
    middle_window_dir = WINDOW_DIR / "window_015_2014Q3-2017Q3"
    with open(middle_window_dir / "topic_keywords.json", 'r') as f:
        middle_keywords = json.load(f)
    
    # Load keywords from last window
    last_window_dir = WINDOW_DIR / "window_030_2022Q1-2025Q1"
    with open(last_window_dir / "topic_keywords.json", 'r') as f:
        last_keywords = json.load(f)
    
    # Get topic size from first, middle, and last window
    first_topic_info = pd.read_csv(first_window_dir / "topic_info.csv")
    middle_topic_info = pd.read_csv(middle_window_dir / "topic_info.csv")
    last_topic_info = pd.read_csv(last_window_dir / "topic_info.csv")
    
    first_size = first_topic_info[first_topic_info['Topic'] == int(first_topic_id)]['Count'].values[0]
    middle_size = middle_topic_info[middle_topic_info['Topic'] == int(middle_topic_id)]['Count'].values[0]
    last_size = last_topic_info[last_topic_info['Topic'] == int(last_topic_id)]['Count'].values[0]
    
    # Get top 5 keywords
    first_top5 = [word for word, weight in first_keywords[first_topic_id][:5]]
    middle_top5 = [word for word, weight in middle_keywords[middle_topic_id][:5]]
    last_top5 = [word for word, weight in last_keywords[last_topic_id][:5]]
    
    # Calculate overall growth
    growth_pct = ((last_size - first_size) / first_size) * 100
    growth_marker = "📈" if growth_pct > 50 else "📉" if growth_pct < -20 else "➡️"
    
    print(f"{i:2d}. {lineage_id} {growth_marker}")
    print(f"    2007-2010 ({first_size:3d} papers): {', '.join(first_top5)}")
    print(f"    2014-2017 ({middle_size:3d} papers): {', '.join(middle_top5)}")
    print(f"    2022-2025 ({last_size:3d} papers): {', '.join(last_top5)}")
    print(f"    Growth: {growth_pct:+.0f}%")
    print()

print("="*80)
print("Legend: 📈 Growing (>50%), ➡️ Stable (-20% to +50%), 📉 Declining (<-20%)")
print("="*80)