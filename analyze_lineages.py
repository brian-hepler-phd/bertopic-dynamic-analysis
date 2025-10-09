#!/usr/bin/env python3
"""
Analyze topic lineages to identify patterns
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Load data
lineages = pd.read_csv('results/topic_alignment/topic_lineages.csv')

print("="*60)
print("TOPIC LINEAGE ANALYSIS")
print("="*60)

# 1. Lineage length distribution
lineage_lengths = lineages.groupby('lineage_id')['lineage_length'].first()

print(f"\nTotal unique lineages: {len(lineage_lengths)}")
print(f"Lineage length statistics:")
print(f"  Min: {lineage_lengths.min()} windows")
print(f"  Max: {lineage_lengths.max()} windows")
print(f"  Mean: {lineage_lengths.mean():.1f} windows")
print(f"  Median: {lineage_lengths.median():.0f} windows")

# 2. Categorize lineages
persistent = lineage_lengths[lineage_lengths >= 15]  # ≥71% of windows
long_lived = lineage_lengths[(lineage_lengths >= 10) & (lineage_lengths < 15)]
medium = lineage_lengths[(lineage_lengths >= 5) & (lineage_lengths < 10)]
short = lineage_lengths[lineage_lengths < 5]

print(f"\nLineage categories:")
print(f"  Persistent (≥15 windows): {len(persistent)} ({len(persistent)/len(lineage_lengths)*100:.1f}%)")
print(f"  Long-lived (10-14 windows): {len(long_lived)} ({len(long_lived)/len(lineage_lengths)*100:.1f}%)")
print(f"  Medium (5-9 windows): {len(medium)} ({len(medium)/len(lineage_lengths)*100:.1f}%)")
print(f"  Short (<5 windows): {len(short)} ({len(short)/len(lineage_lengths)*100:.1f}%)")

# 3. Birth and death patterns
lineage_births = lineages.groupby('lineage_id')['window_id'].min()
lineage_deaths = lineages.groupby('lineage_id')['window_id'].max()

print(f"\nTopic emergence (birth window):")
for w in range(0, 21, 5):
    born_in_window = ((lineage_births >= w) & (lineage_births < w+5)).sum()
    print(f"  Windows {w}-{w+4}: {born_in_window} topics emerged")

print(f"\nTopic death (last appearance):")
for w in range(0, 21, 5):
    died_in_window = ((lineage_deaths >= w) & (lineage_deaths < w+5)).sum()
    print(f"  Windows {w}-{w+4}: {died_in_window} topics ended")

# 4. Topics that span the entire period
full_span = lineage_lengths[lineage_lengths == 21]
print(f"\n🏆 Topics spanning ALL 21 windows: {len(full_span)}")

# 5. Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Lineage length distribution
ax1 = axes[0, 0]
ax1.hist(lineage_lengths, bins=21, edgecolor='black', alpha=0.7)
ax1.set_xlabel('Lineage Length (# of Windows)')
ax1.set_ylabel('Number of Lineages')
ax1.set_title('Distribution of Topic Lineage Lengths')
ax1.axvline(lineage_lengths.median(), color='r', linestyle='--', label=f'Median: {lineage_lengths.median():.0f}')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Topic births by window
ax2 = axes[0, 1]
births_by_window = lineage_births.value_counts().sort_index()
ax2.bar(births_by_window.index, births_by_window.values, alpha=0.7)
ax2.set_xlabel('Window ID')
ax2.set_ylabel('Number of Topics Born')
ax2.set_title('Topic Emergence Over Time')
ax2.grid(True, alpha=0.3, axis='y')

# Plot 3: Topic deaths by window
ax3 = axes[1, 0]
deaths_by_window = lineage_deaths.value_counts().sort_index()
ax3.bar(deaths_by_window.index, deaths_by_window.values, alpha=0.7, color='orange')
ax3.set_xlabel('Window ID')
ax3.set_ylabel('Number of Topics Ended')
ax3.set_title('Topic Death Over Time')
ax3.grid(True, alpha=0.3, axis='y')

# Plot 4: Active topics per window
ax4 = axes[1, 1]
active_by_window = lineages.groupby('window_id')['lineage_id'].nunique()
ax4.plot(active_by_window.index, active_by_window.values, 'o-', linewidth=2)
ax4.set_xlabel('Window ID')
ax4.set_ylabel('Number of Active Topics')
ax4.set_title('Active Topics Per Window')
ax4.grid(True, alpha=0.3)
ax4.fill_between(active_by_window.index, active_by_window.values, alpha=0.3)

plt.tight_layout()
plt.savefig('results/topic_alignment/lineage_analysis.png', dpi=300, bbox_inches='tight')
print(f"\n📊 Saved visualization to results/topic_alignment/lineage_analysis.png")

# 6. Identify most persistent topics
print(f"\n{'='*60}")
print("TOP 10 MOST PERSISTENT TOPICS")
print(f"{'='*60}")

# Get the most persistent lineages
top_persistent = lineage_lengths.nlargest(10)
for rank, (lineage_id, length) in enumerate(top_persistent.items(), 1):
    lineage_data = lineages[lineages['lineage_id'] == lineage_id]
    first_window = lineage_data['window_label'].iloc[0]
    last_window = lineage_data['window_label'].iloc[-1]
    print(f"{rank:2d}. {lineage_id}: {length} windows ({first_window} → {last_window})")

print(f"\n{'='*60}")
print("Analysis complete!")
print(f"{'='*60}")