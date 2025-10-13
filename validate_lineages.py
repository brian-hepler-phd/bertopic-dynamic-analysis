#!/usr/bin/env python3
"""
Validate Topic Lineage Quality
-------------------------------
Checks if long lineages are genuine or artifacts of misalignment
by examining document overlap and keyword stability.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
WINDOW_DIR = Path("results/topics/moving_windows")
RESULTS_DIR = Path("results/topic_alignment")

# Load data
lineages = pd.read_csv(RESULTS_DIR / "topic_lineages.csv")

def get_window_dir(window_id, window_label):
    """Get the directory path for a window."""
    return WINDOW_DIR / f"window_{window_id:03d}_{window_label}"

def load_topic_papers(window_id, window_label, topic_id):
    """Load paper IDs for a specific topic in a window."""
    window_dir = get_window_dir(window_id, window_label)
    doc_topics = pd.read_csv(window_dir / "document_topics.csv")
    papers = doc_topics[doc_topics['topic'] == topic_id]['id'].tolist()
    return set(papers)

def load_topic_keywords(window_id, window_label, topic_id):
    """Load keywords for a specific topic in a window."""
    window_dir = get_window_dir(window_id, window_label)
    with open(window_dir / "topic_keywords.json", 'r') as f:
        keywords = json.load(f)
    return keywords.get(str(topic_id), [])

def compute_keyword_vector(keywords, vocab, top_n=30):
    """Convert keyword list to vector using shared vocabulary."""
    vector = np.zeros(len(vocab))
    for word, weight in keywords[:top_n]:
        if word in vocab:
            vector[vocab[word]] = weight
    # Normalize
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector

def analyze_lineage(lineage_id, lineages_df):
    """
    Comprehensive analysis of a single lineage.
    Returns metrics on document overlap and keyword stability.
    """
    lineage_data = lineages_df[lineages_df['lineage_id'] == lineage_id].sort_values('window_id')
    
    if len(lineage_data) < 2:
        return None
    
    # Initialize results
    results = {
        'lineage_id': lineage_id,
        'length': len(lineage_data),
        'first_window': lineage_data['window_id'].min(),
        'last_window': lineage_data['window_id'].max(),
        'overlaps': [],
        'jaccard_scores': [],
        'keyword_similarities': [],
        'topic_sizes': [],
        'growth_rates': []
    }
    
    # Collect all keywords for shared vocabulary
    all_keywords = set()
    keyword_data = []
    
    for _, row in lineage_data.iterrows():
        keywords = load_topic_keywords(row['window_id'], row['window_label'], row['topic_id'])
        keyword_data.append(keywords)
        for word, _ in keywords[:30]:
            all_keywords.add(word)
    
    # Create vocabulary
    vocab = {word: idx for idx, word in enumerate(sorted(all_keywords))}
    
    # Analyze consecutive window pairs
    for i in range(len(lineage_data) - 1):
        row1 = lineage_data.iloc[i]
        row2 = lineage_data.iloc[i + 1]
        
        # Document overlap
        papers1 = load_topic_papers(row1['window_id'], row1['window_label'], row1['topic_id'])
        papers2 = load_topic_papers(row2['window_id'], row2['window_label'], row2['topic_id'])
        
        overlap = len(papers1 & papers2)
        union = len(papers1 | papers2)
        jaccard = overlap / union if union > 0 else 0
        
        results['overlaps'].append(overlap)
        results['jaccard_scores'].append(jaccard)
        results['topic_sizes'].append((len(papers1), len(papers2)))
        
        # Growth rate
        growth = (len(papers2) - len(papers1)) / len(papers1) if len(papers1) > 0 else 0
        results['growth_rates'].append(growth)
        
        # Keyword similarity
        vec1 = compute_keyword_vector(keyword_data[i], vocab)
        vec2 = compute_keyword_vector(keyword_data[i + 1], vocab)
        
        sim = cosine_similarity([vec1], [vec2])[0, 0]
        results['keyword_similarities'].append(sim)
    
    # Summary statistics
    results['mean_jaccard'] = np.mean(results['jaccard_scores'])
    results['min_jaccard'] = np.min(results['jaccard_scores'])
    results['mean_keyword_sim'] = np.mean(results['keyword_similarities'])
    results['min_keyword_sim'] = np.min(results['keyword_similarities'])
    results['mean_growth'] = np.mean(results['growth_rates'])
    results['volatility'] = np.std(results['growth_rates'])
    
    # Quality score: high = genuine lineage, low = likely misalignment
    # Penalize low document overlap and low keyword similarity
    quality = (results['mean_jaccard'] * 0.6 + results['mean_keyword_sim'] * 0.4)
    results['quality_score'] = quality
    
    return results

def plot_lineage_trajectory(lineage_results, output_file):
    """Plot the trajectory of document overlap and keyword similarity."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Jaccard similarity over time
    ax1 = axes[0, 0]
    ax1.plot(lineage_results['jaccard_scores'], 'o-', linewidth=2)
    ax1.axhline(y=0.2, color='r', linestyle='--', alpha=0.5, label='0.2 threshold')
    ax1.set_xlabel('Window Transition')
    ax1.set_ylabel('Jaccard Similarity')
    ax1.set_title(f"{lineage_results['lineage_id']}: Document Overlap")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Keyword similarity over time
    ax2 = axes[0, 1]
    ax2.plot(lineage_results['keyword_similarities'], 's-', linewidth=2, color='orange')
    ax2.axhline(y=0.3, color='r', linestyle='--', alpha=0.5, label='0.3 threshold')
    ax2.set_xlabel('Window Transition')
    ax2.set_ylabel('Keyword Cosine Similarity')
    ax2.set_title(f"{lineage_results['lineage_id']}: Keyword Stability")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Topic size over time
    ax3 = axes[1, 0]
    sizes1 = [s[0] for s in lineage_results['topic_sizes']]
    sizes2 = [s[1] for s in lineage_results['topic_sizes']]
    sizes = sizes1 + [sizes2[-1]]  # Include last size
    ax3.plot(range(len(sizes)), sizes, '^-', linewidth=2, color='green')
    ax3.set_xlabel('Window Index')
    ax3.set_ylabel('Number of Papers')
    ax3.set_title(f"{lineage_results['lineage_id']}: Topic Size Evolution")
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Growth rate
    ax4 = axes[1, 1]
    ax4.bar(range(len(lineage_results['growth_rates'])), lineage_results['growth_rates'], alpha=0.7)
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax4.set_xlabel('Window Transition')
    ax4.set_ylabel('Growth Rate')
    ax4.set_title(f"{lineage_results['lineage_id']}: Growth Volatility")
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved trajectory plot to {output_file}")

def main():
    """Main analysis."""
    print("="*80)
    print("VALIDATING TOPIC LINEAGES")
    print("="*80)
    print()
    
    # Get the 7 immortal lineages
    immortal_lineages = lineages.groupby('lineage_id')['lineage_length'].first()
    immortal_lineages = immortal_lineages[immortal_lineages == 31].index.tolist()
    
    print(f"Analyzing {len(immortal_lineages)} immortal lineages...")
    print()
    
    # Analyze each immortal lineage
    immortal_results = []
    
    for lineage_id in sorted(immortal_lineages):
        print(f"Analyzing {lineage_id}...")
        results = analyze_lineage(lineage_id, lineages)
        
        if results:
            immortal_results.append(results)
            
            # Print summary
            print(f"  Mean Jaccard: {results['mean_jaccard']:.3f} (min: {results['min_jaccard']:.3f})")
            print(f"  Mean Keyword Sim: {results['mean_keyword_sim']:.3f} (min: {results['min_keyword_sim']:.3f})")
            print(f"  Quality Score: {results['quality_score']:.3f}")
            print(f"  Mean Growth: {results['mean_growth']:+.2%}, Volatility: {results['volatility']:.3f}")
            print()
            
            # Plot individual trajectory
            plot_file = RESULTS_DIR / f"lineage_trajectory_{lineage_id}.png"
            plot_lineage_trajectory(results, plot_file)
    
    # Create summary comparison
    print("="*80)
    print("SUMMARY: IMMORTAL LINEAGES QUALITY")
    print("="*80)
    
    summary_df = pd.DataFrame([{
        'lineage_id': r['lineage_id'],
        'mean_jaccard': r['mean_jaccard'],
        'min_jaccard': r['min_jaccard'],
        'mean_keyword_sim': r['mean_keyword_sim'],
        'min_keyword_sim': r['min_keyword_sim'],
        'quality_score': r['quality_score'],
        'mean_growth': r['mean_growth'],
        'volatility': r['volatility']
    } for r in immortal_results])
    
    print(summary_df.to_string(index=False))
    print()
    
    # Save summary
    summary_df.to_csv(RESULTS_DIR / "immortal_lineages_quality.csv", index=False)
    print(f"Saved summary to {RESULTS_DIR / 'immortal_lineages_quality.csv'}")
    
    # Identify potential issues
    print()
    print("="*80)
    print("QUALITY ASSESSMENT")
    print("="*80)
    
    high_quality = summary_df[summary_df['quality_score'] > 0.5]
    medium_quality = summary_df[(summary_df['quality_score'] >= 0.3) & (summary_df['quality_score'] <= 0.5)]
    low_quality = summary_df[summary_df['quality_score'] < 0.3]
    
    print(f"High Quality (>0.5): {len(high_quality)} lineages")
    for _, row in high_quality.iterrows():
        print(f"  {row['lineage_id']}: Quality={row['quality_score']:.3f}")
    
    print(f"\nMedium Quality (0.3-0.5): {len(medium_quality)} lineages")
    for _, row in medium_quality.iterrows():
        print(f"  {row['lineage_id']}: Quality={row['quality_score']:.3f}")
    
    print(f"\nLow Quality (<0.3): {len(low_quality)} lineages ⚠️")
    for _, row in low_quality.iterrows():
        print(f"  {row['lineage_id']}: Quality={row['quality_score']:.3f} - POTENTIAL MISALIGNMENT")
    
    print()
    print("="*80)

if __name__ == "__main__":
    main()