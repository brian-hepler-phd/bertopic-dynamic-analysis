#!/usr/bin/env python3
"""
Topic Alignment Across Moving Windows
--------------------------------------
Aligns topics across consecutive windows using multiple strategies:
1. Keyword-based (c-TF-IDF vectors)
2. Document-based (paper overlap)
3. Centroid-based (UMAP space)
4. Combined scoring

Usage:
    python align_topics.py
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Tuple, Set
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("topic_alignment")

# Paths
WINDOW_DIR = Path("results/topics/moving_windows")
ALIGNMENT_DIR = Path("results/topic_alignment")
ALIGNMENT_DIR.mkdir(exist_ok=True, parents=True)


class TopicAligner:
    """Aligns topics across consecutive windows using multiple strategies."""
    
    def __init__(self, window_dir: Path):
        self.window_dir = window_dir
        self.windows = self._load_all_windows()
        self.alignments = {}
        
    def _load_all_windows(self) -> List[Dict]:
        """Load all window data."""
        windows = []
        window_dirs = sorted([d for d in self.window_dir.iterdir() if d.is_dir()])
        
        for window_dir in window_dirs:
            metadata_file = window_dir / "metadata.json"
            if not metadata_file.exists():
                continue
                
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            # Load topic info
            topic_info = pd.read_csv(window_dir / "topic_info.csv")
            
            # Load keywords
            with open(window_dir / "topic_keywords.json", 'r') as f:
                keywords = json.load(f)
            
            # Load document topics
            doc_topics = pd.read_csv(window_dir / "document_topics.csv")
            
            windows.append({
                'id': metadata['window_id'],
                'label': metadata['window_label'],
                'start_date': metadata['start_date'],
                'end_date': metadata['end_date'],
                'metadata': metadata,
                'topic_info': topic_info,
                'keywords': keywords,
                'doc_topics': doc_topics,
                'dir': window_dir
            })
        
        logger.info(f"Loaded {len(windows)} windows")
        return windows
    
    def _build_keyword_vectors(self, keywords_1: Dict, keywords_2: Dict, top_n: int = 30) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Build keyword vectors for topics from two windows using a COMMON vocabulary.
    
        Args:
            keywords_1: Dict mapping topic_id -> [(word, weight), ...] for window 1
            keywords_2: Dict mapping topic_id -> [(word, weight), ...] for window 2
            top_n: Number of top keywords to use
        
        Returns:
            Tuple of (vectors_1, vectors_2) where both use the same vocabulary
        """
        # Collect all unique keywords across BOTH windows
        all_keywords = set()
        for topic_id, word_weights in keywords_1.items():
            for word, _ in word_weights[:top_n]:
                all_keywords.add(word)
        for topic_id, word_weights in keywords_2.items():
            for word, _ in word_weights[:top_n]:
                all_keywords.add(word)
    
        # Create keyword index
        keyword_to_idx = {word: idx for idx, word in enumerate(sorted(all_keywords))}
        vocab_size = len(keyword_to_idx)
    
        # Build vectors for window 1
        vectors_1 = {}
        for topic_id, word_weights in keywords_1.items():
            vector = np.zeros(vocab_size)
            for word, weight in word_weights[:top_n]:
                if word in keyword_to_idx:
                    vector[keyword_to_idx[word]] = weight
            # Normalize
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            vectors_1[int(topic_id)] = vector
    
        # Build vectors for window 2
        vectors_2 = {}
        for topic_id, word_weights in keywords_2.items():
            vector = np.zeros(vocab_size)
            for word, weight in word_weights[:top_n]:
                if word in keyword_to_idx:
                    vector[keyword_to_idx[word]] = weight
            # Normalize
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            vectors_2[int(topic_id)] = vector
    
        return vectors_1, vectors_2

    def align_by_keywords(
        self, 
        window_1: Dict, 
        window_2: Dict,
        threshold: float = 0.3,
        top_n_keywords: int = 30
    ) -> Tuple[Dict[int, int], np.ndarray]:
        """
        Align topics between two windows using keyword similarity.
    
        Args:
            window_1: First window data
            window_2: Second window data
            threshold: Minimum cosine similarity for alignment
            top_n_keywords: Number of keywords to use
        
        Returns:
            Tuple of (alignment_dict, similarity_matrix)
            alignment_dict maps topic_id in window_1 -> topic_id in window_2
        """
        # Build keyword vectors for both windows with COMMON vocabulary
        vectors_1, vectors_2 = self._build_keyword_vectors(
            window_1['keywords'], 
            window_2['keywords'], 
            top_n_keywords
        )
    
        # Get topic IDs (excluding -1)
        topics_1 = sorted([int(t) for t in vectors_1.keys() if int(t) != -1])
        topics_2 = sorted([int(t) for t in vectors_2.keys() if int(t) != -1])
    
        if not topics_1 or not topics_2:
            return {}, np.array([])
    
        # Build matrix of vectors
        matrix_1 = np.array([vectors_1[t] for t in topics_1])
        matrix_2 = np.array([vectors_2[t] for t in topics_2])
    
        # Now both matrices have the same number of columns!
        # Compute similarity matrix
        similarity = cosine_similarity(matrix_1, matrix_2)
    
        # Find best alignments using Hungarian algorithm
        # (maximizes total similarity)
        row_ind, col_ind = linear_sum_assignment(-similarity)
    
        # Filter by threshold
        alignments = {}
        for i, j in zip(row_ind, col_ind):
            if similarity[i, j] >= threshold:
                alignments[topics_1[i]] = topics_2[j]
    
        return alignments, similarity
    
    def align_by_documents(
        self,
        window_1: Dict,
        window_2: Dict,
        threshold: float = 0.2
    ) -> Tuple[Dict[int, int], np.ndarray]:
        """
        Align topics between two windows using document overlap.
        
        Args:
            window_1: First window data
            window_2: Second window data
            threshold: Minimum Jaccard similarity for alignment
            
        Returns:
            Tuple of (alignment_dict, jaccard_matrix)
        """
        # Get document-topic mappings
        doc_topics_1 = window_1['doc_topics']
        doc_topics_2 = window_2['doc_topics']
        
        # Find common documents
        common_docs = set(doc_topics_1['id']) & set(doc_topics_2['id'])
        
        if not common_docs:
            logger.warning(f"No common documents between windows {window_1['id']} and {window_2['id']}")
            return {}, np.array([])
        
        # Build document sets for each topic
        def get_topic_docs(doc_topics_df):
            topic_docs = defaultdict(set)
            for _, row in doc_topics_df.iterrows():
                if row['topic'] != -1:  # Exclude outliers
                    topic_docs[int(row['topic'])].add(row['id'])
            return topic_docs
        
        topic_docs_1 = get_topic_docs(doc_topics_1)
        topic_docs_2 = get_topic_docs(doc_topics_2)
        
        topics_1 = sorted(topic_docs_1.keys())
        topics_2 = sorted(topic_docs_2.keys())
        
        if not topics_1 or not topics_2:
            return {}, np.array([])
        
        # Compute Jaccard similarity matrix
        jaccard_matrix = np.zeros((len(topics_1), len(topics_2)))
        
        for i, t1 in enumerate(topics_1):
            docs_1 = topic_docs_1[t1] & common_docs  # Only consider common docs
            for j, t2 in enumerate(topics_2):
                docs_2 = topic_docs_2[t2] & common_docs
                
                if len(docs_1) == 0 or len(docs_2) == 0:
                    jaccard_matrix[i, j] = 0
                else:
                    intersection = len(docs_1 & docs_2)
                    union = len(docs_1 | docs_2)
                    jaccard_matrix[i, j] = intersection / union if union > 0 else 0
        
        # Find best alignments
        row_ind, col_ind = linear_sum_assignment(-jaccard_matrix)
        
        alignments = {}
        for i, j in zip(row_ind, col_ind):
            if jaccard_matrix[i, j] >= threshold:
                alignments[topics_1[i]] = topics_2[j]
        
        return alignments, jaccard_matrix
    
    def align_combined(
        self,
        window_1: Dict,
        window_2: Dict,
        keyword_weight: float = 0.5,
        document_weight: float = 0.5,
        threshold: float = 0.3
    ) -> Dict[int, int]:
        """
        Combine keyword and document alignments.
        
        Args:
            window_1: First window data
            window_2: Second window data
            keyword_weight: Weight for keyword similarity
            document_weight: Weight for document overlap
            threshold: Minimum combined score for alignment
            
        Returns:
            alignment_dict mapping topic_id in window_1 -> topic_id in window_2
        """
        # Get both alignments
        keyword_align, keyword_sim = self.align_by_keywords(window_1, window_2, threshold=0)
        doc_align, doc_jaccard = self.align_by_documents(window_1, window_2, threshold=0)
        
        # Normalize weights
        total_weight = keyword_weight + document_weight
        keyword_weight = keyword_weight / total_weight
        document_weight = document_weight / total_weight
        
        # Combine scores
        topics_1 = sorted(set(keyword_align.keys()) | set(doc_align.keys()))
        topics_2_set = set()
        if len(keyword_sim) > 0:
            topics_2_set.update(range(keyword_sim.shape[1]))
        if len(doc_jaccard) > 0:
            topics_2_set.update(range(doc_jaccard.shape[1]))
        topics_2 = sorted(topics_2_set)
        
        if not topics_1 or not topics_2:
            return {}
        
        # Build combined similarity matrix
        combined_sim = np.zeros((len(topics_1), len(topics_2)))
        
        # Add keyword similarity
        if len(keyword_sim) > 0:
            keyword_topics_1 = sorted([int(t) for t in window_1['keywords'].keys() if int(t) != -1])
            keyword_topics_2 = sorted([int(t) for t in window_2['keywords'].keys() if int(t) != -1])
            
            for i, t1 in enumerate(topics_1):
                if t1 in keyword_topics_1:
                    i_kw = keyword_topics_1.index(t1)
                    for j, t2 in enumerate(topics_2):
                        if t2 in keyword_topics_2:
                            j_kw = keyword_topics_2.index(t2)
                            combined_sim[i, j] += keyword_weight * keyword_sim[i_kw, j_kw]
        
        # Add document similarity
        if len(doc_jaccard) > 0:
            doc_topics_1 = sorted(set(window_1['doc_topics']['topic']) - {-1})
            doc_topics_2 = sorted(set(window_2['doc_topics']['topic']) - {-1})
            
            for i, t1 in enumerate(topics_1):
                if t1 in doc_topics_1:
                    i_doc = doc_topics_1.index(t1)
                    for j, t2 in enumerate(topics_2):
                        if t2 in doc_topics_2:
                            j_doc = doc_topics_2.index(t2)
                            combined_sim[i, j] += document_weight * doc_jaccard[i_doc, j_doc]
        
        # Find best alignments
        row_ind, col_ind = linear_sum_assignment(-combined_sim)
        
        alignments = {}
        for i, j in zip(row_ind, col_ind):
            if combined_sim[i, j] >= threshold:
                alignments[topics_1[i]] = topics_2[j]
        
        return alignments
    
    def align_all_windows(
        self,
        method: str = 'combined',
        **kwargs
    ) -> Dict[Tuple[int, int], Dict]:
        """
        Align topics across all consecutive window pairs.
        
        Args:
            method: 'keywords', 'documents', or 'combined'
            **kwargs: Additional arguments for alignment method
            
        Returns:
            Dict mapping (window_i, window_j) -> alignment_info
        """
        logger.info(f"Aligning all windows using method: {method}")
        
        all_alignments = {}
        
        for i in range(len(self.windows) - 1):
            window_1 = self.windows[i]
            window_2 = self.windows[i + 1]
            
            logger.info(f"Aligning {window_1['label']} -> {window_2['label']}")
            
            if method == 'keywords':
                alignments, similarity = self.align_by_keywords(window_1, window_2, **kwargs)
                alignment_info = {
                    'alignments': alignments,
                    'similarity_matrix': similarity,
                    'method': 'keywords'
                }
            elif method == 'documents':
                alignments, jaccard = self.align_by_documents(window_1, window_2, **kwargs)
                alignment_info = {
                    'alignments': alignments,
                    'similarity_matrix': jaccard,
                    'method': 'documents'
                }
            elif method == 'combined':
                alignments = self.align_combined(window_1, window_2, **kwargs)
                alignment_info = {
                    'alignments': alignments,
                    'method': 'combined'
                }
            else:
                raise ValueError(f"Unknown method: {method}")
            
            alignment_info['window_1_id'] = window_1['id']
            alignment_info['window_2_id'] = window_2['id']
            alignment_info['window_1_label'] = window_1['label']
            alignment_info['window_2_label'] = window_2['label']
            alignment_info['num_aligned'] = len(alignments)
            alignment_info['num_topics_1'] = len(window_1['topic_info'][window_1['topic_info']['Topic'] != -1])
            alignment_info['num_topics_2'] = len(window_2['topic_info'][window_2['topic_info']['Topic'] != -1])
            
            all_alignments[(window_1['id'], window_2['id'])] = alignment_info
            
            logger.info(f"  Aligned {len(alignments)} topics out of "
                       f"{alignment_info['num_topics_1']} (W{window_1['id']}) and "
                       f"{alignment_info['num_topics_2']} (W{window_2['id']})")
        
        self.alignments = all_alignments
        return all_alignments
    
    def build_topic_lineages(self) -> Dict[str, List]:
        """
        Build topic lineages across all windows.
        
        A lineage is a sequence of topics that are aligned across consecutive windows.
        
        Returns:
            Dict mapping lineage_id -> list of (window_id, topic_id) tuples
        """
        logger.info("Building topic lineages...")
        
        if not self.alignments:
            logger.error("Must run align_all_windows() first")
            return {}
        
        # Build forward and backward mappings
        forward = {}  # (window_id, topic_id) -> (next_window_id, topic_id)
        backward = {}  # (window_id, topic_id) -> (prev_window_id, topic_id)
        
        for (w1_id, w2_id), info in self.alignments.items():
            for t1, t2 in info['alignments'].items():
                forward[(w1_id, t1)] = (w2_id, t2)
                backward[(w2_id, t2)] = (w1_id, t1)
        
        # Find all lineages (connected components)
        lineages = []
        visited = set()
        
        # Start from window 0
        for topic_id in self.windows[0]['topic_info']['Topic']:
            if topic_id == -1:
                continue
            
            start = (0, int(topic_id))
            if start in visited:
                continue
            
            # Trace forward
            lineage = [start]
            visited.add(start)
            current = start
            
            while current in forward:
                next_node = forward[current]
                lineage.append(next_node)
                visited.add(next_node)
                current = next_node
            
            lineages.append(lineage)
        
        # Find topics that start in later windows (new topics)
        for window in self.windows[1:]:
            for topic_id in window['topic_info']['Topic']:
                if topic_id == -1:
                    continue
                
                start = (window['id'], int(topic_id))
                if start in visited or start in backward:
                    continue
                
                # New topic - trace forward
                lineage = [start]
                visited.add(start)
                current = start
                
                while current in forward:
                    next_node = forward[current]
                    lineage.append(next_node)
                    visited.add(next_node)
                    current = next_node
                
                lineages.append(lineage)
        
        logger.info(f"Found {len(lineages)} topic lineages")
        
        # Convert to dict with meaningful IDs
        lineage_dict = {}
        for i, lineage in enumerate(lineages):
            lineage_id = f"lineage_{i:04d}"
            lineage_dict[lineage_id] = lineage
        
        return lineage_dict
    
    def save_alignments(self, output_file: Path):
        """Save alignment results to CSV."""
        if not self.alignments:
            logger.error("No alignments to save")
            return
        
        rows = []
        for (w1_id, w2_id), info in self.alignments.items():
            for t1, t2 in info['alignments'].items():
                rows.append({
                    'window_1_id': w1_id,
                    'window_1_label': info['window_1_label'],
                    'topic_1_id': t1,
                    'window_2_id': w2_id,
                    'window_2_label': info['window_2_label'],
                    'topic_2_id': t2,
                    'method': info['method']
                })
        
        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False)
        logger.info(f"Saved alignments to {output_file}")
    
    def save_lineages(self, lineages: Dict, output_file: Path):
        """Save topic lineages to CSV."""
        rows = []
        for lineage_id, lineage in lineages.items():
            for window_id, topic_id in lineage:
                rows.append({
                    'lineage_id': lineage_id,
                    'window_id': window_id,
                    'window_label': self.windows[window_id]['label'],
                    'topic_id': topic_id,
                    'position_in_lineage': lineage.index((window_id, topic_id)),
                    'lineage_length': len(lineage)
                })
        
        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False)
        logger.info(f"Saved lineages to {output_file}")
    
    def visualize_alignment_summary(self, output_file: Path):
        """Create visualization of alignment statistics."""
        if not self.alignments:
            logger.error("No alignments to visualize")
            return
        
        # Prepare data
        data = []
        for (w1_id, w2_id), info in sorted(self.alignments.items()):
            alignment_rate = info['num_aligned'] / info['num_topics_1'] * 100
            data.append({
                'transition': f"{w1_id}→{w2_id}",
                'window_pair': f"{info['window_1_label']}\n→\n{info['window_2_label']}",
                'aligned': info['num_aligned'],
                'topics_w1': info['num_topics_1'],
                'topics_w2': info['num_topics_2'],
                'alignment_rate': alignment_rate
            })
        
        df = pd.DataFrame(data)
        
        # Create figure
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot 1: Number of aligned topics
        ax1 = axes[0]
        x = range(len(df))
        ax1.plot(x, df['topics_w1'], 'o-', label='Topics in Window 1', alpha=0.7)
        ax1.plot(x, df['topics_w2'], 's-', label='Topics in Window 2', alpha=0.7)
        ax1.plot(x, df['aligned'], '^-', label='Aligned Topics', linewidth=2)
        ax1.set_xlabel('Window Transition')
        ax1.set_ylabel('Number of Topics')
        ax1.set_title('Topic Alignment Across Windows')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(x[::2])
        ax1.set_xticklabels([df['transition'].iloc[i] for i in range(0, len(df), 2)], rotation=45)
        
        # Plot 2: Alignment rate
        ax2 = axes[1]
        ax2.bar(x, df['alignment_rate'], alpha=0.7)
        ax2.set_xlabel('Window Transition')
        ax2.set_ylabel('Alignment Rate (%)')
        ax2.set_title('Percentage of Topics Aligned to Next Window')
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_xticks(x[::2])
        ax2.set_xticklabels([df['transition'].iloc[i] for i in range(0, len(df), 2)], rotation=45)
        ax2.axhline(y=50, color='r', linestyle='--', alpha=0.5, label='50% threshold')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"Saved alignment visualization to {output_file}")
        plt.close()


def main():
    """Main execution."""
    logger.info("Starting topic alignment analysis...")
    
    # Initialize aligner
    aligner = TopicAligner(WINDOW_DIR)
    
    # Method 1: Keyword-based alignment
    logger.info("\n" + "="*60)
    logger.info("METHOD 1: Keyword-based alignment")
    logger.info("="*60)
    alignments_keywords = aligner.align_all_windows(
        method='keywords',
        threshold=0.3,
        top_n_keywords=30
    )
    aligner.save_alignments(ALIGNMENT_DIR / "alignments_keywords.csv")
    
    # Method 2: Document-based alignment
    logger.info("\n" + "="*60)
    logger.info("METHOD 2: Document-based alignment")
    logger.info("="*60)
    aligner.alignments = {}  # Reset
    alignments_documents = aligner.align_all_windows(
        method='documents',
        threshold=0.2
    )
    aligner.save_alignments(ALIGNMENT_DIR / "alignments_documents.csv")
    
    # Method 3: Combined alignment
    logger.info("\n" + "="*60)
    logger.info("METHOD 3: Combined alignment")
    logger.info("="*60)
    aligner.alignments = {}  # Reset
    alignments_combined = aligner.align_all_windows(
        method='combined',
        keyword_weight=0.6,
        document_weight=0.4,
        threshold=0.3
    )
    aligner.save_alignments(ALIGNMENT_DIR / "alignments_combined.csv")
    
    # Build topic lineages from combined alignment
    logger.info("\n" + "="*60)
    logger.info("Building topic lineages...")
    logger.info("="*60)
    lineages = aligner.build_topic_lineages()
    aligner.save_lineages(lineages, ALIGNMENT_DIR / "topic_lineages.csv")
    
    # Visualize
    aligner.visualize_alignment_summary(ALIGNMENT_DIR / "alignment_summary.png")
    
    # Summary statistics
    logger.info("\n" + "="*60)
    logger.info("SUMMARY STATISTICS")
    logger.info("="*60)
    
    # Lineage length distribution
    lineage_lengths = [len(l) for l in lineages.values()]
    logger.info(f"Total lineages: {len(lineages)}")
    logger.info(f"Lineage length - Min: {min(lineage_lengths)}, "
               f"Max: {max(lineage_lengths)}, "
               f"Mean: {np.mean(lineage_lengths):.1f}")
    
    # Count persistent topics (appear in all/most windows)
    persistent = [l for l in lineages.values() if len(l) >= 15]  # >70% of windows
    logger.info(f"Persistent topics (≥15 windows): {len(persistent)}")
    
    # Count emerging topics (start after window 0)
    emerging = [l for l in lineages.values() if l[0][0] > 0]
    logger.info(f"Emerging topics (start after W0): {len(emerging)}")
    
    # Count dying topics (end before window 20)
    dying = [l for l in lineages.values() if l[-1][0] < 20]
    logger.info(f"Dying topics (end before W20): {len(dying)}")
    
    logger.info("\n" + "="*60)
    logger.info("Topic alignment complete!")
    logger.info(f"Results saved to: {ALIGNMENT_DIR}")
    logger.info("="*60)


if __name__ == "__main__":
    main()