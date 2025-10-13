#!/usr/bin/env python3

import sys
from pathlib import Path

"""
BERTopic Analysis for Research Compass - Moving Window Version with Global UMAP
------------------------------------------
This script performs topic modeling analysis on arXiv papers using a moving window:
1. Loads and processes pre-cleaned arXiv data from CSV
2. Creates embeddings for ALL documents once
3. Fits UMAP ONCE on all documents (global manifold)
4. Creates 5-year windows moving in quarterly increments
5. For each window, uses the global UMAP projection + window-specific HDBSCAN
6. Saves topic modeling results for downstream analysis

Usage:
    python build_topics_moving_window.py --custom-csv data/cleaned/AG_arxiv_disambiguated.csv
"""

import os
import gc
import argparse
import logging
from datetime import datetime
import json
from typing import Dict, List, Tuple, Optional

# Config
from config_manager import ConfigManager 

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# Import BERTopic and dependencies
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from hdbscan import HDBSCAN
from umap import UMAP
from sentence_transformers import SentenceTransformer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("topic_analyzer")

# Disable tokenizers parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Set number of threads for different libraries
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["VECLIB_MAXIMUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"

# Constants
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
TOPIC_DIR = RESULTS_DIR / "topics"
WINDOW_DIR = TOPIC_DIR / "moving_windows"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
UMAP_DIR = DATA_DIR / "umap"  # NEW: Store global UMAP

for dir_path in [DATA_DIR, RESULTS_DIR, TOPIC_DIR, WINDOW_DIR, EMBEDDINGS_DIR, UMAP_DIR]:
    dir_path.mkdir(exist_ok=True, parents=True)

# Common English stopwords plus math/research specific ones
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", 
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being", 
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't", 
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during", 
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have", 
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", 
    "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", 
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", 
    "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", 
    "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", 
    "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", 
    "she's", "should", "shouldn't", "so", "some", "such", "than", "that", "that's", 
    "the", "their", "theirs", "them", "themselves", "then", "there", "there's", 
    "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", 
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", 
    "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", 
    "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why", 
    "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", 
    "you've", "your", "yours", "yourself", "yourselves",
    # Research/math specific stopwords
    "prove", "paper", "show", "result", "consider", "using", "use", "given", "thus",
    "therefore", "hence", "obtain", "we", "our", "propose", "method", "approach",
    "introduce", "study", "analyze", "present", "develop", "data", "set", "model",
    "algorithm", "equation", "function", "theorem", "lemma", "define", "definition",
    "example", "problem", "solution", "property", "application",
    "algorithm", "method", "system", "network", "learning", "classification", 
    "optimization", "performance", "experimental", "evaluation", "dataset", 
    "training", "testing", "validation", "accuracy", "precision", "recall"
}


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze topics in arXiv papers using BERTopic with moving windows and global UMAP"
    )
    parser.add_argument(
        "--custom-csv",
        type=str,
        default="data/cleaned/AG_arxiv_disambiguated.csv",
        help="Path to the CSV file with pre-cleaned arXiv data"
    )
    parser.add_argument(
        "--categories", 
        nargs="+", 
        default=None,
        help="Optional: Specific categories to filter (e.g., math.AG math.AT)"
    )
    parser.add_argument(
        "--start-year", 
        type=int, 
        default=2007,
        help="Start year for analysis"
    )
    parser.add_argument(
        "--end-year", 
        type=int, 
        default=2025,
        help="End year for analysis (exclusive)"
    )
    parser.add_argument(
        "--window-years", 
        type=int, 
        default=3,
        help="Window size in years"
    )
    parser.add_argument(
        "--step-months", 
        type=int, 
        default=6,
        help="Step size in months (3 = quarterly)"
    )
    parser.add_argument(
        "--min-topic-size", 
        type=int, 
        default=20,
        help="Minimum cluster size for topics"
    )
    parser.add_argument(
        "--recompute-embeddings",
        action="store_true",
        help="Force recomputation of embeddings even if cached"
    )
    parser.add_argument(
        "--recompute-umap",
        action="store_true",
        help="Force recomputation of UMAP even if cached"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Enable verbose output"
    )
    return parser.parse_args()


def load_custom_csv(csv_path):
    """
    Load a pre-cleaned CSV file with arXiv papers.
    
    Args:
        csv_path: Path to the CSV file
    
    Returns:
        DataFrame with paper data
    """
    logger.info(f"Loading custom CSV file: {csv_path}")
    
    try:
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(df)} papers from {csv_path}")
        
        # Convert date columns to datetime
        if "update_date" in df.columns:
            df["updated_date"] = pd.to_datetime(df["update_date"])
            
        # We need a 'published_date' for filtering
        if "published_date" not in df.columns and "updated_date" in df.columns:
            df["published_date"] = df["updated_date"]
        
        # Ensure datetime format
        if "published_date" in df.columns:
            df["published_date"] = pd.to_datetime(df["published_date"])
        
        # Create text field for NLP
        if "text_for_nlp" not in df.columns and "title" in df.columns and "abstract" in df.columns:
            df["text_for_nlp"] = df["title"] + " " + df["abstract"]
        
        return df
    
    except Exception as e:
        logger.error(f"Error loading {csv_path}: {e}")
        return pd.DataFrame()


def generate_windows(start_year, end_year, window_years, step_months):
    """
    Generate a list of time windows for analysis.
    
    Args:
        start_year: Starting year
        end_year: Ending year (exclusive)
        window_years: Window size in years
        step_months: Step size in months (3 for quarterly)
    
    Returns:
        List of dictionaries with window information
    """
    windows = []
    window_id = 0
    
    # Start at Q1 of start_year
    current_start = pd.Timestamp(f'{start_year}-01-01')
    end_date = pd.Timestamp(f'{end_year}-01-01')
    
    while True:
        window_end = current_start + pd.DateOffset(years=window_years)
        
        # Stop if window would extend beyond end_date
        if window_end > end_date:
            break
        
        # Create window info
        window_info = {
            'id': window_id,
            'start': current_start,
            'end': window_end,
            'start_str': current_start.strftime('%Y-%m-%d'),
            'end_str': window_end.strftime('%Y-%m-%d'),
            'label': f"{current_start.year}Q{current_start.quarter}-{window_end.year}Q{window_end.quarter}"
        }
        
        windows.append(window_info)
        window_id += 1
        
        # Move to next window
        current_start += pd.DateOffset(months=step_months)
    
    logger.info(f"Generated {len(windows)} windows from {start_year} to {end_year}")
    return windows


def create_or_load_embeddings(df, embedding_model_name="all-MiniLM-L6-v2", force_recompute=False):
    """
    Create embeddings for all documents or load from cache.
    
    Args:
        df: DataFrame with documents
        embedding_model_name: Name of the sentence transformer model
        force_recompute: If True, recompute even if cache exists
    
    Returns:
        numpy array of embeddings
    """
    # Create a hash of the data to detect changes
    data_hash = hash(tuple(df['id'].tolist()))
    cache_file = EMBEDDINGS_DIR / f"embeddings_{embedding_model_name.replace('/', '_')}_{data_hash}.npy"
    
    if cache_file.exists() and not force_recompute:
        logger.info(f"Loading cached embeddings from {cache_file}")
        return np.load(cache_file)
    
    logger.info(f"Computing embeddings for {len(df)} documents...")
    logger.info(f"This may take 15-30 minutes for ~30k documents")
    
    # Load the embedding model
    embedding_model = SentenceTransformer(embedding_model_name)
    
    # Get texts
    texts = df["text_for_nlp"].tolist()
    
    # Compute embeddings with progress bar
    embeddings = embedding_model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        convert_to_numpy=True
    )
    
    # Cache the embeddings
    logger.info(f"Caching embeddings to {cache_file}")
    np.save(cache_file, embeddings)
    
    return embeddings


def create_or_load_global_umap(embeddings, force_recompute=False):
    """
    Create global UMAP reduction for all documents or load from cache.
    
    Args:
        embeddings: numpy array of embeddings
        force_recompute: If True, recompute even if cache exists
    
    Returns:
        tuple of (umap_model, reduced_embeddings)
    """
    # Create a hash to identify this UMAP
    data_hash = hash(embeddings.tobytes())
    cache_file = UMAP_DIR / f"global_umap_{data_hash}.npy"
    
    if cache_file.exists() and not force_recompute:
        logger.info(f"Loading cached UMAP reduction from {cache_file}")
        reduced_embeddings = np.load(cache_file)
        # Note: We don't save/load the UMAP model itself, just the reduced embeddings
        # This is fine since we only need to transform the same data we fitted on
        return None, reduced_embeddings
    
    logger.info(f"Fitting global UMAP on {len(embeddings)} documents...")
    logger.info("This may take 10-20 minutes")
    
    # Create UMAP model
    umap_model = UMAP(
        n_neighbors=30,
        n_components=5,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
        low_memory=False,
        verbose=True
    )
    
    # Fit and transform
    reduced_embeddings = umap_model.fit_transform(embeddings)
    
    # Cache the reduced embeddings
    logger.info(f"Caching UMAP reduction to {cache_file}")
    np.save(cache_file, reduced_embeddings)
    
    logger.info(f"Global UMAP complete. Shape: {reduced_embeddings.shape}")
    
    return umap_model, reduced_embeddings


def filter_dataframe_by_window(df, window_info):
    """
    Filter dataframe to only include papers in the specified window.
    
    Args:
        df: Full dataframe
        window_info: Dictionary with window start/end dates
    
    Returns:
        Filtered dataframe and boolean mask
    """
    mask = (df['published_date'] >= window_info['start']) & \
           (df['published_date'] < window_info['end'])
    
    filtered_df = df[mask].copy()
    
    return filtered_df, mask


def build_bertopic_model_for_window(
    min_topic_size=20,
    n_gram_range=(1, 3),
    embedding_model=None
):
    """
    Build a BERTopic model for a single window.
    Note: This does NOT include UMAP since we use pre-computed global UMAP.
    
    Args:
        min_topic_size: Minimum cluster size
        n_gram_range: N-gram range for vectorizer
        embedding_model: Sentence transformer model for representation
    
    Returns:
        Tuple of (vectorizer_model, hdbscan_model, representation_model, embedding_model)
    """
    # Set up the vectorizer with n-grams
    vectorizer_model = CountVectorizer(
        stop_words=list(STOPWORDS),
        ngram_range=n_gram_range,
    )

    # Load embedding model if not provided
    if embedding_model is None:  
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # HDBSCAN for window-specific clustering
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_topic_size,
        min_samples=10,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
        algorithm="best"
    )
    
    # Create custom representation model
    representation_model = KeyBERTInspired()
    
    return vectorizer_model, hdbscan_model, representation_model, embedding_model


def run_topic_modeling_on_window(
    window_df,
    window_umap_embeddings,  # Pre-computed UMAP embeddings for this window
    window_info,
    min_topic_size=20,
    embedding_model=None
):
    """
    Run topic modeling on a single window using pre-computed UMAP embeddings.
    
    Args:
        window_df: DataFrame with papers in this window
        window_umap_embeddings: Pre-computed UMAP embeddings for this window
        window_info: Dictionary with window metadata
        min_topic_size: Minimum size of topics
        embedding_model: Sentence transformer for representation
    
    Returns:
        Dictionary with model and results
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing Window {window_info['id']}: {window_info['label']}")
    logger.info(f"Papers in window: {len(window_df)}")
    logger.info(f"{'='*60}")
    
    # Build the model components
    vectorizer_model, hdbscan_model, representation_model, embedding_model = \
        build_bertopic_model_for_window(min_topic_size=min_topic_size, embedding_model=embedding_model)
    
    # Create BERTopic model WITHOUT UMAP (we already have UMAP embeddings)
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=None,  # Critical: No UMAP! We use pre-computed
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        calculate_probabilities=False,
        verbose=True
    )
    
    # Prepare documents
    docs = window_df["text_for_nlp"].tolist()
    
    # Fit the model using pre-computed UMAP embeddings
    logger.info("Fitting BERTopic model with pre-computed UMAP embeddings...")
    topics, probs = topic_model.fit_transform(docs, window_umap_embeddings)
    
    # Convert topics to numpy array
    topics = np.array(topics)
    
    # Log topic statistics
    topic_info = topic_model.get_topic_info()
    num_topics = len(topic_info[topic_info["Topic"] != -1])
    logger.info(f"Found {num_topics} topics (excluding outliers)")
    
    # Compute outlier percentage
    outlier_pct = (topics == -1).sum() / len(topics) * 100
    logger.info(f"Outliers: {outlier_pct:.1f}%")
    
    # Topic size distribution
    if num_topics > 0:
        topic_sizes = topic_info[topic_info["Topic"] != -1]["Count"]
        logger.info(f"Topic size range: {topic_sizes.min()}-{topic_sizes.max()}, "
                   f"median: {topic_sizes.median():.0f}")
    
    return {
        'model': topic_model,
        'topics': topics,
        'probs': probs,
        'window_info': window_info,
        'window_df': window_df,
        'num_topics': num_topics,
        'outlier_pct': outlier_pct
    }


def save_window_results(result, save_full_model=False):
    """
    Save results for a single window.
    
    Args:
        result: Dictionary with window results
        save_full_model: If True, save the full BERTopic model (larger files)
    """
    window_info = result['window_info']
    window_id = window_info['id']
    window_label = window_info['label']
    
    logger.info(f"Saving results for window {window_id}: {window_label}")
    
    # Create subdirectory for this window
    window_dir = WINDOW_DIR / f"window_{window_id:03d}_{window_label}"
    window_dir.mkdir(exist_ok=True, parents=True)
    
    model = result['model']
    topics = result['topics']
    window_df = result['window_df']
    
    # 1. Save topic info
    topic_info = model.get_topic_info()
    topic_info.to_csv(window_dir / "topic_info.csv", index=False)
    
    # 2. Save topic keywords
    keywords = {}
    for topic_id in topic_info["Topic"]:
        if topic_id != -1:
            keywords[topic_id] = model.get_topic(topic_id)
    
    with open(window_dir / "topic_keywords.json", "w") as f:
        serializable_keywords = {}
        for topic_id, terms in keywords.items():
            serializable_keywords[int(topic_id)] = [
                [term, float(weight)] for term, weight in terms
            ]
        json.dump(serializable_keywords, f, indent=2)
    
    # 3. Save document-topic mappings
    doc_topics_dict = {
        "id": window_df["id"].tolist() if "id" in window_df.columns else range(len(window_df)),
        "title": window_df["title"].tolist(),
        "topic": topics.tolist(),
        "published_date": window_df["published_date"].dt.strftime("%Y-%m-%d").tolist()
    }
    
    if "primary_category" in window_df.columns:
        doc_topics_dict["primary_category"] = window_df["primary_category"].tolist()
    elif "categories" in window_df.columns:
        doc_topics_dict["primary_category"] = window_df["categories"].apply(
            lambda x: str(x).split(",")[0].strip() if pd.notna(x) else "unknown"
        ).tolist()
    
    doc_topics = pd.DataFrame(doc_topics_dict)
    doc_topics.to_csv(window_dir / "document_topics.csv", index=False)
    
    # 4. Save window metadata
    metadata = {
        "window_id": window_id,
        "window_label": window_label,
        "start_date": window_info['start_str'],
        "end_date": window_info['end_str'],
        "num_documents": len(window_df),
        "num_topics": result['num_topics'],
        "outlier_percentage": float(result['outlier_pct']),
        "date_range": {
            "min": window_df["published_date"].min().strftime("%Y-%m-%d"),
            "max": window_df["published_date"].max().strftime("%Y-%m-%d")
        }
    }
    
    with open(window_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    # 5. Optionally save full model
    if save_full_model:
        logger.info("Saving full BERTopic model...")
        model.save(str(window_dir / "bertopic_model"))
    
    logger.info(f"Results saved to {window_dir}")


def create_summary_report(all_results, output_file):
    """
    Create a summary report across all windows.
    
    Args:
        all_results: List of result dictionaries
        output_file: Path to save the summary
    """
    logger.info("Creating summary report...")
    
    summary_data = []
    
    for result in all_results:
        window_info = result['window_info']
        summary_data.append({
            'window_id': window_info['id'],
            'window_label': window_info['label'],
            'start_date': window_info['start_str'],
            'end_date': window_info['end_str'],
            'num_papers': len(result['window_df']),
            'num_topics': result['num_topics'],
            'outlier_pct': result['outlier_pct']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(output_file, index=False)
    
    logger.info(f"\nSummary Report:")
    logger.info(f"Total windows processed: {len(all_results)}")
    logger.info(f"Average topics per window: {summary_df['num_topics'].mean():.1f}")
    logger.info(f"Topic range: {summary_df['num_topics'].min()}-{summary_df['num_topics'].max()}")
    logger.info(f"Average papers per window: {summary_df['num_papers'].mean():.0f}")
    logger.info(f"Average outlier rate: {summary_df['outlier_pct'].mean():.1f}%")
    logger.info(f"Summary saved to {output_file}")
    
    return summary_df


def main():
    """Main execution function."""
    # Parse command line arguments
    args = parse_arguments()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = ConfigManager()
    args.custom_csv = config.get_path('cleaned_snapshot', section='static_inputs')
    
    # Load data from the custom CSV
    df = load_custom_csv(args.custom_csv)
    
    if df.empty:
        logger.error("No data available for analysis. Exiting.")
        return
    
    # Filter by specific categories if requested
    if args.categories:
        logger.info(f"Filtering for specific categories: {', '.join(args.categories)}")
        pattern = '|'.join(args.categories)
        df = df[df['categories'].str.contains(pattern, na=False)]
        logger.info(f"After filtering: {len(df)} papers")
    
    # Filter to date range
    start_date = pd.Timestamp(f'{args.start_year}-01-01')
    end_date = pd.Timestamp(f'{args.end_year}-01-01')
    df = df[(df['published_date'] >= start_date) & (df['published_date'] < end_date)]
    logger.info(f"Papers in date range {args.start_year}-{args.end_year}: {len(df)}")
    
    if df.empty:
        logger.error(f"No data found in date range. Exiting.")
        return
    
    # Generate windows
    windows = generate_windows(
        args.start_year, 
        args.end_year, 
        args.window_years, 
        args.step_months
    )
    
    # STEP 1: Create or load embeddings for ALL documents once
    logger.info("\n" + "="*60)
    logger.info("STEP 1: Creating embeddings for all documents")
    logger.info("="*60)
    
    all_embeddings = create_or_load_embeddings(
        df, 
        force_recompute=args.recompute_embeddings
    )
    
    # STEP 2: Create or load GLOBAL UMAP reduction
    logger.info("\n" + "="*60)
    logger.info("STEP 2: Creating global UMAP reduction")
    logger.info("="*60)
    
    umap_model, global_umap_embeddings = create_or_load_global_umap(
        all_embeddings,
        force_recompute=args.recompute_umap
    )
    
    # STEP 3: Process each window with pre-computed UMAP
    logger.info("\n" + "="*60)
    logger.info(f"STEP 3: Processing {len(windows)} windows with window-specific HDBSCAN")
    logger.info("="*60)
    
    all_results = []
    
    # Load embedding model once for all windows
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    for i, window_info in enumerate(windows):
        # Check if already processed
        window_dir = WINDOW_DIR / f"window_{window_info['id']:03d}_{window_info['label']}"
        if window_dir.exists():
            logger.info(f"Skipping window {window_info['id']} - already processed")
            # Load existing results for summary
            try:
                with open(window_dir / "metadata.json", "r") as f:
                    metadata = json.load(f)
                doc_topics = pd.read_csv(window_dir / "document_topics.csv")
                window_df, mask = filter_dataframe_by_window(df, window_info)
                all_results.append({
                    'window_info': window_info,
                    'window_df': window_df,
                    'num_topics': metadata['num_topics'],
                    'outlier_pct': metadata['outlier_percentage']
                })
            except:
                logger.warning(f"Could not load existing results for window {window_info['id']}, will reprocess")
            else:
                continue
        
        # Filter data for this window
        window_df, mask = filter_dataframe_by_window(df, window_info)
        
        if len(window_df) < args.min_topic_size * 2:
            logger.warning(f"Window {i} has too few papers ({len(window_df)}), skipping")
            continue
        
        # Get UMAP embeddings for this window
        window_umap_embeddings = global_umap_embeddings[mask]
        
        # Run topic modeling
        result = run_topic_modeling_on_window(
            window_df,
            window_umap_embeddings,
            window_info,
            min_topic_size=args.min_topic_size,
            embedding_model=embedding_model
        )
        
        # Save results
        save_window_results(result, save_full_model=False)
        
        all_results.append(result)
        
        # Clear memory
        if 'model' in result:
            del result['model']
        gc.collect()
    
    # STEP 4: Create summary report
    logger.info("\n" + "="*60)
    logger.info("STEP 4: Creating summary report")
    logger.info("="*60)
    
    summary_file = WINDOW_DIR / "windows_summary.csv"
    create_summary_report(all_results, summary_file)
    
    logger.info("\n" + "="*60)
    logger.info("Moving window analysis complete!")
    logger.info(f"Results saved to: {WINDOW_DIR}")
    logger.info("="*60)


if __name__ == "__main__":
    main()