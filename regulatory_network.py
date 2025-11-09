#!/usr/bin/env python3
"""
Gene Regulatory Network Inference Pipeline
Integrates RNA-seq and ATAC-seq data to build regulatory networks.
"""

import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
import networkx as nx
import os

# Create results directory
os.makedirs('results', exist_ok=True)

def load_multiome_data():
    """Load RNA and ATAC data."""
    print("Loading multiome data...")
    
    rna_data = pd.read_csv('data/test_rna_data.csv', index_col=0)
    atac_data = pd.read_csv('data/test_atac_data.csv', index_col=0)
    gene_annot = pd.read_csv('data/gene_annotations.csv', index_col=0)
    peak_annot = pd.read_csv('data/peak_annotations.csv', index_col=0)
    
    print(f"RNA: {rna_data.shape[0]} genes × {rna_data.shape[1]} cells")
    print(f"ATAC: {atac_data.shape[0]} peaks × {atac_data.shape[1]} cells")
    
    return rna_data, atac_data, gene_annot, peak_annot

def identify_transcription_factors(gene_names):
    """Identify transcription factors based on gene names."""
    print("\nIdentifying transcription factors...")
    
    # Known TF families
    tf_families = ['HOX', 'FOX', 'SOX', 'PAX', 'TBX', 'GATA', 'MYC', 
                   'JUN', 'FOS', 'STAT', 'NF', 'IRF', 'ETS', 'ZNF']
    
    tfs = []
    for gene in gene_names:
        for family in tf_families:
            if family in gene.upper():
                tfs.append(gene)
                break
    
    print(f"Identified {len(tfs)} transcription factors")
    return tfs

def link_peaks_to_genes(gene_annot, peak_annot, max_distance=100000):
    """Link ATAC peaks to genes based on genomic proximity."""
    print(f"\nLinking peaks to genes (max distance: {max_distance/1000}kb)...")
    
    peak_gene_links = []
    
    for peak_idx, peak_row in peak_annot.iterrows():
        peak_chr = peak_row['chr']
        peak_pos = (peak_row['start'] + peak_row['end']) / 2
        
        for gene_idx, gene_row in gene_annot.iterrows():
            if gene_row['chr'] != peak_chr:
                continue
            
            gene_tss = gene_row['tss']
            distance = abs(peak_pos - gene_tss)
            
            if distance <= max_distance:
                peak_gene_links.append({
                    'peak': peak_idx,
                    'gene': gene_idx,
                    'distance': distance
                })
    
    links_df = pd.DataFrame(peak_gene_links)
    print(f"Found {len(links_df)} peak-gene links")
    
    return links_df


def compute_best_tf_map(rna_data: pd.DataFrame, tfs: Iterable[str]) -> Dict[str, Tuple[str, float]]:
    """For each gene, identify the TF whose expression best correlates with it."""

    valid_tfs = [tf for tf in tfs if tf in rna_data.index]
    tf_gene_map = {}

    for gene in rna_data.index:
        best_tf = None
        best_corr = -np.inf
        gene_values = rna_data.loc[gene].values

        for tf in valid_tfs:
            if tf == gene:
                continue
            tf_values = rna_data.loc[tf].values
            corr, _ = pearsonr(tf_values, gene_values)
            if np.isnan(corr):
                continue
            if corr > best_corr:
                best_corr = corr
                best_tf = tf

        tf_gene_map[gene] = (best_tf, best_corr)

    return tf_gene_map

def compute_correlations(rna_data, atac_data, peak_gene_links):
    """Compute correlations between peak accessibility and gene expression."""
    print("\nComputing peak-gene correlations...")
    
    correlations = []
    
    for _, link in peak_gene_links.iterrows():
        peak = link['peak']
        gene = link['gene']
        
        if peak in atac_data.index and gene in rna_data.index:
            peak_values = atac_data.loc[peak].values
            gene_values = rna_data.loc[gene].values
            
            if len(peak_values) > 2 and len(gene_values) > 2:
                corr, pval = pearsonr(peak_values, gene_values)
                
                correlations.append({
                    'peak': peak,
                    'gene': gene,
                    'correlation': corr,
                    'pvalue': pval,
                    'distance': link['distance']
                })
    
    corr_df = pd.DataFrame(correlations)
    
    # Filter significant correlations
    sig_corr = corr_df[corr_df['pvalue'] < 0.05]
    print(f"Found {len(sig_corr)} significant correlations (p<0.05)")
    
    return sig_corr

def build_regulatory_network(correlations, tfs, rna_data, min_correlation=0.3, min_tf_corr=0.25):
    """Build gene regulatory network from TFs to target genes."""
    print(f"\nBuilding regulatory network (r >= {min_correlation})...")
    
    tf_gene_map = compute_best_tf_map(rna_data, tfs)

    network_edges = []

    for _, row in correlations.iterrows():
        gene = row['gene']
        peak_corr = row['correlation']

        if abs(peak_corr) < min_correlation:
            continue

        best_tf, tf_corr = tf_gene_map.get(gene, (None, None))
        if not best_tf or tf_corr is None or tf_corr < min_tf_corr:
            continue

        weight = (abs(peak_corr) + tf_corr) / 2
        network_edges.append({
            'tf': best_tf,
            'target': gene,
            'weight': weight,
            'peak_correlation': peak_corr,
            'tf_correlation': tf_corr,
            'distance': row['distance']
        })

    network_df = pd.DataFrame(network_edges)

    if len(network_df) > 0:
        network_df = network_df.sort_values('weight', ascending=False)
        network_df = network_df.drop_duplicates(subset=['tf', 'target'], keep='first')

    print(f"Network: {len(network_df)} TF-target relationships")

    return network_df

def visualize_network(network_df, top_n=50):
    """Visualize the regulatory network."""
    print("\nVisualizing network...")
    
    # Limit to top edges for clarity
    top_edges = network_df.nlargest(top_n, 'weight')
    
    # Create graph
    G = nx.DiGraph()
    
    for _, row in top_edges.iterrows():
        G.add_edge(row['tf'], row['target'], weight=row['weight'])
    
    # Compute layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Separate TFs and targets for coloring
    tfs = list(set(top_edges['tf']))
    targets = list(set(top_edges['target']))
    
    plt.figure(figsize=(14, 10))
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, nodelist=tfs, node_color='lightcoral', 
                          node_size=800, label='Transcription Factors', alpha=0.9)
    nx.draw_networkx_nodes(G, pos, nodelist=targets, node_color='lightblue', 
                          node_size=500, label='Target Genes', alpha=0.7)
    
    # Draw edges
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]
    nx.draw_networkx_edges(G, pos, width=[w*3 for w in weights], 
                          alpha=0.5, arrows=True, arrowsize=15, 
                          edge_color='gray', connectionstyle='arc3,rad=0.1')
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
    
    plt.title('Gene Regulatory Network\n(TFs → Target Genes)', fontsize=16)
    plt.legend(scatterpoints=1, loc='upper left')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('results/regulatory_network.png', dpi=300, bbox_inches='tight')
    print("Network plot saved to results/regulatory_network.png")
    plt.close()
    
    # Save network
    network_df.to_csv('results/tf_target_network.csv', index=False)
    print("Network saved to results/tf_target_network.csv")
    
    return G

def plot_top_regulators(network_df, top_n=10):
    """Plot top regulators by number of targets."""
    print("\nAnalyzing top regulators...")
    
    tf_counts = network_df['tf'].value_counts().head(top_n)
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(range(len(tf_counts)), tf_counts.values, color='steelblue', edgecolor='black')
    plt.yticks(range(len(tf_counts)), tf_counts.index)
    plt.xlabel('Number of Target Genes', fontsize=12)
    plt.ylabel('Transcription Factor', fontsize=12)
    plt.title(f'Top {top_n} Regulators by Target Count', fontsize=14)
    plt.gca().invert_yaxis()
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height()/2, 
                f'{int(width)}', ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('results/top_regulators.png', dpi=300, bbox_inches='tight')
    print("Top regulators plot saved to results/top_regulators.png")
    plt.close()

def predict_expression_from_accessibility(rna_data, atac_data, peak_gene_links):
    """Train ML model to predict gene expression from peak accessibility."""
    print("\nTraining ML model to predict expression from accessibility...")
    
    # Select a target gene with multiple linked peaks
    gene_peak_counts = peak_gene_links['gene'].value_counts()
    target_genes = gene_peak_counts[gene_peak_counts >= 2].index[:5]
    
    if len(target_genes) == 0:
        print("Not enough peak-gene links for ML prediction")
        return
    
    results = []
    
    for target_gene in target_genes:
        # Get linked peaks
        linked_peaks = peak_gene_links[peak_gene_links['gene'] == target_gene]['peak'].values
        linked_peaks = [p for p in linked_peaks if p in atac_data.index]
        
        if len(linked_peaks) < 2:
            continue
        
        # Prepare features and target
        X = atac_data.loc[linked_peaks].T.values
        y = rna_data.loc[target_gene].values
        
        # Train model
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_scaled, y, cv=3, 
                                    scoring='r2', n_jobs=-1)
        
        # Train on all data for predictions
        model.fit(X_scaled, y)
        predictions = model.predict(X_scaled)
        
        results.append({
            'gene': target_gene,
            'peaks': linked_peaks,
            'n_peaks': len(linked_peaks),
            'cv_r2_mean': cv_scores.mean(),
            'cv_r2_std': cv_scores.std(),
            'true_values': y,
            'predictions': predictions,
            'feature_importance': model.feature_importances_
        })
        
        print(f"{target_gene}: R² = {cv_scores.mean():.3f} ± {cv_scores.std():.3f} ({len(linked_peaks)} peaks)")
    
    # Visualize predictions
    if len(results) > 0:
        fig, axes = plt.subplots(1, min(3, len(results)), figsize=(15, 4))
        if len(results) == 1:
            axes = [axes]
        
        for i, result in enumerate(results[:3]):
            ax = axes[i]
            ax.scatter(result['true_values'], result['predictions'], 
                      alpha=0.6, edgecolors='black', s=80)
            
            # Add diagonal line
            min_val = min(result['true_values'].min(), result['predictions'].min())
            max_val = max(result['true_values'].max(), result['predictions'].max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
            
            ax.set_xlabel('Observed Expression', fontsize=11)
            ax.set_ylabel('Predicted Expression', fontsize=11)
            ax.set_title(f"{result['gene']}\nR² = {result['cv_r2_mean']:.3f}", fontsize=12)
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/ml_predictions.png', dpi=300, bbox_inches='tight')
        print("ML prediction plots saved to results/ml_predictions.png")
        plt.close()

        feature_rows = []
        for result in results:
            for peak, importance in zip(result['peaks'], result['feature_importance']):
                feature_rows.append({
                    'gene': result['gene'],
                    'peak': peak,
                    'importance': importance
                })

        if feature_rows:
            feat_df = pd.DataFrame(feature_rows)
            top_features = (
                feat_df.groupby('peak')['importance']
                .mean()
                .sort_values(ascending=False)
                .head(15)
            )

            plt.figure(figsize=(10, 5))
            bars = plt.barh(range(len(top_features)), top_features.values, color='darkorange')
            plt.yticks(range(len(top_features)), top_features.index, fontsize=8)
            plt.gca().invert_yaxis()
            plt.xlabel('Mean Feature Importance', fontsize=12)
            plt.title('Top Accessibility Peaks Predicting TF Targets', fontsize=14)
            for idx, bar in enumerate(bars):
                plt.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                         f"{top_features.values[idx]:.2f}", ha='left', va='center', fontsize=8)
            plt.tight_layout()
            plt.savefig('results/feature_importance.png', dpi=300, bbox_inches='tight')
            print("Feature importance plot saved to results/feature_importance.png")
            plt.close()

def main():
    """Main analysis pipeline."""
    print("=" * 60)
    print("Gene Regulatory Network Inference Pipeline")
    print("=" * 60)
    
    # Load data
    rna_data, atac_data, gene_annot, peak_annot = load_multiome_data()
    
    # Identify TFs
    tfs = identify_transcription_factors(rna_data.index)
    
    # Link peaks to genes
    peak_gene_links = link_peaks_to_genes(gene_annot, peak_annot)
    
    # Compute correlations
    correlations = compute_correlations(rna_data, atac_data, peak_gene_links)
    
    # Build network
    network = build_regulatory_network(correlations, tfs, rna_data)
    
    if len(network) > 0:
        # Visualize
        G = visualize_network(network, top_n=30)
        plot_top_regulators(network)

        summary = {
            'n_cells': int(rna_data.shape[1]),
            'n_genes': int(rna_data.shape[0]),
            'n_peaks': int(atac_data.shape[0]),
            'n_peak_gene_links': int(len(correlations)),
            'n_network_edges': int(len(network)),
            'top_regulators': network.groupby('tf').size().sort_values(ascending=False).head(10).to_dict(),
            'mean_tf_correlation': float(network['tf_correlation'].mean()) if len(network) else float('nan'),
            'mean_peak_correlation': float(network['peak_correlation'].abs().mean()) if len(network) else float('nan'),
        }
        Path('results').mkdir(exist_ok=True)
        Path('results/network_summary.json').write_text(json.dumps(summary, indent=2))
    
    # ML prediction
    predict_expression_from_accessibility(rna_data, atac_data, peak_gene_links)
    
    print("\n" + "=" * 60)
    print("Analysis complete! Check the results/ directory.")
    print("=" * 60)

if __name__ == "__main__":
    main()

