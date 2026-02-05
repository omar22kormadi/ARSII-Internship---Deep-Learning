import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import ast
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_clean_data(file_path):
    """Load and clean the LIDC dataset"""
    df = pd.read_csv(file_path)
    
    # Remove rows where label is 0 (no nodules)
    df_nodules = df[df['label'] == 1].copy()
    
    # Clean numeric columns
    numeric_cols = ['malignancy', 'subtlety', 'internalStructure', 'calcification', 
                   'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
    
    for col in numeric_cols:
        if col in df_nodules.columns:
            df_nodules[col] = pd.to_numeric(df_nodules[col], errors='coerce')
    
    return df_nodules

def parse_coordinates(coord_string):
    """Parse coordinate string and return list of (x,y) tuples"""
    if pd.isna(coord_string) or coord_string == '':
        return []
    try:
        # Remove extra spaces and parse the coordinate string
        coords = ast.literal_eval(coord_string)
        return coords
    except:
        return []

def plot_data_overview(df):
    """Create overview plots of the dataset"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('LIDC-IDRI Dataset Overview', fontsize=16, fontweight='bold')
    
    # 1. Distribution of patients
    patient_counts = df['patient_id'].value_counts()
    axes[0, 0].bar(range(len(patient_counts)), patient_counts.values)
    axes[0, 0].set_title('Nodules per Patient')
    axes[0, 0].set_xlabel('Patient Index')
    axes[0, 0].set_ylabel('Number of Nodules')
    
    # 2. Distribution of malignancy ratings
    if 'malignancy' in df.columns:
        malignancy_counts = df['malignancy'].value_counts().sort_index()
        axes[0, 1].bar(malignancy_counts.index, malignancy_counts.values, color='coral')
        axes[0, 1].set_title('Malignancy Rating Distribution')
        axes[0, 1].set_xlabel('Malignancy Score (1-5)')
        axes[0, 1].set_ylabel('Count')
    
    # 3. Z-position distribution
    if 'imageZposition' in df.columns:
        z_positions = pd.to_numeric(df['imageZposition'], errors='coerce').dropna()
        axes[1, 0].hist(z_positions, bins=30, alpha=0.7, color='skyblue')
        axes[1, 0].set_title('Z-Position Distribution')
        axes[1, 0].set_xlabel('Z Position')
        axes[1, 0].set_ylabel('Frequency')
    
    # 4. Nodule characteristics heatmap
    char_cols = ['malignancy', 'subtlety', 'internalStructure', 'calcification', 
                 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
    available_cols = [col for col in char_cols if col in df.columns]
    
    if available_cols:
        corr_matrix = df[available_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, ax=axes[1, 1])
        axes[1, 1].set_title('Nodule Characteristics Correlation')
    
    plt.tight_layout()
    plt.show()

def plot_clinical_characteristics(df):
    """Plot clinical characteristics (malignancy, subtlety, margin, lobulation)"""
    clinical_cols = ['malignancy', 'subtlety', 'margin', 'lobulation']
    available_cols = [col for col in clinical_cols if col in df.columns and df[col].notna().sum() > 0]
    
    if not available_cols:
        print("No valid clinical characteristic columns found")
        return
    
    # Determine the number of subplots needed
    n_plots = len(available_cols)
    if n_plots <= 2:
        fig, axes = plt.subplots(1, n_plots, figsize=(7*n_plots, 6))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Handle single subplot case
    if n_plots == 1:
        axes = [axes]
    elif n_plots > 1:
        axes = axes.flatten() if hasattr(axes, 'flatten') else axes
    
    fig.suptitle('Clinical Nodule Characteristics', fontsize=16, fontweight='bold')
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for i, col in enumerate(available_cols):
        if i >= len(axes):  # Safety check
            break
            
        data = df[col].dropna()
        if len(data) > 0:
            counts = data.value_counts().sort_index()
            bars = axes[i].bar(counts.index, counts.values, alpha=0.8, color=colors[i % len(colors)])
            axes[i].set_title(f'{col.title()} Distribution', fontsize=12, fontweight='bold')
            axes[i].set_xlabel('Rating (1-5)', fontsize=10)
            axes[i].set_ylabel('Count', fontsize=10)
            axes[i].grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar, count in zip(bars, counts.values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.5, 
                           str(count), ha='center', va='bottom', fontweight='bold')
    
    # Hide empty subplots if using 2x2 grid
    if n_plots < 4 and len(axes) == 4:
        for i in range(n_plots, 4):
            axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def plot_morphological_characteristics(df):
    """Plot morphological characteristics (sphericity, spiculation, texture, calcification)"""
    morpho_cols = ['sphericity', 'spiculation', 'texture', 'calcification']
    available_cols = [col for col in morpho_cols if col in df.columns and df[col].notna().sum() > 0]
    
    if not available_cols:
        print("No valid morphological characteristic columns found")
        return
    
    # Determine the number of subplots needed
    n_plots = len(available_cols)
    if n_plots <= 2:
        fig, axes = plt.subplots(1, n_plots, figsize=(7*n_plots, 6))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Handle single subplot case
    if n_plots == 1:
        axes = [axes]
    elif n_plots > 1:
        axes = axes.flatten() if hasattr(axes, 'flatten') else axes
    
    fig.suptitle('Morphological Nodule Characteristics', fontsize=16, fontweight='bold')
    
    colors = ['#FFA07A', '#98D8C8', '#F7DC6F', '#BB8FCE']
    
    for i, col in enumerate(available_cols):
        if i >= len(axes):  # Safety check
            break
            
        data = df[col].dropna()
        if len(data) > 0:
            counts = data.value_counts().sort_index()
            bars = axes[i].bar(counts.index, counts.values, alpha=0.8, color=colors[i % len(colors)])
            axes[i].set_title(f'{col.title()} Distribution', fontsize=12, fontweight='bold')
            axes[i].set_xlabel('Rating (1-5)', fontsize=10)
            axes[i].set_ylabel('Count', fontsize=10)
            axes[i].grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar, count in zip(bars, counts.values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.5, 
                           str(count), ha='center', va='bottom', fontweight='bold')
    
    # Hide empty subplots if using 2x2 grid
    if n_plots < 4 and len(axes) == 4:
        for i in range(n_plots, 4):
            axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def plot_internal_structure_characteristics(df):
    """Plot internal structure characteristics"""
    internal_cols = ['internalStructure']
    available_cols = [col for col in internal_cols if col in df.columns and df[col].notna().sum() > 0]
    
    if not available_cols:
        print("No valid internal structure characteristic columns found")
        return
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    fig.suptitle('Internal Structure Characteristics', fontsize=16, fontweight='bold')
    
    col = 'internalStructure'
    data = df[col].dropna()
    if len(data) > 0:
        counts = data.value_counts().sort_index()
        bars = ax.bar(counts.index, counts.values, alpha=0.8, color='#E74C3C')
        ax.set_title(f'{col.replace("internalStructure", "Internal Structure")} Distribution', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Rating (1-4)', fontsize=10)
        ax.set_ylabel('Count', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts.values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5, 
                   str(count), ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def plot_nodule_coordinates(df, sample_size=10):
    """Plot nodule coordinates for visualization"""
    if 'edgeMap_points' not in df.columns:
        print("No coordinate data found")
        return
    
    # Sample some nodules for visualization
    sample_df = df.dropna(subset=['edgeMap_points']).head(sample_size)
    
    if len(sample_df) == 0:
        print("No valid coordinate data found")
        return
    
    # Determine grid size based on number of samples
    n_samples = min(len(sample_df), 10)
    if n_samples <= 5:
        n_rows, n_cols = 1, n_samples
        figsize = (4*n_samples, 4)
    else:
        n_rows, n_cols = 2, 5
        figsize = (20, 8)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    # Handle single subplot case
    if n_samples == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes if hasattr(axes, '__len__') else [axes]
    else:
        axes = axes.flatten()
    
    fig.suptitle('Sample Nodule Coordinates Visualization', fontsize=16, fontweight='bold')
    
    for i, (idx, row) in enumerate(sample_df.iterrows()):
        if i >= len(axes):  # Safety check
            break
            
        coords = parse_coordinates(row['edgeMap_points'])
        if coords:
            # Extract x and y coordinates
            x_coords = [coord[0] for coord in coords]
            y_coords = [coord[1] for coord in coords]
            
            # Create a simple plot showing the nodule boundary
            axes[i].scatter(x_coords, y_coords, s=20, alpha=0.7)
            axes[i].plot(x_coords + [x_coords[0]], y_coords + [y_coords[0]], 'r-', alpha=0.5)
            axes[i].set_aspect('equal')
            axes[i].set_title(f'Nodule {i+1}\nMalignancy: {row.get("malignancy", "N/A")}')
            axes[i].grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(len(sample_df), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def generate_summary_stats(df):
    """Generate summary statistics"""
    print("="*50)
    print("LIDC-IDRI DATASET SUMMARY")
    print("="*50)
    
    print(f"Total number of nodule annotations: {len(df)}")
    print(f"Number of unique patients: {df['patient_id'].nunique()}")
    print(f"Number of unique images: {df['image_path'].nunique()}")
    
    if 'malignancy' in df.columns:
        malignancy_dist = df['malignancy'].value_counts().sort_index()
        print(f"\nMalignancy distribution:")
        for score, count in malignancy_dist.items():
            if pd.notna(score):
                print(f"  Score {int(score)}: {count} nodules")
    
    # Characteristic columns summary
    char_cols = ['subtlety', 'internalStructure', 'calcification', 
                 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
    available_cols = [col for col in char_cols if col in df.columns]
    
    if available_cols:
        print(f"\nAvailable nodule characteristics: {', '.join(available_cols)}")
        print("\nCharacteristic statistics:")
        for col in available_cols:
            if df[col].notna().sum() > 0:
                mean_val = df[col].mean()
                std_val = df[col].std()
                print(f"  {col}: μ={mean_val:.2f}, σ={std_val:.2f}")

def main():
    """Main function to run all visualizations"""
    # Load your data (replace 'your_file.csv' with your actual file path)
    file_path = 'LIDC_PNG_LABELED/lidc_labeled_extended.csv'  # Change this to your CSV file path
    
    try:
        df = load_and_clean_data(file_path)
        
        if len(df) == 0:
            print("No nodule data found in the dataset")
            return
        
        # Generate summary statistics
        generate_summary_stats(df)
        
        # Create visualizations
        plot_data_overview(df)
        plot_clinical_characteristics(df)
        plot_morphological_characteristics(df)
        plot_internal_structure_characteristics(df)
        plot_nodule_coordinates(df)
        
        print("\nVisualization complete! Check the plots above.")
        
    except FileNotFoundError:
        print(f"File {file_path} not found. Please check the file path.")
    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()