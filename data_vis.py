import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Polygon
import ast
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_clean_data(file_path):
    """Load and clean the dataset"""
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    
    # Basic info about the dataset
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values per column:")
    print(df.isnull().sum())
    
    return df

def basic_statistics(df):
    """Display basic statistics about the dataset"""
    print("\n" + "="*50)
    print("BASIC DATASET STATISTICS")
    print("="*50)
    
    # Label distribution
    print(f"Total images: {len(df)}")
    print(f"Positive cases (nodules): {df['label'].sum()}")
    print(f"Negative cases (no nodules): {len(df) - df['label'].sum()}")
    print(f"Positive rate: {df['label'].mean():.2%}")
    
    # Unique patients
    print(f"Unique patients: {df['patient_id'].nunique()}")
    
    # Images per patient
    images_per_patient = df['patient_id'].value_counts()
    print(f"Average images per patient: {images_per_patient.mean():.1f}")
    print(f"Min images per patient: {images_per_patient.min()}")
    print(f"Max images per patient: {images_per_patient.max()}")

def create_visualizations(df):
    """Create comprehensive visualizations"""
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 24))
    
    # 1. Label Distribution
    plt.subplot(4, 3, 1)
    label_counts = df['label'].value_counts()
    colors = ['lightcoral', 'lightblue']
    plt.pie(label_counts.values, labels=['No Nodule (0)', 'Nodule (1)'], 
            autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('Distribution of Labels\n(Nodule vs No Nodule)', fontsize=12, fontweight='bold')
    
    # 2. Images per Patient
    plt.subplot(4, 3, 2)
    images_per_patient = df['patient_id'].value_counts()
    plt.hist(images_per_patient.values, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Number of Images')
    plt.ylabel('Number of Patients')
    plt.title('Distribution of Images per Patient', fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # 3. Nodule Features Distribution (only for positive cases)
    nodule_df = df[df['label'] == 1].copy()
    
    # Malignancy distribution
    plt.subplot(4, 3, 3)
    if 'malignancy' in nodule_df.columns and not nodule_df['malignancy'].isna().all():
        malignancy_counts = nodule_df['malignancy'].value_counts().sort_index()
        plt.bar(malignancy_counts.index, malignancy_counts.values, color='lightgreen', alpha=0.7)
        plt.xlabel('Malignancy Score')
        plt.ylabel('Count')
        plt.title('Malignancy Score Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 4. Calcification distribution
    plt.subplot(4, 3, 4)
    if 'calcification' in nodule_df.columns and not nodule_df['calcification'].isna().all():
        calc_counts = nodule_df['calcification'].value_counts().sort_index()
        plt.bar(calc_counts.index, calc_counts.values, color='orange', alpha=0.7)
        plt.xlabel('Calcification Score')
        plt.ylabel('Count')
        plt.title('Calcification Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 5. Subtlety distribution
    plt.subplot(4, 3, 5)
    if 'subtlety' in nodule_df.columns and not nodule_df['subtlety'].isna().all():
        subtlety_counts = nodule_df['subtlety'].value_counts().sort_index()
        plt.bar(subtlety_counts.index, subtlety_counts.values, color='purple', alpha=0.7)
        plt.xlabel('Subtlety Score')
        plt.ylabel('Count')
        plt.title('Subtlety Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 6. Sphericity distribution
    plt.subplot(4, 3, 6)
    if 'sphericity' in nodule_df.columns and not nodule_df['sphericity'].isna().all():
        sphericity_counts = nodule_df['sphericity'].value_counts().sort_index()
        plt.bar(sphericity_counts.index, sphericity_counts.values, color='red', alpha=0.7)
        plt.xlabel('Sphericity Score')
        plt.ylabel('Count')
        plt.title('Sphericity Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 7. Margin distribution
    plt.subplot(4, 3, 7)
    if 'margin' in nodule_df.columns and not nodule_df['margin'].isna().all():
        margin_counts = nodule_df['margin'].value_counts().sort_index()
        plt.bar(margin_counts.index, margin_counts.values, color='brown', alpha=0.7)
        plt.xlabel('Margin Score')
        plt.ylabel('Count')
        plt.title('Margin Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 8. Lobulation distribution
    plt.subplot(4, 3, 8)
    if 'lobulation' in nodule_df.columns and not nodule_df['lobulation'].isna().all():
        lobulation_counts = nodule_df['lobulation'].value_counts().sort_index()
        plt.bar(lobulation_counts.index, lobulation_counts.values, color='pink', alpha=0.7)
        plt.xlabel('Lobulation Score')
        plt.ylabel('Count')
        plt.title('Lobulation Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 9. Spiculation distribution
    plt.subplot(4, 3, 9)
    if 'spiculation' in nodule_df.columns and not nodule_df['spiculation'].isna().all():
        spiculation_counts = nodule_df['spiculation'].value_counts().sort_index()
        plt.bar(spiculation_counts.index, spiculation_counts.values, color='cyan', alpha=0.7)
        plt.xlabel('Spiculation Score')
        plt.ylabel('Count')
        plt.title('Spiculation Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 10. Texture distribution
    plt.subplot(4, 3, 10)
    if 'texture' in nodule_df.columns and not nodule_df['texture'].isna().all():
        texture_counts = nodule_df['texture'].value_counts().sort_index()
        plt.bar(texture_counts.index, texture_counts.values, color='yellow', alpha=0.7)
        plt.xlabel('Texture Score')
        plt.ylabel('Count')
        plt.title('Texture Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 11. Internal Structure distribution
    plt.subplot(4, 3, 11)
    if 'internalStructure' in nodule_df.columns and not nodule_df['internalStructure'].isna().all():
        internal_counts = nodule_df['internalStructure'].value_counts().sort_index()
        plt.bar(internal_counts.index, internal_counts.values, color='magenta', alpha=0.7)
        plt.xlabel('Internal Structure Score')
        plt.ylabel('Count')
        plt.title('Internal Structure Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 12. Z-position distribution
    plt.subplot(4, 3, 12)
    if 'imageZposition' in nodule_df.columns and not nodule_df['imageZposition'].isna().all():
        plt.hist(nodule_df['imageZposition'].dropna(), bins=30, alpha=0.7, color='teal', edgecolor='black')
        plt.xlabel('Z Position')
        plt.ylabel('Count')
        plt.title('Z Position Distribution', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dataset_overview.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_correlation_heatmap(df):
    """Create correlation heatmap for numerical features"""
    print("\n" + "="*50)
    print("CORRELATION ANALYSIS")
    print("="*50)
    
    # Select numerical columns for nodule cases
    nodule_df = df[df['label'] == 1].copy()
    numerical_cols = ['calcification', 'malignancy', 'margin', 'lobulation', 
                     'sphericity', 'spiculation', 'subtlety', 'texture', 
                     'internalStructure', 'imageZposition']
    
    # Filter columns that exist and have data
    available_cols = [col for col in numerical_cols if col in nodule_df.columns 
                     and not nodule_df[col].isna().all()]
    
    if len(available_cols) > 1:
        correlation_data = nodule_df[available_cols].corr()
        
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(correlation_data, dtype=bool))
        sns.heatmap(correlation_data, mask=mask, annot=True, cmap='coolwarm', 
                   center=0, square=True, fmt='.2f', cbar_kws={"shrink": .8})
        plt.title('Correlation Matrix of Nodule Features', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print strongest correlations
        print("Strongest positive correlations:")
        corr_pairs = []
        for i in range(len(correlation_data.columns)):
            for j in range(i+1, len(correlation_data.columns)):
                corr_pairs.append((
                    correlation_data.columns[i], 
                    correlation_data.columns[j], 
                    correlation_data.iloc[i, j]
                ))
        
        corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        for feat1, feat2, corr in corr_pairs[:5]:
            print(f"  {feat1} - {feat2}: {corr:.3f}")

def analyze_edge_maps(df):
    """Analyze edge map data"""
    print("\n" + "="*50)
    print("EDGE MAP ANALYSIS")
    print("="*50)
    
    nodule_df = df[df['label'] == 1].copy()
    
    if 'edgeMap_points' in nodule_df.columns:
        # Count number of edge points per nodule
        edge_point_counts = []
        
        for idx, points_str in nodule_df['edgeMap_points'].items():
            if pd.notna(points_str) and points_str.strip():
                try:
                    # Count semicolon-separated points
                    point_count = len(points_str.split(';'))
                    edge_point_counts.append(point_count)
                except:
                    continue
        
        if edge_point_counts:
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.hist(edge_point_counts, bins=20, alpha=0.7, color='lightblue', edgecolor='black')
            plt.xlabel('Number of Edge Points')
            plt.ylabel('Frequency')
            plt.title('Distribution of Edge Points per Nodule', fontweight='bold')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 2, 2)
            plt.boxplot(edge_point_counts)
            plt.ylabel('Number of Edge Points')
            plt.title('Edge Points Distribution (Box Plot)', fontweight='bold')
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('edge_map_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"Average edge points per nodule: {np.mean(edge_point_counts):.1f}")
            print(f"Median edge points per nodule: {np.median(edge_point_counts):.1f}")
            print(f"Min edge points: {min(edge_point_counts)}")
            print(f"Max edge points: {max(edge_point_counts)}")

def patient_level_analysis(df):
    """Analyze data at patient level"""
    print("\n" + "="*50)
    print("PATIENT-LEVEL ANALYSIS")
    print("="*50)
    
    # Group by patient
    patient_stats = df.groupby('patient_id').agg({
        'label': ['count', 'sum', 'mean'],
        'imageZposition': ['min', 'max', 'count']
    }).round(3)
    
    patient_stats.columns = ['total_images', 'nodule_images', 'nodule_rate', 
                           'min_z', 'max_z', 'z_range']
    patient_stats['z_span'] = patient_stats['max_z'] - patient_stats['min_z']
    
    plt.figure(figsize=(15, 10))
    
    # 1. Nodule rate per patient
    plt.subplot(2, 3, 1)
    plt.hist(patient_stats['nodule_rate'], bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
    plt.xlabel('Nodule Rate per Patient')
    plt.ylabel('Number of Patients')
    plt.title('Distribution of Nodule Rates', fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # 2. Total images per patient
    plt.subplot(2, 3, 2)
    plt.hist(patient_stats['total_images'], bins=20, alpha=0.7, color='orange', edgecolor='black')
    plt.xlabel('Total Images per Patient')
    plt.ylabel('Number of Patients')
    plt.title('Images per Patient Distribution', fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # 3. Z-span per patient
    plt.subplot(2, 3, 3)
    z_spans = patient_stats['z_span'].dropna()
    if len(z_spans) > 0:
        plt.hist(z_spans, bins=20, alpha=0.7, color='purple', edgecolor='black')
        plt.xlabel('Z-axis Span per Patient')
        plt.ylabel('Number of Patients')
        plt.title('Z-axis Coverage Distribution', fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 4. Scatter: Total images vs Nodule images
    plt.subplot(2, 3, 4)
    plt.scatter(patient_stats['total_images'], patient_stats['nodule_images'], 
               alpha=0.6, color='red')
    plt.xlabel('Total Images')
    plt.ylabel('Nodule Images')
    plt.title('Total vs Nodule Images per Patient', fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # 5. Scatter: Z-span vs Total images
    plt.subplot(2, 3, 5)
    valid_data = patient_stats.dropna(subset=['z_span'])
    if len(valid_data) > 0:
        plt.scatter(valid_data['z_span'], valid_data['total_images'], 
                   alpha=0.6, color='blue')
        plt.xlabel('Z-axis Span')
        plt.ylabel('Total Images')
        plt.title('Z-span vs Total Images', fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # 6. Scatter: Z-span vs Nodule rate
    plt.subplot(2, 3, 6)
    if len(valid_data) > 0:
        plt.scatter(valid_data['z_span'], valid_data['nodule_rate'], 
                   alpha=0.6, color='green')
        plt.xlabel('Z-axis Span')
        plt.ylabel('Nodule Rate')
        plt.title('Z-span vs Nodule Rate', fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('patient_level_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("Patient-level summary:")
    print(patient_stats.describe())

def generate_summary_report(df):
    """Generate a comprehensive summary report"""
    print("\n" + "="*70)
    print("COMPREHENSIVE DATASET SUMMARY REPORT")
    print("="*70)
    
    # Basic statistics
    total_images = len(df)
    total_patients = df['patient_id'].nunique()
    positive_cases = df['label'].sum()
    negative_cases = total_images - positive_cases
    
    print(f"📊 DATASET OVERVIEW:")
    print(f"   • Total images: {total_images:,}")
    print(f"   • Total patients: {total_patients}")
    print(f"   • Positive cases (with nodules): {positive_cases:,} ({positive_cases/total_images:.1%})")
    print(f"   • Negative cases (no nodules): {negative_cases:,} ({negative_cases/total_images:.1%})")
    
    # Patient statistics
    images_per_patient = df['patient_id'].value_counts()
    print(f"\n👥 PATIENT STATISTICS:")
    print(f"   • Average images per patient: {images_per_patient.mean():.1f}")
    print(f"   • Median images per patient: {images_per_patient.median():.1f}")
    print(f"   • Range: {images_per_patient.min()} - {images_per_patient.max()} images")
    
    # Nodule characteristics (for positive cases only)
    if positive_cases > 0:
        nodule_df = df[df['label'] == 1]
        print(f"\n🔍 NODULE CHARACTERISTICS:")
        
        feature_cols = ['malignancy', 'calcification', 'subtlety', 'sphericity', 
                       'margin', 'lobulation', 'spiculation', 'texture', 'internalStructure']
        
        for col in feature_cols:
            if col in nodule_df.columns and not nodule_df[col].isna().all():
                values = nodule_df[col].dropna()
                if len(values) > 0:
                    print(f"   • {col.capitalize()}: Mean={values.mean():.2f}, "
                          f"Range={values.min()}-{values.max()}")
    
    # Data quality assessment
    print(f"\n🔍 DATA QUALITY:")
    missing_percentages = (df.isnull().sum() / len(df) * 100).round(1)
    high_missing = missing_percentages[missing_percentages > 50]
    
    if len(high_missing) > 0:
        print(f"   • Columns with >50% missing data: {len(high_missing)}")
        for col, pct in high_missing.items():
            print(f"     - {col}: {pct}% missing")
    else:
        print(f"   • No columns with >50% missing data")
    
    print(f"   • Complete cases (no missing values): {df.dropna().shape[0]:,} "
          f"({df.dropna().shape[0]/len(df):.1%})")

def main():
    """Main function to run all analyses"""
    print("🏥 MEDICAL DATASET VISUALIZATION TOOL")
    print("="*50)
    
    # Load your dataset - CHANGE THIS PATH TO YOUR CSV FILE
    file_path = "LIDC_PNG_LABELED/lidc_labeled_extended.csv"  # ← CHANGE THIS TO YOUR FILE PATH
    
    try:
        df = load_and_clean_data(file_path)
        
        # Run all analyses
        basic_statistics(df)
        create_visualizations(df)
        create_correlation_heatmap(df)
        analyze_edge_maps(df)
        patient_level_analysis(df)
        generate_summary_report(df)
        
        print("\n✅ Analysis complete! Check the generated PNG files:")
        print("   • dataset_overview.png")
        print("   • correlation_heatmap.png") 
        print("   • edge_map_analysis.png")
        print("   • patient_level_analysis.png")
        
    except FileNotFoundError:
        print(f"❌ Error: Could not find file '{file_path}'")
        print("Please update the file_path variable with the correct path to your CSV file.")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("Please check your data format and file path.")

if __name__ == "__main__":
    main()