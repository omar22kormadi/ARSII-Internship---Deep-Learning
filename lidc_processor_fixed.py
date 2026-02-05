import os
import pydicom
import numpy as np
from PIL import Image
import pandas as pd
import xml.etree.ElementTree as ET
from collections import defaultdict
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
root_dir = r"LIDC-IDRI"
output_dir = r"LIDC_PNG_LABELED"
os.makedirs(output_dir, exist_ok=True)

# Windowing parameters
WINDOW_CENTER = -600
WINDOW_WIDTH = 1500
MIN_HU = -1000
MAX_HU = 400

def window_image(image, window_center, window_width):
    """Apply windowing to the image"""
    lower = window_center - (window_width / 2)
    upper = window_center + (window_width / 2)
    return np.clip(image, lower, upper)

def normalize_to_uint8(image):
    """Normalize image to uint8 range"""
    image = (image - MIN_HU) / (MAX_HU - MIN_HU)
    image = np.clip(image, 0, 1)
    return (image * 255).astype(np.uint8)

def extract_namespace(root_tag):
    """Extract namespace from XML root tag"""
    if '}' in root_tag:
        return {'ns': root_tag.split('}')[0].strip('{')}
    return {}

def parse_nodule_characteristics(char_elem, ns):
    """Parse nodule characteristics from XML"""
    characteristics = {}
    if char_elem is not None:
        for child in char_elem:
            tag = child.tag.split('}', 1)[-1] if '}' in child.tag else child.tag
            characteristics[tag] = child.text
    return characteristics

def parse_roi_data(roi_elem, ns):
    """Parse ROI data including edge map points"""
    roi_data = {}
    
    # Basic ROI information
    roi_data['imageZposition'] = roi_elem.findtext("ns:imageZposition", default=None, namespaces=ns) if ns else roi_elem.findtext("imageZposition", default=None)
    roi_data['imageSOP_UID'] = roi_elem.findtext("ns:imageSOP_UID", default=None, namespaces=ns) if ns else roi_elem.findtext("imageSOP_UID", default=None)
    roi_data['inclusion'] = roi_elem.findtext("ns:inclusion", default=None, namespaces=ns) if ns else roi_elem.findtext("inclusion", default=None)
    
    # Extract edge map points
    edge_points = []
    edge_maps = roi_elem.findall("ns:edgeMap", ns) if ns else roi_elem.findall("edgeMap")
    for edge in edge_maps:
        x = edge.findtext("ns:xCoord", default=None, namespaces=ns) if ns else edge.findtext("xCoord", default=None)
        y = edge.findtext("ns:yCoord", default=None, namespaces=ns) if ns else edge.findtext("yCoord", default=None)
        if x is not None and y is not None:
            edge_points.append(f"({x},{y})")
    
    roi_data['edgeMap_points'] = ";".join(edge_points)
    roi_data['num_edge_points'] = len(edge_points)
    
    return roi_data

def parse_xml_file(xml_path):
    """Parse a single XML file and extract all nodule information"""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        ns = extract_namespace(root.tag)
        
        nodules = []
        
        # Find all reading sessions
        reading_sessions = root.findall(".//ns:readingSession", ns) if ns else root.findall(".//readingSession")
        
        for session in reading_sessions:
            # Parse large nodules (unblindedReadNodule)
            large_nodules = session.findall(".//ns:unblindedReadNodule", ns) if ns else session.findall(".//unblindedReadNodule")
            
            for nodule in large_nodules:
                # Get nodule ID
                nodule_id = nodule.findtext("ns:noduleID", default=None, namespaces=ns) if ns else nodule.findtext("noduleID", default=None)
                
                # Get characteristics
                char_elem = nodule.find("ns:characteristics", ns) if ns else nodule.find("characteristics")
                characteristics = parse_nodule_characteristics(char_elem, ns)
                
                # Process each ROI (can be multiple slices per nodule)
                rois = nodule.findall("ns:roi", ns) if ns else nodule.findall("roi")
                for roi in rois:
                    nodule_data = characteristics.copy()
                    nodule_data['noduleID'] = nodule_id
                    nodule_data['nodule_type'] = 'large'  # >=3mm
                    
                    # Add ROI-specific data
                    roi_data = parse_roi_data(roi, ns)
                    nodule_data.update(roi_data)
                    
                    nodules.append(nodule_data)
            
            # Parse small nodules
            small_nodules = session.findall(".//ns:smallNodule", ns) if ns else session.findall(".//smallNodule")
            
            for nodule in small_nodules:
                # Get nodule ID
                nodule_id = nodule.findtext("ns:noduleID", default=None, namespaces=ns) if ns else nodule.findtext("noduleID", default=None)
                
                # Small nodules have limited characteristics
                nodule_data = {
                    'noduleID': nodule_id,
                    'nodule_type': 'small'  # <3mm
                }
                
                # Process each ROI
                rois = nodule.findall("ns:roi", ns) if ns else nodule.findall("roi")
                for roi in rois:
                    roi_nodule_data = nodule_data.copy()
                    roi_data = parse_roi_data(roi, ns)
                    roi_nodule_data.update(roi_data)
                    
                    nodules.append(roi_nodule_data)
            
            # Parse non-nodules (marked as non-nodules by radiologists)
            non_nodules = session.findall(".//ns:nonNodule", ns) if ns else session.findall(".//nonNodule")
            
            for non_nodule in non_nodules:
                nodule_id = non_nodule.findtext("ns:nonNoduleID", default=None, namespaces=ns) if ns else non_nodule.findtext("nonNoduleID", default=None)
                
                nodule_data = {
                    'noduleID': nodule_id,
                    'nodule_type': 'non_nodule'
                }
                
                # Process each ROI
                rois = non_nodule.findall("ns:roi", ns) if ns else non_nodule.findall("roi")
                for roi in rois:
                    roi_nodule_data = nodule_data.copy()
                    roi_data = parse_roi_data(roi, ns)
                    roi_nodule_data.update(roi_data)
                    
                    nodules.append(roi_nodule_data)
        
        logger.info(f"Parsed {len(nodules)} annotations from {xml_path}")
        return nodules
        
    except Exception as e:
        logger.error(f"Error parsing XML {xml_path}: {e}")
        return []

def collect_all_xml_files(patient_path):
    """Collect all XML files for a patient"""
    xml_files = []
    for root, dirs, files in os.walk(patient_path):
        for file in files:
            if file.lower().endswith('.xml'):
                xml_files.append(os.path.join(root, file))
    return xml_files

def process_patient_annotations(patient_path):
    """Process all XML files for a patient and combine annotations"""
    xml_files = collect_all_xml_files(patient_path)
    all_nodules = []
    
    for xml_file in xml_files:
        nodules = parse_xml_file(xml_file)
        all_nodules.extend(nodules)
    
    # Group by SOP UID
    sop_to_nodules = defaultdict(list)
    for nodule in all_nodules:
        sop_uid = nodule.get('imageSOP_UID')
        if sop_uid:
            sop_to_nodules[sop_uid].append(nodule)
    
    return sop_to_nodules

def get_all_possible_features(root_dir):
    """Scan all XML files to get all possible features"""
    features = set()
    
    # Add basic features we know exist
    basic_features = [
        'noduleID', 'nodule_type', 'imageZposition', 'imageSOP_UID', 'inclusion',
        'edgeMap_points', 'num_edge_points'
    ]
    features.update(basic_features)
    
    # Add characteristics features
    characteristic_features = [
        'subtlety', 'internalStructure', 'calcification', 'sphericity',
        'margin', 'lobulation', 'spiculation', 'texture', 'malignancy',
        'diameter_mm', 'surface_area_mm2', 'volume_mm3'
    ]
    features.update(characteristic_features)
    
    return features

def create_consensus_label(nodule_list):
    """Create consensus label from multiple radiologist annotations"""
    if not nodule_list:
        return 0, {}
    
    # If any annotation is a non_nodule, it's not a nodule
    non_nodule_count = sum(1 for n in nodule_list if n.get('nodule_type') == 'non_nodule')
    if non_nodule_count > 0:
        return 0, {'consensus_reason': 'marked_as_non_nodule'}
    
    # If we have any nodule annotations (large or small), it's a nodule
    nodule_count = sum(1 for n in nodule_list if n.get('nodule_type') in ['large', 'small'])
    if nodule_count > 0:
        return 1, {'consensus_reason': 'nodule_detected', 'num_annotations': nodule_count}
    
    return 0, {'consensus_reason': 'no_annotations'}

def aggregate_nodule_characteristics(nodule_list):
    """Aggregate characteristics from multiple annotations"""
    if not nodule_list:
        return {}
    
    # Filter out non-nodules for characteristic aggregation
    actual_nodules = [n for n in nodule_list if n.get('nodule_type') in ['large', 'small']]
    
    if not actual_nodules:
        return {}
    
    aggregated = {}
    
    # For numerical characteristics, take the mean
    numerical_chars = ['subtlety', 'internalStructure', 'calcification', 'sphericity',
                      'margin', 'lobulation', 'spiculation', 'texture', 'malignancy']
    
    for char in numerical_chars:
        values = []
        for nodule in actual_nodules:
            val = nodule.get(char)
            if val is not None:
                try:
                    values.append(float(val))
                except ValueError:
                    continue
        
        if values:
            aggregated[f'{char}_mean'] = np.mean(values)
            aggregated[f'{char}_std'] = np.std(values) if len(values) > 1 else 0
            aggregated[f'{char}_count'] = len(values)
    
    # For other characteristics, take the most common or first available
    for nodule in actual_nodules:
        for key, value in nodule.items():
            if key not in aggregated and value is not None:
                aggregated[key] = value
    
    return aggregated

def main():
    logger.info("Starting LIDC-IDRI processing...")
    
    # Get all possible features
    all_features = get_all_possible_features(root_dir)
    logger.info(f"Found {len(all_features)} possible features")
    
    data_records = []
    processed_patients = 0
    total_images = 0
    nodule_images = 0
    
    # Process each patient
    for patient_id in sorted(os.listdir(root_dir)):
        patient_path = os.path.join(root_dir, patient_id)
        if not os.path.isdir(patient_path):
            continue
        
        logger.info(f"Processing patient: {patient_id}")
        processed_patients += 1
        
        # Get all annotations for this patient
        sop_to_nodules = process_patient_annotations(patient_path)
        
        # Create output directory for patient
        output_patient_dir = os.path.join(output_dir, patient_id)
        os.makedirs(output_patient_dir, exist_ok=True)
        
        # Process all DICOM files
        patient_images = 0
        patient_nodules = 0
        
        for root, dirs, files in os.walk(patient_path):
            for file in files:
                if not file.lower().endswith('.dcm'):
                    continue
                
                dcm_path = os.path.join(root, file)
                
                try:
                    # Read DICOM
                    dicom = pydicom.dcmread(dcm_path)
                    
                    # Convert to HU if possible
                    img_array = dicom.pixel_array.astype(np.float32)
                    if hasattr(dicom, 'RescaleSlope') and hasattr(dicom, 'RescaleIntercept'):
                        img_array = img_array * dicom.RescaleSlope + dicom.RescaleIntercept
                    
                    # Apply windowing and normalization
                    img_array = window_image(img_array, WINDOW_CENTER, WINDOW_WIDTH)
                    img_array = normalize_to_uint8(img_array)
                    
                    # Save as PNG
                    png_filename = f"{os.path.splitext(file)[0]}.png"
                    png_path = os.path.join(output_patient_dir, png_filename)
                    Image.fromarray(img_array).save(png_path)
                    
                    # Get SOP UID
                    sop_uid = dicom.SOPInstanceUID
                    
                    # Check if this image has nodule annotations
                    nodule_annotations = sop_to_nodules.get(sop_uid, [])
                    
                    # Create consensus label
                    label, consensus_info = create_consensus_label(nodule_annotations)
                    
                    # Aggregate characteristics
                    aggregated_chars = aggregate_nodule_characteristics(nodule_annotations)
                    
                    # Create record
                    record = {
                        'patient_id': patient_id,
                        'image_path': png_path,
                        'png_filename': png_filename,
                        'label': label,
                        'sop_uid': sop_uid,
                        'num_annotations': len(nodule_annotations)
                    }
                    
                    # Add consensus info
                    record.update(consensus_info)
                    
                    # Add aggregated characteristics
                    record.update(aggregated_chars)
                    
                    # Add all possible features (with None for missing)
                    for feature in all_features:
                        if feature not in record:
                            record[feature] = None
                    
                    data_records.append(record)
                    
                    total_images += 1
                    patient_images += 1
                    
                    if label == 1:
                        nodule_images += 1
                        patient_nodules += 1
                
                except Exception as e:
                    logger.error(f"Error processing {dcm_path}: {e}")
                    continue
        
        logger.info(f"Patient {patient_id}: {patient_images} images, {patient_nodules} with nodules")
    
    # Create DataFrame and save
    logger.info("Creating final CSV...")
    
    # Define column order
    base_columns = ['patient_id', 'image_path', 'png_filename', 'label', 'sop_uid', 
                   'num_annotations', 'consensus_reason', 'nodule_type']
    
    # Add characteristic columns
    char_columns = [col for col in data_records[0].keys() if col not in base_columns]
    all_columns = base_columns + sorted(char_columns)
    
    df = pd.DataFrame(data_records)
    df = df.reindex(columns=all_columns)
    
    # Save CSV
    csv_path = os.path.join(output_dir, "lidc_labeled_complete.csv")
    df.to_csv(csv_path, index=False)
    
    # Print summary statistics
    logger.info("="*50)
    logger.info("PROCESSING COMPLETE")
    logger.info("="*50)
    logger.info(f"Processed patients: {processed_patients}")
    logger.info(f"Total images: {total_images}")
    logger.info(f"Images with nodules: {nodule_images}")
    logger.info(f"Images without nodules: {total_images - nodule_images}")
    logger.info(f"Nodule percentage: {(nodule_images/total_images)*100:.2f}%")
    logger.info(f"CSV saved at: {csv_path}")
    
    # Show label distribution
    print("\nLabel Distribution:")
    print(df['label'].value_counts().sort_index())
    
    # Show nodule type distribution
    print("\nNodule Type Distribution:")
    print(df[df['label']==1]['nodule_type'].value_counts())
    
    print(f"\nFirst few rows of the dataset:")
    print(df.head())

if __name__ == "__main__":
    main()