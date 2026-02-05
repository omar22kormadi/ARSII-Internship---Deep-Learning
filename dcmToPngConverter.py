import os
import pydicom
import numpy as np
from PIL import Image
import pandas as pd
import xml.etree.ElementTree as ET

# Paths
root_dir = r"LIDC-IDRI"
output_dir = r"LIDC_PNG_LABELED"
os.makedirs(output_dir, exist_ok=True)

WINDOW_CENTER = -600
WINDOW_WIDTH = 1500
MIN_HU = -1000
MAX_HU = 400

def window_image(image, window_center, window_width):
    lower = window_center - (window_width / 2)
    upper = window_center + (window_width / 2)
    return np.clip(image, lower, upper)

def normalize_to_uint8(image):
    image = (image - MIN_HU) / (MAX_HU - MIN_HU)
    image = np.clip(image, 0, 1)
    return (image * 255).astype(np.uint8)

def collect_all_features():
    """Scan all XML files and return set of all characteristic and ROI tags found."""
    features = set()
    for patient_id in os.listdir(root_dir):
        patient_path = os.path.join(root_dir, patient_id)
        if not os.path.isdir(patient_path):
            continue
        for root_, _, files in os.walk(patient_path):
            for f in files:
                if f.lower().endswith(".xml"):
                    xml_path = os.path.join(root_, f)
                    try:
                        tree = ET.parse(xml_path)
                        root = tree.getroot()
                        ns = {'ns': root.tag.split('}')[0].strip('{')}
                        # Characteristics
                        for char_elem in root.findall(".//ns:characteristics", ns):
                            for child in char_elem:
                                tag = child.tag.split('}', 1)[-1]
                                features.add(tag)
                        # ROI details
                        for roi_elem in root.findall(".//ns:roi", ns):
                            for child in roi_elem:
                                tag = child.tag.split('}', 1)[-1]
                                features.add(tag)
                        # Also add noduleID and edgeMap_points manually
                        features.add("noduleID")
                        features.add("edgeMap_points")
                    except Exception as e:
                        print(f"Error parsing XML {xml_path}: {e}")
    return features

def parse_nodule_info(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    ns = {'ns': root.tag.split('}')[0].strip('{')}
    nodules = []
    for reading_session in root.findall(".//ns:readingSession", ns):
        for nodule in reading_session.findall(".//ns:unblindedReadNodule", ns):
            # Extract all characteristic tags
            char_elem = nodule.find("ns:characteristics", ns)
            char_data = {}
            if char_elem is not None:
                for child in char_elem:
                    tag = child.tag.split('}', 1)[-1]
                    char_data[tag] = child.text

            # noduleID
            nodule_id = nodule.findtext("ns:noduleID", default=None, namespaces=ns)

            # Process each ROI separately (multiple slices)
            for roi in nodule.findall("ns:roi", ns):
                nodule_data = char_data.copy()
                nodule_data['noduleID'] = nodule_id

                # ROI-specific fields
                nodule_data['imageZposition'] = roi.findtext("ns:imageZposition", default=None, namespaces=ns)
                nodule_data['imageSOP_UID'] = roi.findtext("ns:imageSOP_UID", default=None, namespaces=ns)
                nodule_data['inclusion'] = roi.findtext("ns:inclusion", default=None, namespaces=ns)

                # diameter_mm might be in ROI or characteristics
                diameter = roi.findtext("ns:diameter_mm", default=None, namespaces=ns)
                if diameter is None:
                    diameter = char_data.get('diameter_mm', None)
                nodule_data['diameter_mm'] = diameter

                # Collect edgeMap points as string (x,y); semi-colon separated
                edge_points = []
                for edge in roi.findall("ns:edgeMap", ns):
                    x = edge.findtext("ns:xCoord", default=None, namespaces=ns)
                    y = edge.findtext("ns:yCoord", default=None, namespaces=ns)
                    if x is not None and y is not None:
                        edge_points.append(f"({x},{y})")
                nodule_data['edgeMap_points'] = ";".join(edge_points)

                nodules.append(nodule_data)
    return nodules

# Collect all possible features dynamically
all_features = collect_all_features()
print(f"Features found: {sorted(all_features)}")

data_records = []

for patient_id in os.listdir(root_dir):
    patient_path = os.path.join(root_dir, patient_id)
    if not os.path.isdir(patient_path):
        continue

    # Find XML file
    xml_file = None
    for root_, _, files in os.walk(patient_path):
        for f in files:
            if f.lower().endswith(".xml"):
                xml_file = os.path.join(root_, f)
                break
        if xml_file:
            break

    nodules_info = parse_nodule_info(xml_file) if xml_file else []
    sop_to_info = {}
    for nodule in nodules_info:
        sop_uid = nodule.get("imageSOP_UID", None)
        if sop_uid:
            sop_to_info.setdefault(sop_uid, []).append(nodule)

    for root_, _, files in os.walk(patient_path):
        for f in files:
            if not f.lower().endswith(".dcm"):
                continue
            dcm_path = os.path.join(root_, f)
            try:
                dicom = pydicom.dcmread(dcm_path)
                img_array = dicom.pixel_array.astype(np.float32)
                if hasattr(dicom, 'RescaleSlope') and hasattr(dicom, 'RescaleIntercept'):
                    img_array = img_array * dicom.RescaleSlope + dicom.RescaleIntercept
                img_array = window_image(img_array, WINDOW_CENTER, WINDOW_WIDTH)
                img_array = normalize_to_uint8(img_array)

                output_patient_dir = os.path.join(output_dir, patient_id)
                os.makedirs(output_patient_dir, exist_ok=True)
                png_path = os.path.join(output_patient_dir, f"{os.path.splitext(f)[0]}.png")
                Image.fromarray(img_array).save(png_path)

                sop_uid = dicom.SOPInstanceUID
                if sop_uid in sop_to_info:
                    for nodule in sop_to_info[sop_uid]:
                        row = {
                            "patient_id": patient_id,
                            "image_path": png_path,
                            "label": 1,
                            "sop_uid": sop_uid
                        }
                        for feat in all_features:
                            row[feat] = nodule.get(feat, None)
                        data_records.append(row)
                else:
                    row = {
                        "patient_id": patient_id,
                        "image_path": png_path,
                        "label": 0,
                        "sop_uid": sop_uid
                    }
                    for feat in all_features:
                        row[feat] = None
                    data_records.append(row)

            except Exception as e:
                print(f"Error reading {dcm_path}: {e}")

# Save CSV
columns = ["patient_id", "image_path", "label", "sop_uid"] + sorted(all_features)
df = pd.DataFrame(data_records, columns=columns)
csv_path = os.path.join(output_dir, "lidc_labeled_extended.csv")
df.to_csv(csv_path, index=False)

print(f"Done. Extended CSV saved at {csv_path}")