import os
import shutil
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split
from dataset import PatchMoNuSegDataset, get_train_augmentations, get_val_augmentations
import cv2

# ==========================
# CHEMINS ORIGINAUX
# ==========================
image_dir = 'data/training_data/tissue_images'
annotation_dir = 'data/training_data/annotations'
test_data_dir = 'data/test_data'

# ==========================
# CHEMINS DESTINATION
# ==========================
train_image_dir = 'data/train/tissue_images'
train_mask_dir  = 'data/train/mask'
val_image_dir   = 'data/val/tissue_images'
val_mask_dir    = 'data/val/mask'
test_image_dir  = 'data/test/tissue_images'
test_mask_dir   = 'data/test/mask'

# Création des dossiers si inexistants
for d in [train_image_dir, train_mask_dir, val_image_dir, val_mask_dir, test_image_dir, test_mask_dir]:
    os.makedirs(d, exist_ok=True)

# ==========================
# LISTE DES IMAGES
# ==========================
all_images = sorted([f for f in os.listdir(image_dir) if f.endswith('.tif')])
all_annotations = sorted([f for f in os.listdir(annotation_dir) if f.endswith('.xml')])

# Division train/val (80% train / 20% val)
train_imgs, val_imgs = train_test_split(all_images, test_size=0.2, random_state=42)

# ==========================
# FONCTION POUR CRÉER LES MASQUES
# ==========================
def xml_to_mask(xml_file, reference_img_path):
    img = Image.open(reference_img_path)
    mask = np.zeros((img.height, img.width), dtype=np.uint8)
    
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    for region in root.findall('.//Region'):
        points = []
        for vertex in region.findall('.//Vertex'):
            x = float(vertex.attrib['X'])
            y = float(vertex.attrib['Y'])
            points.append((x, y))
        pts = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask

# ==========================
# FONCTION POUR COPIER LES IMAGES ET GÉNÉRER LES MASQUES
# ==========================
def process_images(image_list, src_dir, dest_img_dir, dest_mask_dir, xml_dir=None):
    """
    xml_dir: si None, utilise src_dir pour trouver les XML
    """
    xml_dir = xml_dir or src_dir
    for img_name in image_list:
        src_img_path = os.path.join(src_dir, img_name)
        shutil.copy(src_img_path, os.path.join(dest_img_dir, img_name))
        
        xml_name = img_name.replace('.tif', '.xml')
        xml_path = os.path.join(xml_dir, xml_name)
        
        if os.path.exists(xml_path):
            mask = xml_to_mask(xml_path, src_img_path)
        else:
            img = Image.open(src_img_path)
            mask = np.zeros((img.height, img.width), dtype=np.uint8)
        
        Image.fromarray(mask).save(os.path.join(dest_mask_dir, img_name.replace('.tif', '.png')))

# ==========================
# TRAITEMENT TRAIN / VAL
# ==========================
process_images(train_imgs, image_dir, train_image_dir, train_mask_dir, xml_dir=annotation_dir)
process_images(val_imgs, image_dir, val_image_dir, val_mask_dir, xml_dir=annotation_dir)

# ==========================
# TRAITEMENT TEST
# ==========================
test_images = sorted([f for f in os.listdir(test_data_dir) if f.endswith('.tif')])
process_images(test_images, test_data_dir, test_image_dir, test_mask_dir, xml_dir=test_data_dir)

# ==========================
# CHEMINS DES IMAGES ET MASQUES
# ==========================
train_image_paths = [os.path.join(train_image_dir, f) for f in os.listdir(train_image_dir) if f.endswith('.tif')]
val_image_paths   = [os.path.join(val_image_dir, f) for f in os.listdir(val_image_dir) if f.endswith('.tif')]
test_image_paths  = [os.path.join(test_image_dir, f) for f in os.listdir(test_image_dir) if f.endswith('.tif')]

# ==========================
# CRÉATION DES DATASETS PATCH_MoNuSeg
# ==========================
train_dataset = PatchMoNuSegDataset(
    train_image_paths, train_mask_dir,
    patch_size=256, stride=128,
    augmentation=get_train_augmentations()
)

val_dataset = PatchMoNuSegDataset(
    val_image_paths, val_mask_dir,
    patch_size=256, stride=128,
    augmentation=get_val_augmentations()
)

test_dataset = PatchMoNuSegDataset(
    test_image_paths, test_mask_dir,
    patch_size=256, stride=128,
    augmentation=get_val_augmentations()
)

print("✅ Datasets Patch_MoNuSeg prêts à l'emploi !")
print(f"Train patches: {len(train_dataset)}, Val patches: {len(val_dataset)}, Test patches: {len(test_dataset)}")
