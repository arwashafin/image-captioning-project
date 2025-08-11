import json
import os
import random
import shutil

# Paths
coco_ann_path = r'.\resources\COCO\annotations\captions_val2017.json'  # Update if different
coco_img_dir = r'.\resources\COCO\val2017'
subset_img_dir = r'.\data\coco_subset_images'

os.makedirs(subset_img_dir, exist_ok=True)

# Load annotations
with open(coco_ann_path, 'r') as f:
    coco_data = json.load(f)

# Get all image IDs
image_id_to_info = {img['id']: img for img in coco_data['images']}
image_id_to_captions = {}

for ann in coco_data['annotations']:
    image_id_to_captions.setdefault(ann['image_id'], []).append(ann['caption'])

# Pick random 100 image IDs
subset_size = 100
subset_ids = random.sample(list(image_id_to_info.keys()), subset_size)

# Copy images to subset folder and save captions
captions_data = {}

for img_id in subset_ids:
    img_info = image_id_to_info[img_id]
    filename = img_info['file_name']
    src_path = os.path.join(coco_img_dir, filename)
    dst_path = os.path.join(subset_img_dir, filename)

    if os.path.exists(src_path):
        shutil.copy(src_path, dst_path)
        captions_data[filename] = image_id_to_captions[img_id]

output_dir = r'.\data'
os.makedirs(output_dir, exist_ok=True)
output_file = os.path.join(output_dir, 'coco_subset_captions.json')

with open(output_file, 'w') as f:
    json.dump(captions_data, f, indent=2)

print(f"Copied {len(subset_ids)} images and saved captions.")
