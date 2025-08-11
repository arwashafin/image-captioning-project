import os
import random
import shutil
import json

# Input paths
image_dir = r'C:\Arwa\Paper-2\resources\Flickr\flickr30k-images'
caption_file = r'C:\Arwa\Paper-2\resources\Flickr\results_20130124.token'

# Output paths
subset_img_dir = r'C:\Arwa\Paper-2\data\flickr30k_subset_images'
os.makedirs(subset_img_dir, exist_ok=True)
output_json_path = r'C:\Arwa\Paper-2\data\flickr30k_subset_captions.json'

# Load all captions
captions_dict = {}
with open(caption_file, 'r', encoding='utf-8') as f:
    for line in f:
        img_tag, caption = line.strip().split('\t')
        filename = img_tag.split('#')[0]
        captions_dict.setdefault(filename, []).append(caption)

# Pick 100 random filenames
all_filenames = list(captions_dict.keys())
subset_filenames = random.sample(all_filenames, 100)

# Copy images and collect captions
subset_captions = {}

for fname in subset_filenames:
    src_path = os.path.join(image_dir, fname)
    dst_path = os.path.join(subset_img_dir, fname)
    if os.path.exists(src_path):
        shutil.copy(src_path, dst_path)
        subset_captions[fname] = captions_dict[fname]

# Save subset captions to JSON
with open(output_json_path, 'w', encoding='utf-8') as f:
    json.dump(subset_captions, f, indent=2)

print(f"✅ Copied {len(subset_captions)} images and saved captions.")
