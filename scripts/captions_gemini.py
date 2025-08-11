import os
import json
import google.generativeai as genai
from dotenv import load_dotenv
from tqdm import tqdm
from PIL import Image  # ← Add this import
import time

# Load API Key
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Initialize model
model = genai.GenerativeModel("gemini-1.5-flash")

# Prompt
prompt = "Describe this image clearly and precisely as if explaining it to a visually impaired person."

# Paths
image_folder = r'C:\Arwa\Paper-2\data\flickr30k_subset_images'
output_file = r'C:\Arwa\Paper-2\outputs\captions_gemini_flickr.json'

# Load existing captions if any
if os.path.exists(output_file):
    with open(output_file, "r", encoding="utf-8") as f:
        existing_captions = json.load(f)
else:
    existing_captions = {}

# Read images
image_files = sorted([f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.jpeg', '.png'))])

# Filter out images already captioned successfully
uncaptioned_files = [f for f in image_files if f not in existing_captions or existing_captions[f] == "ERROR"]

print(f"🟡 {len(uncaptioned_files)} images to caption...")



for filename in tqdm(uncaptioned_files, desc="Captioning with Gemini"):
    image_path = os.path.join(image_folder, filename)
    try:
        image = Image.open(image_path).convert("RGB")
        response = model.generate_content([prompt, image])
        existing_captions[filename] = response.text
        time.sleep(7.5)  # Add delay to avoid quota limit
    except Exception as e:
        if "quota" in str(e).lower() or "429" in str(e):
            print(f"\n❗ Quota exceeded at {filename}. You can resume later.")
            break
        else:
            print(f"⚠️ Error with {filename}: {e}")
            existing_captions[filename] = "ERROR"


# Save captions
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(existing_captions, f, indent=2, ensure_ascii=False)

print(f"✅ Saved {len(existing_captions)} captions to {output_file}")