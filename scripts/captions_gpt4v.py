import openai
import os
import base64
import json
from dotenv import load_dotenv
from tqdm import tqdm

# Load API Key
load_dotenv()
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Paths
image_folder = r'C:\Arwa\Paper-2\data\flickr30k_subset_images'
#output_dir = r'C:\Arwa\Paper-2\outputs\captions_gpt4v_flickr.json'
output_file = r'C:\Arwa\Paper-2\outputs\captions_gpt4v_flickr.json'
# Prompt
prompt = "Describe this image clearly and precisely as if explaining it to a visually impaired person."

# Create output dir if missing
#os.makedirs(output_dir, exist_ok=True)

# Get all image filenames
image_files = sorted([f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.jpeg', '.png'))])

captions = {}

for filename in tqdm(image_files, desc="Captioning with GPT-4V"):
    image_path = os.path.join(image_folder, filename)

    with open(image_path, "rb") as img_file:
        base64_img = base64.b64encode(img_file.read()).decode("utf-8")

    try:
        response = client.chat.completions.create(
            model="gpt-4o",  # or "gpt-4o" if available
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_img}"
                        }},
                    ],
                }
            ],
            max_tokens=100,
        )
        caption = response.choices[0].message.content.strip()
        captions[filename] = caption

    except Exception as e:
        print(f"Error with {filename}:\n\n{e}\n")
        captions[filename] = "ERROR"

# Save results
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(captions, f, indent=2, ensure_ascii=False)

print("✅ GPT-4V captioning completed.")
