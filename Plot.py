import matplotlib.pyplot as plt
from PIL import Image
import json
import os
import textwrap



def display_caption_comparison(image_path, references, gpt_caps, gemini_caps):
    """
    Display an image with reference captions, GPT-4V captions, and Gemini captions.

    Args:
    - image_path (str): Path to the image file.
    - references (list of str): Reference captions.
    - gpt_caps (list of str): GPT-generated captions.
    - gemini_caps (list of str): Gemini-generated captions.
    """

    # Load image
    img = Image.open(image_path)

    # Setup figure
    fig, ax = plt.subplots(1, 2, figsize=(12, 8))
    ax[0].imshow(img)
    ax[0].axis('off')
    ax[0].set_title('Image')

    # wrap each caption into a nicely formatted block of lines with fixed width
    def wrap_captions(captions, width=60):
        return "\n".join(textwrap.fill(c, width=width) for c in captions)

    # Prepare text to display on right side
    text = ""
    text += "Reference Captions:\n" + wrap_captions(references) + "\n\n"
    text += "GPT-4V Captions:\n" + wrap_captions(gpt_caps) + "\n\n"
    text += "Gemini Captions:\n" + wrap_captions(gemini_caps)
    
    ax[1].text(0, 1, text, fontsize=10, va='top', ha='left')
    ax[1].axis('off')

    plt.tight_layout()
    #plt.subplots_adjust(right=0.8)
    plt.show()

# Example usage
if __name__ == "__main__":
    # Load your JSON files or dicts here (replace paths accordingly)
    with open(r"C:\Arwa\Paper-2\data\flickr30k_subset_captions.json", "r", encoding="utf-8") as f:
        references_dict = json.load(f)

    with open(r"C:\Arwa\Paper-2\outputs\captions_gpt4v_flickr.json", "r", encoding="utf-8") as f:
        gpt_dict = json.load(f)

    with open(r"C:\Arwa\Paper-2\outputs\captions_gemini_flickr.json", "r", encoding="utf-8") as f:
        gemini_dict = json.load(f)

    # Pick an example image filename
    example_img_name = "387466573.jpg"

    # Define path where your images are stored locally
    image_folder = r"C:\Arwa\Paper-2\data\flickr30k_subset_images"

    # Full image path
    image_path = os.path.join(image_folder, example_img_name)

    # Get captions
    refs = references_dict.get(example_img_name, [])
    gpt_caps = gpt_dict.get(example_img_name, [])
    if isinstance(gpt_caps, str):
        gpt_caps = [gpt_caps]
    gemini_caps = gemini_dict.get(example_img_name, [])
    if isinstance(gemini_caps, str):
        gemini_caps = [gemini_caps]

    # If captions are stored as list of dicts with "caption" key, flatten them:
    if refs and isinstance(refs[0], dict):
        refs = [d["caption"] for d in refs]
    # Assume gpt and gemini are list of strings, if not adjust similarly.

    print("GPT captions raw data:", gpt_caps)
    print("Type of first GPT caption item:", type(gpt_caps[0]) if gpt_caps else "Empty list")
    print("Length of first GPT caption item:", len(gpt_caps[0]) if gpt_caps else "N/A")
    print("First GPT caption item repr:", repr(gpt_caps[0]) if gpt_caps else "N/A")





    display_caption_comparison(image_path, refs, gpt_caps, gemini_caps)
