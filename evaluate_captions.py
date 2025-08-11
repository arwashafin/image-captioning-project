import json
import os
import numpy as np
import tempfile
import evaluate
from nltk.tokenize import word_tokenize
from pycocoevalcap.cider.cider import Cider
from pycocotools.coco import COCO
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

# Truncate to first sentence for CIDEr and BLEU scoring only
def truncate_caption(caption):
    return caption.split(".")[0] + "." if "." in caption else caption

# For BLEURT, load from evaluate
try:
    bluert = evaluate.load("bleurt")
except Exception as e:
    print("BLEURT metric not found via 'evaluate'. Please install 'bleurt' or check installation.")
    bluert = None

def compute_cider(pred_dict, ref_dict, keys):
    with tempfile.TemporaryDirectory() as tmpdir:
        ref_json = {
            "info": {"description": "Dummy dataset"},
            "licenses": [{"id": 1, "name": "Unknown", "url": ""}],
            "annotations": [],
            "images": []
        }
        pred_json = []

        for img_id in keys:
            ref_json["images"].append({
                "id": img_id,
                "file_name": img_id
            })

            for ann_id, cap in enumerate(ref_dict[img_id]):
                caption_text = cap if isinstance(cap, str) else cap.get("caption", "")
                ref_json["annotations"].append({
                    "image_id": img_id,
                    "id": f"{img_id}_{ann_id}",
                    "caption": caption_text
                })

            pred_json.append({
                "image_id": img_id,
                "caption": pred_dict[img_id]
            })

        # Save files
        ref_path = os.path.join(tmpdir, "refs.json")
        pred_path = os.path.join(tmpdir, "preds.json")
        json.dump(ref_json, open(ref_path, "w"))
        json.dump(pred_json, open(pred_path, "w"))

        # Load with COCO tools
        coco = COCO(ref_path)
        cocoRes = coco.loadRes(pred_path)

        # Tokenization
        gts = {img_id: [{"caption": ann["caption"]} for ann in coco.imgToAnns[img_id]]
               for img_id in coco.getImgIds()}

        # Use truncated captions for CIDEr
        res = {
            img_id: [{"caption": truncate_caption(pred_dict[img_id])}]
            for img_id in keys
        }

        tokenizer = PTBTokenizer()
        gts_tokenized = tokenizer.tokenize(gts)
        res_tokenized = tokenizer.tokenize(res)

        scorer = Cider()
        score, _ = scorer.compute_score(gts_tokenized, res_tokenized)
        return score

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def compute_clip_scores(captions, image_paths):
    scores = []
    for caption, image_path in zip(captions, image_paths):
        if image_path is None:
            # Missing image
            scores.append(0.0)
            continue
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            scores.append(0.0)
            continue
        
        inputs = clip_processor(text=[caption], images=image, return_tensors="pt", padding=True, truncation=True).to(device)
        outputs = clip_model(**inputs)
        
        # Directly use similarity logits
        score = outputs.logits_per_image[0][0].item()
        scores.append(score)
    return scores

# === Load coco captions ===
with open('C:/Arwa/Paper-2/data/coco_subset_captions.json', encoding='utf-8') as f:
    references_coco = json.load(f)
with open('C:/Arwa/Paper-2/outputs/captions_gpt4v.json', encoding='utf-8') as f:
    gpt_outputs_coco = json.load(f)
with open('C:/Arwa/Paper-2/outputs/captions_gemini.json', encoding='utf-8') as f:
    gemini_outputs_coco = json.load(f)

# === Load Flickr subset ===
with open('C:/Arwa/Paper-2/data/flickr30k_subset_captions.json', encoding='utf-8') as f:
    references_flickr = json.load(f)
with open('C:/Arwa/Paper-2/outputs/captions_gpt4v_flickr.json', encoding='utf-8') as f:
    gpt_outputs_flickr = json.load(f)
with open('C:/Arwa/Paper-2/outputs/captions_gemini_flickr.json', encoding='utf-8') as f:
    gemini_outputs_flickr = json.load(f)


# === Prefix keys to ensure uniqueness ===
references_prefixed = {}
for k, v in references_coco.items():
    references_prefixed[f"coco_{k}"] = v
for k, v in references_flickr.items():
    references_prefixed[f"flickr_{k}"] = v

gpt_outputs_prefixed = {}
for k, v in gpt_outputs_coco.items():
    gpt_outputs_prefixed[f"coco_{k}"] = v
for k, v in gpt_outputs_flickr.items():
    gpt_outputs_prefixed[f"flickr_{k}"] = v

gemini_outputs_prefixed = {}
for k, v in gemini_outputs_coco.items():
    gemini_outputs_prefixed[f"coco_{k}"] = v
for k, v in gemini_outputs_flickr.items():
    gemini_outputs_prefixed[f"flickr_{k}"] = v


# === Prepare data ===
references = {}
predictions_gpt = {}
predictions_gemini = {}

for img_name, refs in references_prefixed.items():
    references[img_name] = [r["caption"] if isinstance(r, dict) else r for r in refs]
    if img_name in gpt_outputs_prefixed and gpt_outputs_prefixed[img_name] != "ERROR":
        predictions_gpt[img_name] = gpt_outputs_prefixed[img_name]
    if img_name in gemini_outputs_prefixed and gemini_outputs_prefixed[img_name] != "ERROR":
        predictions_gemini[img_name] = gemini_outputs_prefixed[img_name]


# === Align keys by intersection to ensure presence in all three ===
common_keys = sorted(set(references) & set(predictions_gpt) & set(predictions_gemini))
print(f"Evaluating on {len(common_keys)} images.")

# === Prepare lists for HuggingFace metrics ===
refs_list = [references[k] for k in common_keys]
preds_gpt_str = [predictions_gpt[k] for k in common_keys]
preds_gemini_str = [predictions_gemini[k] for k in common_keys]
refs_list_str_single = [[refs[0]] for refs in refs_list]

# === Load standard metrics ===
bleu = evaluate.load("bleu")
meteor = evaluate.load("meteor")
rouge = evaluate.load("rouge")
bertscore = evaluate.load("bertscore")

print("\n--- GPT-4V ---")
preds_gpt_bleu = [truncate_caption(p) for p in preds_gpt_str]
print("BLEU:", bleu.compute(predictions=preds_gpt_bleu, references=refs_list))

print("METEOR:", meteor.compute(predictions=preds_gpt_str, references=refs_list))
print("ROUGE:", rouge.compute(predictions=preds_gpt_str, references=refs_list))
print("BERTScore:", np.mean(bertscore.compute(predictions=preds_gpt_str,
                                              references=[r[0] for r in refs_list_str_single],
                                              lang="en")['f1']))

print("\n--- Gemini ---")
preds_gemini_bleu = [truncate_caption(p) for p in preds_gemini_str]
print("BLEU:", bleu.compute(predictions=preds_gemini_bleu, references=refs_list))

print("METEOR:", meteor.compute(predictions=preds_gemini_str, references=refs_list))
print("ROUGE:", rouge.compute(predictions=preds_gemini_str, references=refs_list))
print("BERTScore:", np.mean(bertscore.compute(predictions=preds_gemini_str,
                                              references=[r[0] for r in refs_list_str_single],
                                              lang="en")['f1']))

# === CIDEr ===
preds_gpt_dict = {k: predictions_gpt[k] for k in common_keys}
refs_gpt_dict = {k: references[k] for k in common_keys}
print("\nCIDEr (GPT-4V):", compute_cider(preds_gpt_dict, refs_gpt_dict, common_keys))

preds_gemini_dict = {k: predictions_gemini[k] for k in common_keys}
refs_gemini_dict = {k: references[k] for k in common_keys}
print("CIDEr (Gemini):", compute_cider(preds_gemini_dict, refs_gemini_dict, common_keys))

# === CLIPScore ===
image_paths = []
for img_id in common_keys:
    if img_id.startswith("coco_"):
        # Remove prefix for image filename/path
        img_filename = img_id[len("coco_"):]
        coco_path = f"C:/Arwa/Paper-2/data/coco_subset_images/{img_filename}"
        if os.path.exists(coco_path):
            image_paths.append(coco_path)
        else:
            print(f"⚠️ Missing image for {img_id} at {coco_path}")
            image_paths.append(None)
    elif img_id.startswith("flickr_"):
        img_filename = img_id[len("flickr_"):]
        flickr_path = f"C:/Arwa/Paper-2/data/flickr30k_subset_images/{img_filename}"
        if os.path.exists(flickr_path):
            image_paths.append(flickr_path)
        else:
            print(f"⚠️ Missing image for {img_id} at {flickr_path}")
            image_paths.append(None)
    else:
        print(f"⚠️ Unexpected key format: {img_id}")
        image_paths.append(None)

print("\n--- GPT-4V CLIPScore ---")
clip_scores_gpt = compute_clip_scores(preds_gpt_str, image_paths)
print(f"Avg CLIPScore (GPT-4V): {np.mean(clip_scores_gpt):.4f}")

print("\n--- Gemini CLIPScore ---")
clip_scores_gemini = compute_clip_scores(preds_gemini_str, image_paths)
print(f"Avg CLIPScore (Gemini): {np.mean(clip_scores_gemini):.4f}")

# === BLEURT ===
if bluert is not None:
    print("\n--- GPT-4V BLEURT ---")
    bluert_gpt = bluert.compute(predictions=preds_gpt_str,
                               references=[r[0] for r in refs_list_str_single])
    print(bluert_gpt)

    print("\n--- Gemini BLEURT ---")
    bluert_gemini = bluert.compute(predictions=preds_gemini_str,
                                  references=[r[0] for r in refs_list_str_single])
    print(bluert_gemini)
else:
    print("\nBLEURT metric not available, skipping BLEURT evaluation.")
