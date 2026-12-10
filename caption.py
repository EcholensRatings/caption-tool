"""Caption every image in IMAGES_DIR with a vision-language model (Qwen3.5).

Writes one UTF-8 .txt per image with the same name, next to the image:
    images/cat_01.jpg  ->  images/cat_01.txt

Re-running skips images that already have a caption (unless OVERWRITE), so an
interrupted run just picks up where it left off.
"""

import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import torch
from PIL import Image, ImageOps
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

# Config
IMAGES_DIR = Path(__file__).resolve().parent / "images"
RECURSIVE = True  # also caption images in subfolders
OVERWRITE = False  # False = skip images that already have a non-empty .txt

# Qwen3.5-4B in bf16 uses ~10 GB VRAM and fits a 16 GB card with room for batching.
# Qwen/Qwen3.5-9B is stronger but needs ~20 GB in bf16.
MODEL_ID = "Qwen/Qwen3.5-4B"
DTYPE = torch.bfloat16
BATCH_SIZE = 4  # lower if you run out of VRAM; failed batches are retried one image at a time
MAX_PIXELS = 1024 * 1024  # larger images are downscaled to this (~1k visual tokens per image)
# Hugging Face hub kernels (fla) for Qwen3.5's linear attention need Triton, which isn't installed by
# default on Windows. False = use transformers' built-in PyTorch path (slower, but no extra deps).
USE_HUB_KERNELS = False

STYLE = "detailed"  # key of PROMPTS below: "detailed", "short" or "tags"
TRIGGER_WORD = ""  # e.g. "ohwx" -> every caption becomes "ohwx, <caption>"
MAX_NEW_TOKENS = 384

# Qwen's recommended non-thinking sampling. HF generate() has no presence_penalty,
# so a light repetition_penalty stands in for it.
TEMPERATURE = 0.7
TOP_P = 0.8
TOP_K = 20
REPETITION_PENALTY = 1.05
SEED = 0

LOADER_THREADS = 4
PREFETCH_BATCHES = 3  # batches decoded on CPU ahead of the GPU
PRINT_CAPTIONS = True

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif"}

PROMPTS = {
    "detailed": (
        "Write a detailed caption for this image as one paragraph of plain prose, about 60 to 120 words. "
        "Start with the main subject: what or who it is, appearance, clothing, pose, action and expression. "
        "For every person shown, always state their apparent race or ethnicity and their hair color "
        "(plus hair length and style), e.g. 'a young Black woman with long curly auburn hair'. "
        "Then describe the setting and background, lighting, dominant colors, camera angle and framing, "
        "and the medium or art style (photo, digital illustration, 3D render, oil painting, etc.). "
        "Transcribe any clearly legible text in quotes. "
        "Describe only what is visible; do not guess names, intentions or anything you cannot see. "
        "Do not begin with 'This image shows', 'The image depicts' or similar; begin directly with the subject. "
        "No lists, no markdown, no line breaks."
    ),
    "short": (
        "Write a single concise sentence, under 30 words, captioning this image: the main subject, "
        "what it is doing, and the setting. If there is a person, include their apparent race or ethnicity "
        "and hair color, e.g. 'an East Asian man with short black hair'. Begin directly with the subject, not with 'This image' "
        "or 'A picture of'. Plain text only."
    ),
    "tags": (
        "List comma-separated tags describing this image, in the style of training-dataset tags: subject, "
        "count, appearance, clothing, pose, expression, objects, setting, lighting, composition, art style. "
        "For each person, always include a tag for apparent race or ethnicity and a hair color tag "
        "(e.g. 'white woman', 'blonde hair', 'long hair'). "
        "Lowercase, most important first, 15 to 40 tags, no duplicates, no explanations. "
        "Output only the tags, on one line."
    ),
}

Image.MAX_IMAGE_PIXELS = None  # local dataset: allow very large images without the decompression-bomb error

PREAMBLE_RE = re.compile(
    r"^(?:in\s+)?(?:this|the)\s+(?:image|picture|photo(?:graph)?|illustration|artwork|scene)"
    r"(?:\s+(?:shows|depicts|features|presents|captures|portrays|is\s+of))?\s*[,:]?\s+",
    re.IGNORECASE,
)


def find_images():
    pattern = "**/*" if RECURSIVE else "*"
    images = sorted(p for p in IMAGES_DIR.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    # photo.jpg and photo.png would both write photo.txt: keep the first, warn about the rest
    by_txt = {}
    for path in images:
        by_txt.setdefault(path.with_suffix(".txt"), []).append(path)
    for txt, paths in by_txt.items():
        if len(paths) > 1:
            skipped = ", ".join(p.name for p in paths[1:])
            print(f"warning: {txt.name} would be shared; captioning {paths[0].name}, skipping {skipped}")
    return [paths[0] for paths in by_txt.values()]


def needs_caption(path):
    txt = path.with_suffix(".txt")
    return OVERWRITE or not txt.exists() or txt.stat().st_size == 0


def load_image(path):
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src)  # respect camera rotation
        # flatten transparency onto white so transparent areas don't turn black
        if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, (255, 255, 255))
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = image.convert("RGB")

    w, h = image.size
    if w * h > MAX_PIXELS:
        scale = (MAX_PIXELS / (w * h)) ** 0.5
        image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    return image


def load_batch(paths):
    """Returns [(path, PIL image or the exception raised while loading it)]."""
    loaded = []
    for path in paths:
        try:
            loaded.append((path, load_image(path)))
        except Exception as e:
            loaded.append((path, e))
    return loaded


def load_model():
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer.padding_side = "left"  # decoder-only batched generation needs left padding
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=DTYPE, device_map="cuda", attn_implementation="sdpa", use_kernels=USE_HUB_KERNELS
    )
    model.eval()
    return model, processor


def build_prompt(processor):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[STYLE]}]}]
    # Qwen3.5 thinks by default; captions need the direct answer
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@torch.inference_mode()
def generate(model, processor, prompt, images):
    inputs = processor(
        text=[prompt] * len(images), images=images, padding=True, return_tensors="pt"
    ).to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        repetition_penalty=REPETITION_PENALTY,
    )
    new_tokens = output[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)


def caption_batch(model, processor, prompt, images):
    """Returns one caption (str) or exception per image. A failed batch (OOM, one odd image)
    is retried image by image so one bad file doesn't sink the others."""
    try:
        return generate(model, processor, prompt, images)
    except Exception as e:
        if len(images) == 1:
            return [e]
        torch.cuda.empty_cache()
        return [caption_batch(model, processor, prompt, [image])[0] for image in images]


def clean_caption(text):
    text = text.split("</think>")[-1].replace("<think>", "")  # in case a think block slips through
    text = text.replace("**", "")
    text = re.sub(r"\s+", " ", text).strip().strip('"').strip()
    if match := PREAMBLE_RE.match(text):
        text = text[match.end() :]
        text = text[:1].upper() + text[1:]
    if text and TRIGGER_WORD:
        text = f"{TRIGGER_WORD}, {text}"
    return text


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this script needs an NVIDIA GPU.")
    if not IMAGES_DIR.is_dir():
        raise SystemExit(f"Images folder not found: {IMAGES_DIR}")

    all_images = find_images()
    todo = [p for p in all_images if needs_caption(p)]
    print(f"{len(all_images)} images in {IMAGES_DIR}, {len(all_images) - len(todo)} already captioned, {len(todo)} to do")
    if not todo:
        return

    print(f"Loading {MODEL_ID} ...")
    model, processor = load_model()
    prompt = build_prompt(processor)
    torch.manual_seed(SEED)

    batches = iter([todo[i : i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)])
    done, failed = 0, []
    with ThreadPoolExecutor(LOADER_THREADS) as pool, tqdm(total=len(todo), unit="img") as bar:
        pending = deque(pool.submit(load_batch, b) for b in islice(batches, PREFETCH_BATCHES))
        while pending:
            loaded = pending.popleft().result()
            if (next_batch := next(batches, None)) is not None:
                pending.append(pool.submit(load_batch, next_batch))

            ok = [(p, im) for p, im in loaded if isinstance(im, Image.Image)]
            results = [(p, im) for p, im in loaded if not isinstance(im, Image.Image)]  # load errors
            if ok:
                captions = caption_batch(model, processor, prompt, [im for _, im in ok])
                results += [(p, c) for (p, _), c in zip(ok, captions)]

            for path, result in results:
                rel = path.relative_to(IMAGES_DIR)
                caption = clean_caption(result) if isinstance(result, str) else ""
                if not caption:
                    reason = result if isinstance(result, Exception) else "empty caption"
                    failed.append(rel)
                    tqdm.write(f"FAILED {rel}: {reason}")
                    continue
                path.with_suffix(".txt").write_text(caption, encoding="utf-8")
                done += 1
                if PRINT_CAPTIONS:
                    tqdm.write(f"{rel}: {caption}")

            bar.update(len(loaded))
            bar.set_postfix(failed=len(failed))

    print(f"\nWrote {done} captions, {len(failed)} failed.")
    for rel in failed:
        print(f"  failed: {rel}")


if __name__ == "__main__":
    main()
