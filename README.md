# caption-tool

Automatic image captioning for training datasets (LoRA, fine-tuning, etc.). Drop images into `images/`, run one script, and get a `.txt` caption with the same name next to every image, written by the [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) vision-language model.

```
images/
├── beach_01.jpg
├── beach_01.txt   ← "A young Black woman with long curly auburn hair walks barefoot along..."
├── portrait.png
└── portrait.txt
```

## Features

- **Same-name `.txt` captions** next to each image, the layout kohya_ss, OneTrainer, ai-toolkit and most other trainers expect
- **Resumable**: images that already have a caption are skipped, so you can stop and restart at any time
- **Three caption styles**: detailed prose, one short sentence, or comma-separated tags
- **Optional trigger word** prepended to every caption
- **Dataset-friendly output**: one clean line per caption, without "This image shows..." openings or markdown
- **Robust**: respects EXIF rotation, flattens transparency onto white, downscales huge images, and retries failed batches one image at a time so one bad file doesn't stop the run
- **Fast**: batched GPU inference, with images loaded in background threads

## Requirements

- An NVIDIA GPU with **≥ 12 GB VRAM** (the model uses about 10 GB in bf16)
- Python 3.10+
- PyTorch with CUDA, installed first from [pytorch.org](https://pytorch.org/get-started/locally/)
- About 10 GB of disk space for the model, downloaded automatically on the first run

Tested on Windows 11, Python 3.14, PyTorch 2.11 (CUDA 12.8), and an RTX 4090 Laptop GPU (16 GB).

## Installation

```
git clone https://github.com/EcholensRatings/caption-tool.git
cd caption-tool
pip install -r requirements.txt
```

## Usage

1. Put your images in `images/`. Subfolders are included.
2. Run:

   ```
   python caption.py
   ```

3. Captions appear next to the images as they are generated and are printed in the terminal as they are written:

   ```
   5345 images in ...\images, 0 already captioned, 5345 to do
   Loading Qwen/Qwen3.5-4B ...
   beach_01.jpg: A young Black woman with long curly auburn hair walks barefoot along...
    12%|████▌                                | 642/5345 [23:31<2:52:10, 2.20s/img, failed=0]
   ```

Supported formats: `.jpg` `.jpeg` `.png` `.webp` `.bmp` `.gif` (first frame) `.tif` `.tiff` `.avif`

### Stopping and resuming

Press **Ctrl+C** at any time and run `python caption.py` again to resume. Images that already have a non-empty `.txt` are skipped. At most the batch that was in progress (4 images) is redone.

To regenerate every caption, set `OVERWRITE = True`.

## Configuration

All settings are constants at the top of [`caption.py`](caption.py). The ones you're most likely to change:

| Setting | Default | Description |
|---|---|---|
| `IMAGES_DIR` | `images/` | Folder to caption |
| `RECURSIVE` | `True` | Also caption images in subfolders |
| `OVERWRITE` | `False` | Re-caption images that already have a `.txt` |
| `STYLE` | `"detailed"` | Caption style: `"detailed"`, `"short"` or `"tags"` |
| `TRIGGER_WORD` | `""` | If set, e.g. `"ohwx"`, every caption becomes `ohwx, <caption>` |
| `MODEL_ID` | `Qwen/Qwen3.5-4B` | Any Qwen3.5 checkpoint; `Qwen/Qwen3.5-9B` is stronger but needs about 20 GB VRAM |
| `BATCH_SIZE` | `4` | Images per GPU batch; lower it if you run out of VRAM |
| `MAX_PIXELS` | `1024 * 1024` | Larger images are downscaled to this many pixels before captioning |
| `MAX_NEW_TOKENS` | `384` | Maximum caption length in tokens |
| `PRINT_CAPTIONS` | `True` | Print each caption to the terminal as it is written |

Sampling settings (`TEMPERATURE`, `TOP_P`, `TOP_K`, `REPETITION_PENALTY`) follow Qwen's recommendations for non-thinking mode.

## Caption styles

The prompts are in the `PROMPTS` dictionary in `caption.py`; edit them freely. In every style, each person's apparent race or ethnicity and hair color are always included.

| Style | Output (illustrative) |
|---|---|
| `detailed` | One paragraph, 60–120 words: subject, appearance, clothing, pose, setting, lighting, colors, framing and art style. *"A young Black woman with long curly auburn hair walks barefoot along a sandy beach at sunset, wearing a loose white linen dress... Warm golden backlight, shallow depth of field, eye-level candid photograph."* |
| `short` | One sentence of 30 words or fewer. *"An East Asian man with short black hair reads a newspaper on a park bench in autumn."* |
| `tags` | 15–40 comma-separated tags, most important first. *"1man, east asian man, short hair, black hair, reading, newspaper, park bench, autumn, ..."* |

## Performance

About **2.2 seconds per image** on an RTX 4090 Laptop GPU (16 GB) with the default settings, so roughly 3 hours for 5,000 images. Speed depends mostly on caption length (`STYLE`) and image resolution (`MAX_PIXELS`).

## Troubleshooting

**`ModuleNotFoundError: No module named 'triton'` while importing kernel `fla`**
Hugging Face's prebuilt speed-up kernels for Qwen3.5 need Triton, which isn't installed by default on Windows. Keep `USE_HUB_KERNELS = False` (the default). If you install a working Triton build (e.g. `triton-windows`), you can try `USE_HUB_KERNELS = True` for extra speed; this is untested.

**"`...` is falling back to its reference PyTorch implementation ... much slower"**
Expected when `USE_HUB_KERNELS = False`. The output is correct; this path is just slower than the Triton kernels.

**`huggingface_hub` warning about symlinks on Windows**
Harmless: the model cache uses a bit more disk space. To silence it, enable Windows Developer Mode or set the environment variable `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.

**CUDA out of memory**
Lower `BATCH_SIZE` and/or `MAX_PIXELS`. A batch that fails is retried one image at a time automatically.

**Some images were skipped**
- Unsupported formats such as `.heic` are not picked up. Convert them to `.jpg` first.
- If two images share a name (`photo.jpg` and `photo.png`), they would share `photo.txt`. Only the first is captioned, and a warning is printed.
- Unreadable or corrupt files are listed as `FAILED` and summarized at the end of the run.

## License

[MIT](LICENSE)
