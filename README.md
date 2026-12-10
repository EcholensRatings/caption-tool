# caption-tool

Captions every image in `images/` with [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B) and writes a `.txt` with the same name next to each image (`images/cat.jpg` → `images/cat.txt`).

```
pip install -r requirements.txt
python caption.py
```

All settings are constants at the top of `caption.py`: model, caption style (`detailed`, `short`, `tags`), trigger word, batch size, image resolution, overwrite. Re-running skips images that already have a caption.
