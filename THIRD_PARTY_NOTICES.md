# Third-party components

Torii Kado is a local desktop workflow around separately installed open-source components. Torii Kado does not copy another manga application's interface or proprietary code. The installer obtains the pinned backend and its dependencies from their original distribution sources.

- **manga-image-translator** — OCR, text detection, inpainting, translation integration and manga typesetting. GPL-3.0; its bundled model licences also apply.
- **Manga OCR** — Japanese manga recognition, including vertical text, furigana and multi-line regions. Apache-2.0.
- **comic-text-detector** — manga/comic text-region detection and masks. GPL-3.0.
- **PaddleOCR components** — optional multilingual/general text detection used by the backend. Apache-2.0.
- **LaMa** — large-mask image inpainting used for source-text removal. Apache-2.0.
- **Real-ESRGAN** — optional pre-OCR restoration/upscaling. BSD-3-Clause.
- **Waifu2x / 4× UltraSharp models** — optional backend upscalers; their individual code/model licences apply.
- **MC2 colourisation model** — optional manga colourisation; its model licence and usage terms apply.
- **PySide6 / Qt** — desktop user interface. LGPL/commercial Qt licensing terms apply.
- **Pillow** — image handling.
- **OpenCV** — image processing and manual local inpainting tools.
- **PyMuPDF** — PDF import.
- **Ollama** — local language-model runtime.
- **PyTorch** — CPU/CUDA inference runtime used by the manga backend.

Model authors' individual licences and acceptable-use terms continue to apply. Selecting a model for the first time may download its weights to the local backend cache.
