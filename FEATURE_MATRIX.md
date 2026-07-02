# Torii Kado v2.2.3.0 Feature Matrix

| Feature | Included |
|---|---:|
| Folder and direct image import | Yes |
| ZIP/CBZ, RAR/CBR and PDF volume import | Yes |
| Private local OCR, translation, inpainting and rendering | Yes |
| Preflight validation before page 1 | Yes |
| CUDA, low-VRAM/system-RAM fallback and CPU-only modes | Yes |
| Automatic/Advanced/Balanced/Stable quality profiles | Yes |
| Balanced / Manga accuracy / Difficult scan / Fast OCR presets | Yes |
| Default, DB ConvNeXt, comic, CRAFT and Paddle detectors | Yes |
| 48 px, Manga OCR, 48 px CTC and 32 px OCR engines | Yes |
| Manga OCR multi-line region merging | Yes |
| Detection rotation, auto-rotation, gamma and inversion | Yes |
| OCR confidence, length and bubble filtering | Yes |
| Simple reading-order fallback | Yes |
| Real-ESRGAN, Waifu2x and 4× UltraSharp pre-OCR upscaling | Yes |
| LaMa Large, LaMa MPE, Stable Diffusion and bypass inpainting modes | Yes |
| Inpainting precision, mask cleanup and dilation controls | Yes |
| Optional MC2 manga colourisation | Yes |
| Standard, manga and Pillow manga renderers | Yes |
| Page-indexed continuity from preceding pages only | Yes |
| Source/English continuity pairs for names and voice | Yes |
| Editable project story/character guide | Yes |
| Fixed-name and terminology glossary | Yes |
| Natural-English restructuring guidance | Yes |
| Translate failed/untranslated pages only | Yes |
| Retranslate selected pages | Yes |
| Retranslate all included pages | Yes |
| Ctrl+R / Ctrl+Shift+R batch shortcuts | Yes |
| Automatic/corrected-page retranslation history | Yes |
| Prompt/refusal/CJK/source-copy/repetition validation | Yes |
| Installed-model translation benchmark | Yes |
| Raw backend PNG preserved byte-for-byte | Yes |
| Automatic normalisation/re-lettering/box rewrite | No |
| Automatic FIX pass after translation | No |
| Non-destructive post-translation audit | Yes |
| Expandable audit findings with exact suggestions and region focus | Yes |
| Selected-area OCR for source text missed by batch detection | Yes |
| Selected-area inpainting and one-step translated box creation | Yes |
| Immediate refresh of the page currently being viewed | Yes |
| Correction editor, autosave, CHECK PAGE and manual FIX PAGE | Yes |
| FIX preserves backend font, colours and symbols | Yes |
| Emoji/symbol fallback without replacing comic font | Yes |
| Difference-mask cleanup preserves nearby artwork | Yes |
| Per-box font, size, alignment, rotation and overlap controls | Yes |
| Hold-original comparison, zoom and pan | Yes |
| Multilingual UI and language-specific model guidance | Yes |
| ZIP/PDF exports rebuilt from corrected pages | Yes |
| External manga-application branding or dependency | No |

## Hidden background processing

- All Windows child processes use no-console creation flags and a hidden startup state.
- Backend OCR and image-processing work runs under `python.exe` with an invisible inherited console, avoiding the terminal flash that can occur when console helpers are launched from `pythonw.exe`.
- A backend wrapper propagates the no-window policy to nested subprocesses from OCR, CUDA, PyTorch and supporting libraries.
