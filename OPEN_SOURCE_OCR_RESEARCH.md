# Open-source OCR and image-processing research for Torii Kado v2.2.3.0

This release exposes options already supported by the pinned local manga-processing backend rather than copying another application's interface or code. The installer downloads the pinned upstream backend and models from their original sources. Torii Kado supplies its own settings UI, presets, validation, project workflow and raw-output handling.

## Selected components

### Manga OCR

Official project: https://github.com/kha-white/manga-ocr

Chosen as the Japanese-specialist recognition option because it is designed around manga and documents support for vertical and horizontal text, furigana, text over artwork, varied fonts, poor scans and multi-line speech bubbles. It is Apache-2.0 licensed.

Torii Kado exposes it as **Manga OCR**, with an optional neighbouring-box merge. The balanced preset still uses the backend's 48 px OCR because it is faster and is the upstream backend's normal Japanese recommendation; Manga OCR is available when pages contain difficult furigana, stylised text or split bubbles.

### Default neural detector, DB ConvNeXt and Comic Text Detector

Backend project: https://github.com/zyddnys/manga-image-translator
Comic detector project: https://github.com/dmMaze/comic-text-detector

The pinned backend supplies several interchangeable detector implementations. Comic Text Detector was trained for manga/comic text regions and masks. The backend's own documentation notes that CTD may find more lines, while the tuned default detector can perform better on ordinary black-and-white comics. Torii therefore keeps the default detector in the Balanced preset and uses CTD as an optional manga-focused alternative.

CRAFT remains selectable for unusual scene text, but the backend explicitly warns that it is not designed for normal manga. The Torii UI labels this limitation rather than presenting CRAFT as the preferred manga detector.

### Paddle detector

Official project: https://github.com/PaddlePaddle/PaddleOCR

PaddleOCR is an Apache-2.0 multilingual OCR toolkit with broad language and scene-text support. Torii exposes the backend's Paddle detector as an alternative for multilingual/general scans. It is not the default for Japanese manga because the specialist manga detectors and OCR models are usually a better fit for vertical bubbles and comic lettering.

### Real-ESRGAN, Waifu2x and 4x UltraSharp

Real-ESRGAN project: https://github.com/xinntao/Real-ESRGAN

Real-ESRGAN is a BSD-3-Clause practical image-restoration/super-resolution project and provides an anime-oriented model. Torii can upscale difficult low-resolution pages by 2x or 4x before detection/OCR, then return the final page to its original dimensions. Waifu2x and 4x UltraSharp remain alternative backend-supported upscalers. Upscaling is off by default because it increases memory use and processing time.

### LaMa image inpainting

Official project: https://github.com/advimman/lama

LaMa is Apache-2.0 licensed and is designed for resolution-robust large-mask inpainting, including high-resolution and structured areas. Torii keeps LaMa Large as the recommended source-text removal option and exposes LaMa MPE, backend default, Stable Diffusion, original-pixel and disabled modes. Working resolution, precision, mask cleanup and dilation can be tuned for difficult pages.

### MC2 colourisation

The pinned backend includes optional MC2 manga colourisation. Torii exposes it separately from translation and leaves it disabled by default because it intentionally changes the artwork and does not improve OCR or translation accuracy.

## Preset design

- **Balanced:** tuned default neural detector, 48 px OCR, orientation/gamma assistance, LaMa Large, no upscaling or colourisation.
- **Japanese manga accuracy:** Comic Text Detector plus Manga OCR and region merging, larger working images and a rotated pass.
- **Difficult scan:** Japanese-specialist settings plus 2x Real-ESRGAN restoration, lower detection thresholds and stronger masks.
- **Fast / low memory:** smaller detector/inpainting working sizes, 32 px OCR and LaMa MPE.

Every setting can be changed independently. Manual edits switch the profile to **Custom** so the app never silently overwrites a user's choices.

## Deliberately not added as automatic behaviour

Torii Kado still saves the backend's raw translated render. It does not run a second normalisation, box reconstruction, re-lettering or automatic FIX pass. The added controls alter the single OCR/image pipeline before the raw page is produced.
