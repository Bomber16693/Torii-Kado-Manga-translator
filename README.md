# Torii Kado v2.2.3.0

Torii Kado is a private, local-first manga translation and correction workstation for 64-bit Windows 10 and Windows 11.

## Manga sources

Create projects directly from folders, images, PDF, ZIP/CBZ or RAR/CBR volumes. Source pages remain in their original compact format during import; full-resolution PNG conversion occurs only when a page is sent to OCR and translation.

## v2.2.3 hidden processing windows

- OCR, selected-area recognition, translation, archive extraction and Ollama model operations now launch with both `CREATE_NO_WINDOW` and a hidden Windows startup state.
- Worker tasks use the private runtime's `python.exe` rather than `pythonw.exe`, giving console-based OCR/CUDA helper programs an invisible console to inherit instead of allowing Windows to create a flashing terminal.
- The manga backend runs through a small hidden-process wrapper that applies the same no-window policy to subprocesses started by OCR, PyTorch, CUDA and image-processing dependencies.
- This changes process presentation only; OCR results, raw-page output, model selection and correction data are unchanged.

## v2.2.2 selected-area OCR and replacement

- **AI translate and create text box** no longer depends on page-level OCR metadata. If the original batch detector missed a piece of lettering, Torii Kado now crops the user-drawn source region and runs a dedicated local OCR pass on that selection.
- The configured detector/OCR pipeline is tried first with sensitive selected-area thresholds. A whole-crop Manga OCR fallback is used when detector metadata is still empty.
- After recognition, Torii Kado translates the recovered source with the project story context and natural-localisation guidance rather than displaying the previous “No OCR text overlaps” error.
- The selected source lettering is removed with the backend clean crop when available; a conservative local text mask is used as a fallback. Only the selected rectangle is composited into the correction page, protecting existing boxes and surrounding artwork.
- The clean background and translated text box are committed in one undoable/autosaved edit, so **Undo** restores the pre-replacement page.

## v2.2.1 expandable page self-check

- Every CHECK PAGE finding is now clickable and expands into the exact problem, a practical suggested fix, region coordinates, source OCR and current English lettering.
- Selecting a finding highlights the related editable box or OCR region and automatically zooms the page to it.
- Overlap findings can identify both related boxes, while saved checks retain their untranslated, overflow, small-text and overlap counts after changing pages.
- Audit results remain backwards compatible with existing projects because the richer guidance is generated from the saved issue text and current page metadata.

## v2.2 OCR and image-processing update

- Four tested processing presets are available: **Balanced**, **Japanese manga accuracy**, **Difficult scan**, and **Fast / low memory**. Any manual change automatically becomes **Custom**.
- Text detectors can be switched between the default neural detector, DB ConvNeXt, comic-text detection, CRAFT, Paddle, or no automatic detector.
- OCR can use 48 px neural recognition, Japanese Manga OCR, 48 px CTC, or the lightweight 32 px model.
- Manga OCR can merge neighbouring line boxes so an entire speech bubble is recognised together, including vertical text and furigana.
- Detection controls now expose working resolution, text and box confidence, region expansion, automatic/rotated passes, gamma correction and inversion for pale or reversed lettering.
- OCR filtering now includes minimum text length, non-bubble filtering and an optional confidence floor.
- A simple reading-order fallback can bypass panel detection on unusual layouts.
- Pages can be restored at 2× or 4× before OCR with Real-ESRGAN, Waifu2x or 4× UltraSharp, then returned to their original dimensions.
- Text removal can use LaMa Large, LaMa MPE, the backend default, Stable Diffusion, original pixels or no inpainting, with adjustable resolution, precision, cleanup kernel and mask expansion.
- Optional MC2 manga colourisation is exposed but remains off by default so source artwork is preserved.
- The Pillow manga renderer is available as a broad-font-compatibility alternative.
- Every automatic result still uses the backend's raw rendered page; these options configure the one OCR/image pipeline and do not reintroduce the removed normalisation pass.

## Previous continuity and FIX PAGE improvements

- Story memory is indexed by the manga's physical page order instead of the order pages happened to be processed.
- A page receives continuity only from earlier pages, preventing later chapters from leaking into an earlier selected-page retranslation.
- Up to ten preceding pages are supplied as source/English translation pairs so names, relationships, pronouns, terminology and character voice remain consistent.
- Translation guidance explicitly restructures Japanese grammar into natural English and silently rewrites lines that still sound literal.
- **FIX PAGE** uses preceding story context and the project glossary while preserving the backend translation's selected font family, sampled text and outline colours, rotation and symbol styling.
- Old translated glyphs are removed through a constrained pixel-difference mask rather than whitening a whole bubble rectangle, preserving nearby coloured symbols and decorations.

## Batch workflow

- **Translate remaining** processes only failed or untranslated included pages.
- **Retranslate selected** processes only the pages selected in the thumbnail strip. Use Ctrl+R as a shortcut.
- **Retranslate all** explicitly retranslates every included page. Use Ctrl+Shift+R as a shortcut.
- Retranslation archives the previous automatic render, manual correction, edit base and editable box metadata under `retranslation-history` before activating the new raw result.
- Selected-page retranslation does not rebuild the full ZIP/PDF automatically, keeping small corrections fast. Exports are marked stale until **Rebuild ZIP and PDF** is used.
- The **Translation guide** stores story/character context, fixed names and terminology, and dialogue/style guidance for each project.

## Raw-output pipeline

- The manga translation backend's rendered PNG remains the final automatic page.
- Matching PNG output is copied byte-for-byte. Torii Kado does not resize, re-letter, reconstruct boxes, rewrite grouped text or run an automatic FIX pass after translation.
- Legacy repaired/normalised-output settings are ignored and migrated to raw output.
- Page quality checks remain non-destructive. They can flag untranslated text, leaked instructions or other concerns, but they never alter the rendered page.
- **FIX PAGE** and the correction editor remain manual actions.
- The page currently being viewed refreshes immediately when it finishes translating while preserving zoom and scroll position.

## Translation safeguards

- Local-model responses are checked for private prompt leakage, refusals, untranslated CJK, copied source text, repetitions and dictionary-style explanations before rendering.
- Page-aware story memory and the project translation guide provide continuity without being printed on the page.
- The selected Ollama model receives scene-level guidance for concise, idiomatic dialogue rather than Japanese word order.
- **Benchmark installed models** can compare locally installed models on the user's computer.
- Failed pages do not stop the rest of a volume, and **Translate remaining** retries only pages that still need an automatic translation.

Existing projects, models, fonts, translations and settings remain under `%LOCALAPPDATA%\B93\ToriiLocal`.
