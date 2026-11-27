# Usage and architecture

## Explore tokenization

The Inspect & Stream view analyzes the starter text as soon as the presets load. Changes to the editor update tokenization and stream comparison after a short debounce. Pick a preset to run an immediate comparison. Open Options to change the encoder or special-token policy. Click a token to reveal its UTF-8 bytes and the corresponding source codepoint span. Click the token again or press Escape to close its inspector.

The stream comparison shows the first 120 token arrivals and identifies any longer input as a preview. Reset and Step let you see pending bytes as a multibyte character assembles. Play Stream resumes from the paused position. Clear asks for a second click before it clears the editor, and Undo Clear restores the preceding text and encoder settings.

The Train tab compares two implementations on the supplied corpus. The Security tab runs its sample probes with one click. The Benchmarks tab displays the results stored in [test_metrics.json](test_metrics.json).

## Engine

- FastBasicTokenizer tracks adjacent pairs on raw bytes. FastRegexTokenizer uses the same trainer on unique regex chunks weighted by frequency. The first live occurrence determines ties just as in minbpe.
- The long-chunk encoder uses a linked heap and collapses uniform byte runs while their repeated pair has priority. The GPT-4 model keeps the original cl100k_base bytes for decoding and a separate byte permutation for encoding.
- The GPT-4 JSON model loader validates the byte permutation, merge references and special-token IDs before installing the model. Clones share read-only model data and have their own chunk caches.
- IncrementalUTF8StreamDecoder buffers incomplete UTF-8 sequences across token boundaries. An incomplete sequence at EOF emits U+FFFD. Replacement counts distinguish inserted replacements from literal U+FFFD input.

## Motion and theme

The tab indicator translates to the selected tab and retargets when selection changes mid-transition. The source highlight has stable text metrics. Options, the inspector and raw JSON share the same disclosure behavior. All CSS transitions and number animations are gated by the system reduced-motion preference. Stream playback starts on request and also supports manual stepping.

The light-dark() palette uses the system theme until the header button selects an override. The document reads a stored override before the application runs.

## Export the OpenAPI contract

```powershell
.\.venv\Scripts\python.exe backend\scripts\export_openapi.py
cd frontend
npm test
npm run build
```
