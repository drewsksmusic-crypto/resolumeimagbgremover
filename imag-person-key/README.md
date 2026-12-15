# IMAG Person Key

An FFGL effect plugin for **Resolume Arena / Avenue (Windows)** that removes the background behind people in a live camera feed, with no green screen. It's built for IMAG: put it on your camera layer and only the DJ (and anyone else in shot) stays, so visuals can run behind them.

It runs the **Robust Video Matting** AI model through **ONNX Runtime + DirectML** on your graphics card. RVM is made for video, not webcam selfies: it handles full bodies and remembers previous frames, which keeps the matte steadier under stage lighting.

- Works on Resolume versions older than 7.28 (no built-in background removal needed)
- Any DirectX 12 GPU; tested target is NVIDIA RTX
- Controls for flickery lighting, LED walls and video feedback (see below)

---

## Getting a built plugin (no compiling on your PC)

This repo builds itself on GitHub.

1. **Make a new repository** on github.com (private is fine). Don't add a README.
2. On the empty repo page click **"uploading an existing file"**. Unzip this project on your PC, then drag **everything inside the project folder** (including the `.github` folder) into the upload box and commit.
3. Open the **Actions** tab. A "Build plugin" run starts on its own and takes about 5–10 minutes.
4. When it's green, open the run and download **IMAGPersonKey-windows-x64** at the bottom of the page.

**To share with friends:** go to **Releases → Draft a new release**, type a new tag such as `v1.0.0`, and publish. The build runs again and attaches `IMAGPersonKey-windows-x64.zip` to that release, so friends can download it without a GitHub account.

If a build fails, open the red step in the run log. Most failures come from a download that moved (NuGet or GitHub).

## Install

1. Close Arena.
2. Copy the whole **`IMAG Person Key`** folder into `Documents\Resolume Arena\Extra Effects\`. Keep the `.dll`, the `.onnx` files and the `IMAGPersonKey.Ort` folder together, as they are in the zip.
3. Start Arena. The effect appears under **Effects → IMAG Person Key**.
4. Drop it on the camera layer.

While the model loads, the camera passes through unchanged. If the AI ever fails mid-show, the plugin also passes the camera through rather than going black.

## Controls

| Control | What it does |
|---|---|
| **Output** | *Cutout* (normal use), *Mask Only* (black/white matte, handy for feeding other effects), *Setup View* (removed areas tinted red, crop lines in cyan, status light top-left). |
| **AI Model** | *Fast* (MobileNetV3) or *Quality* (ResNet50: better edges and steadier under strobes, more GPU). |
| **AI Resolution** | Size the frame is shrunk to for the AI: Low 640 px, Medium 960 px, High 1280 px wide. Higher gives finer edges at a higher cost. |
| **Threshold / Edge Softness** | Shape the matte edge. Softness 1.0 = the AI's own soft edge. Lower softness gives a harder cut, and threshold moves where the cut sits. |
| **Grow / Shrink** | Expand or erode the matte by a few pixels (removes halos, or recovers lost hair or fingers). |
| **Stability** | Smooths the matte over time. Raise it if it flickers with the lights; too high makes fast moves smear. |
| **People** | *All People*, *Largest Person*, *Largest Two*, or *Track Subject* (locks on to one person and follows them, even if someone bigger appears, e.g. on the LED wall). |
| **Min Person Size %** | Ignores detected "people" smaller than this share of the frame (specks, distant crowd, small copies on screens). |
| **Crop Left/Right/Top/Bottom + Feather** | Garbage matte: always removes that strip of the frame, whatever the AI thinks. The reliable fix for a locked-off camera. |
| **Invert** | Keeps the background and removes the people. |
| **Low Latency** | On (default): the matte is about **1 frame** behind the video. Off: about 2 frames, but it never makes Resolume wait on the GPU. Turn it off if Arena's FPS drops. |
| **Reset AI** | Clears the AI's memory of previous frames. Use it after a hard cut or a big lighting change if the matte gets stuck. |

### Status light (Setup View)
🟡 loading · 🟢 running on GPU · 🟠 running on CPU (slow: the GPU path failed) · 🔴 failed

Details are written to Resolume's log, on lines starting with `IMAG Person Key:`.

## LED walls and video feedback

When the camera sees the LED wall showing the DJ, the AI may treat the screen as more people, and the feedback loop repeats it. Try these in order:

1. **Garbage matte.** If the camera is locked off, crop out the wall area with Crop Left/Right/Top/Bottom. This is guaranteed.
2. **Track Subject.** Start the effect while the DJ is the main person in frame. It sticks to them and ignores new "people" that don't overlap them, even huge ones on the wall.
3. **Min Person Size %.** Removes small copies.
4. Up close, LED walls are coarse and pixelated, and the AI often won't treat them as people at all. Check in Setup View with the wall running.

Limits: if the DJ physically overlaps the wall's image of them in the camera's view, the AI sees one merged shape. Crop or framing is the answer there.

## Notes and limits

- **Windows only.** FFGL on Mac would need a CoreML build of the engine.
- **DirectML vs CUDA:** DirectML was chosen because it ships as a few DLLs and works on any DX12 card. A CUDA/TensorRT build could be faster on RTX cards but needs about 1 GB of NVIDIA libraries per machine.
- Each instance of the effect runs its own copy of the model. Two cameras means double the GPU work.
- Resolume 7.28+ loads its own ONNX Runtime. This plugin keeps a private copy in `IMAGPersonKey.Ort` (a Windows side-by-side assembly, the method Resolume recommends) so the two don't clash.

## Building locally (optional)

Requirements: Visual Studio 2022, CMake 3.20+. Run the same downloads as `.github/workflows/build.yml` into `third_party/`, then:

```
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

`tests/` has unit tests for the matte post-processing, a CPU benchmark for the engine, and a headless Linux FFGL host that loads the real plugin binary (used during development).

## License

GPL-3.0, because it bundles the Robust Video Matting models (GPL-3.0, © Shanchuan Lin et al.). If you share the plugin, share this source with it. ONNX Runtime (MIT), DirectML (Microsoft redistributable license) and the FFGL SDK keep their own licenses, which are copied into the `licenses` folder of the build.
