# Tinygenv1

A tiny text-to-image diffusion model that **trains and generates on your Android phone** (128x128, no server, no native libraries).

## Get the APK
1. Create a new GitHub repository and push this folder to it (branch `main`).
2. Open the **Actions** tab. The *Build Tinygenv1 APK* workflow runs on every push (or press *Run workflow*).
3. When it finishes, download `Tinygenv1.apk` from the repo's **Releases** page (easiest on a phone) or from the run's *Artifacts*.
4. Open the APK on the phone and allow "install from this source".

## Using it
- **Data**: add pictures, import a ZIP, or press *Add demo shapes*. File names become captions (`red_circle_01.png` -> "red circle"); a `captions.csv` (`filename,caption`) inside a ZIP also works.
- **Train**: press *Start training*. Loss chart and sample previews update live. Auto-saves every 100 steps.
- **Generate**: type a prompt and watch the image form from noise step by step (left: current noisy image, right: the model's guess of the final image, plus a timeline strip).
- **Feedback loop**: *Like* adds the image + prompt to the training set (counted double) and fine-tunes after every 3 likes. *Dislike* discards it. Tick *Always-on loop* to keep generating after each rating.
- **Model**: choose Fast/Balanced size, export/import `.tgv` model files.

## Architecture (efficient by design)
4x4 space-to-depth patchify (128x128x3 -> 32x32x48), dilated depthwise 3x3 + pointwise MLP blocks with FiLM conditioning on time and text, hashed word/trigram text encoder, x-prediction with rectified-flow noising, Euler sampler with classifier-free guidance, Adam + EMA. ~109k parameters (Fast) / ~220k (Balanced). Hand-written backprop in plain Java.

## Honest expectations
It is a *tiny* model trained from scratch on your data. It will learn shapes, colours and simple scenes of whatever you give it; it will not draw arbitrary things like a big pretrained model.

## Developer check (no Android needed)
`engine-test/run.sh grad` numerically verifies the backprop; `run.sh learn 800` trains on synthetic shapes and checks prompts steer the output; `run.sh speed` times both presets.
