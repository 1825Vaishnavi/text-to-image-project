# Text to Image Generation with Stable Diffusion and CLIP

IE7615 Generative AI course project. We generate images from natural language captions with pretrained Stable Diffusion models (v1.4, v1.5 and SDXL) and evaluate them on a cleaned subset of the Flickr30k dataset. No model weights are trained or changed: we only vary inference settings and compare models on prompt alignment, realism and speed. The project ends with a live demo that compares SD v1.5 and SDXL on any prompt.

## Team

| Members |
| --- |
| Vaishnavi Gajarla |
| Pranathi Bombay |
| Varaalakshime Vigneswara Pandiarajan |
| Nikhil Bharadwaj Yellapragada |

## Dataset

* **Source:** Flickr30k from Hugging Face (`AminDehnavi/flickr30k`)
* **Subset:** 2,000 cleaned image caption pairs
* **Cleaning:** lowercase captions, trim and collapse spaces, remove captions under 4 words, one caption per image, remove duplicates
* **Images:** converted to RGB and resized to 512 x 512 with padding in Milestone 1. From Milestone 3 on, real photos are center cropped instead, because generated images never contain padding bars and FID would count them as a difference.
* **Validation:** 2,000 rows, 0 missing captions, 0 duplicate captions

## Models

| Component | Model |
| --- | --- |
| Image generation | Stable Diffusion v1.5 (`runwayml/stable-diffusion-v1-5`) |
| Text embeddings | CLIP ViT B/32 (`openai/clip-vit-base-patch32`) |
| Text conditioning (Milestone 2) | CLIP ViT-L/14 text encoder built into Stable Diffusion v1.5 |
| Image to text scoring (Milestone 2 onward) | CLIP ViT B/32 (`openai/clip-vit-base-patch32`) |
| Model comparison (Milestone 3) | Stable Diffusion v1.4 (`CompVis/stable-diffusion-v1-4`) and Stable Diffusion XL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0`, with the `madebyollin/sdxl-vae-fp16-fix` decoder) |
| Evaluation metrics (Milestone 3) | FID, KID and Inception Score (torchmetrics, Inception v3 features) and CLIP score (CLIP ViT B/32) |
| Live demo (Milestone 4) | SD v1.5 and SDXL side by side in a Gradio web interface |

**Environment:** PyTorch, Diffusers, Transformers and Accelerate on Google Colab with a Tesla T4 GPU.

**Milestone 3 environment:** the final evaluation ran on an NVIDIA RTX 5090 (32 GB) on Vast.ai, with PyTorch 2.14.1 and CUDA 13.2.

**Milestone 4 environment:** the demo and the unseen prompt test run on a Google Colab Tesla T4. Both models fit in memory together (about 9.8 GB).

## Milestone 1 Results

* Cleaned 2,000 image caption pairs and saved them to `captions_clean.csv`
* Encoded all 2,000 captions into CLIP embeddings with shape (2000, 512)
* Tested similarity search: the query "a dog playing outside" returned 3 relevant dog captions
* Generated 5 sample images from text prompts (30 inference steps, guidance scale 7.5)

| No. | Prompt | Image |
| --- | --- | --- |
| 1 | a dog running through a green field | [sample_1.png](outputs/samples/sample_1.png) |
| 2 | a red car parked beside a building | [sample_2.png](outputs/samples/sample_2.png) |
| 3 | a child playing with a colorful ball | [sample_3.png](outputs/samples/sample_3.png) |
| 4 | a cat sleeping on a sofa | [sample_4.png](outputs/samples/sample_4.png) |
| 5 | a beautiful sunset over the ocean | [sample_5.png](outputs/samples/sample_5.png) |

## Milestone 2 Results

Notebook: `notebooks/IE7615_Milestone2.ipynb`. Outputs: `outputs/milestone2/`.

* Connected the CLIP ViT-L/14 text encoder to Stable Diffusion v1.5 by encoding prompts ourselves and passing the embeddings (1 x 77 x 768) to the UNet through cross attention. The embeddings match the pipeline's own encoding of the same text.
* Ran baseline conditional generation and tuned classifier free guidance, the sampler, the noise level spacing (Karras sigmas) and the number of steps
* Tested every setting on 5 Flickr30k captions with 3 seeds each (42, 7, 123), 210 unique images in total
* Scored every image with a CLIP score (cosine similarity between image and prompt x 100, using CLIP ViT B/32)
* Logged every run (settings, time and CLIP score) to [experiment_log.csv](outputs/milestone2/experiment_log.csv)

| Experiment | Settings tested | Mean CLIP score |
| --- | --- | --- |
| Baseline (PNDM, 30 steps, CFG 7.5) | 5 captions x 3 seeds | 31.32 to 32.99 per caption |
| Guidance scale | 1.0, 3.0, 5.0, 7.5, 10.0, 15.0 | 26.31 to 33.11, best at 10.0 |
| Sampler (30 steps) | PNDM, DDIM, Euler, Euler Karras, DPM++, DPM++ Karras | 32.30 to 33.30 |
| Steps (DPM++) | 10, 20, 30, 50 | 32.94 to 33.36, at 2.1 to 9.4 seconds per image |

Main findings:

* **Guidance has the largest effect.** Without guidance (CFG 1.0) the images barely follow the text. Scores peak at CFG 10, and above that colors become harsher.
* **The sampler matters little at 30 steps.** All six are within 1 point of each other, which is smaller than the variation between seeds. Karras sigmas made no measurable difference.
* **20 steps is the best trade-off.** It looks as good as 30 or 50 steps at less than half the time of 50.
* **The images get the scene right but often miss details** in the longer captions, such as clothing colors, actions and small objects.
* **Best setting:** DPM++, 20 steps, CFG 7.5 to 10.

| Output | Contents |
| --- | --- |
| [early_samples/](outputs/milestone2/early_samples) | The 10 early samples, the 2 best images by CLIP score for each caption |
| [early_samples_grid.png](outputs/milestone2/early_samples_grid.png) | The 10 early samples in one grid |
| [grid_baseline.png](outputs/milestone2/grid_baseline.png), [grid_cfg.png](outputs/milestone2/grid_cfg.png), [grid_scheduler.png](outputs/milestone2/grid_scheduler.png), [grid_steps.png](outputs/milestone2/grid_steps.png) | Image grids for each experiment |
| [metrics.png](outputs/milestone2/metrics.png) | CLIP score vs guidance, by sampler and by number of steps |
| [experiment_log.csv](outputs/milestone2/experiment_log.csv) | One row per generated image with its settings, time and CLIP score |

## Milestone 3 Results

Notebook: `notebooks/IE7615_Milestone3_Evaluation.ipynb`. Outputs: `outputs/milestone3/`.

* Evaluated our pipeline with FID, KID, Inception Score and CLIP score. The first 500 cleaned captions are the prompts, and the next 500 Flickr30k photos are a separate reference set that the generated images are compared against.
* Compared 10 configurations: the Milestone 1 and 2 baseline, the tuned setting from Milestone 2, five guidance scales (3, 5, 7.5, 10, 12), the penultimate CLIP layer (clip skip), a negative prompt, SD v1.4 and SDXL
* Generated 3,000 images in total. Each prompt has its own fixed seed (42 plus the prompt index), shared by every configuration, so differences come from the settings alone.
* Measured a noise floor (FID and KID between the 500 evaluation photos and the 500 reference photos) to see which differences are real. At 100 images the noise floor was FID 230.7, too high for FID to separate configurations, so the key configurations were evaluated on all 500 prompts, where the noise floor drops to 107.7

Key configurations, 500 prompts:

| Config | FID (lower is better) | KID x1000 (lower is better) | Inception Score | CLIP score (higher is better) | Seconds per image (RTX 5090) |
| --- | --- | --- | --- | --- | --- |
| Real vs real noise floor | 107.70 | 0.02 | 16.83 | | |
| SD v1.5, CFG 3 | 110.53 | 3.32 | 15.50 | 31.98 | 0.38 |
| SD v1.5 baseline (PNDM, 30 steps, CFG 7.5) | 112.71 | 7.01 | 16.82 | 33.14 | 0.51 |
| SD v1.5 tuned (DPM++, 20 steps, CFG 7.5) | 113.53 | 9.31 | 16.88 | 33.15 | 0.38 |
| SD v1.5, CFG 10 | 115.60 | 10.87 | 15.67 | 33.28 | 0.38 |
| SDXL (DPM++, 25 steps, CFG 7.5) | 115.41 | 10.14 | 17.69 | 34.20 | 2.69 |

All 10 configurations on the first 100 prompts are in [table1_results_n100.csv](outputs/milestone3/table1_results_n100.csv).

Main findings:

* **Guidance trades prompt alignment against realism.** Raising the guidance scale from 3 to 10 raised the CLIP score from 31.98 to 33.28, while FID rose from 110.53 to 115.60 and KID from 3.32 to 10.87. FID and KID agree on the order.
* **The tuned setting from Milestone 2 is a speed win, not a quality win.** It matches the baseline's CLIP score (33.15 vs 33.14) and is about 25% faster, but the baseline is slightly more realistic.
* **SDXL follows prompts best and looks better,** with the highest CLIP score (34.20) and Inception Score (17.69), and more natural faces, poses and lighting. But its FID and KID are no better than SD v1.5, because it often renders captions as illustrations, vintage sepia photos or poster art, while Flickr30k contains casual photos. It is also about 7 times slower than tuned SD v1.5.
* **Clip skip, a generic negative prompt and SD v1.4 did not help.** Clip skip and the negative prompt lowered the CLIP score (32.21 vs 33.32) and raised KID. SD v1.4 and v1.5 performed about the same.
* **FID needs enough images.** With 100 images FID could not separate any configuration from the noise floor, while KID stayed reliable. With 500 images FID became meaningful.
* **CLIP score misses some errors.** It rewards illustrations and misspelled text, and does not check actions or spatial relations, so we also inspected images by eye.
* **Best setting overall:** SD v1.5 with DPM++, 20 steps and CFG 7.5 to 10 for speed and balance, and SDXL for the best prompt alignment and visual quality.

| Output | Contents |
| --- | --- |
| [table1_results_n100.csv](outputs/milestone3/table1_results_n100.csv) | All 10 configurations on the first 100 prompts |
| [table1b_results_n500.csv](outputs/milestone3/table1b_results_n500.csv) | Key configurations and SDXL on all 500 prompts |
| [table2_qualitative.csv](outputs/milestone3/table2_qualitative.csv) | Template for the qualitative prompt vs image check (filled in inside the notebook) |
| [per_image_clip_scores.csv](outputs/milestone3/per_image_clip_scores.csv) | CLIP score for every generated and real image |
| [plot_metrics_n100.png](outputs/milestone3/plot_metrics_n100.png), [plot_metrics_n500.png](outputs/milestone3/plot_metrics_n500.png) | FID, KID, Inception Score and CLIP score for every configuration, with the noise floor |
| [plot_guidance_sensitivity.png](outputs/milestone3/plot_guidance_sensitivity.png), [plot_cfg_tradeoff.png](outputs/milestone3/plot_cfg_tradeoff.png) | Guidance scale sensitivity and the alignment vs realism trade-off |
| [plot_embedding_negprompt_model.png](outputs/milestone3/plot_embedding_negprompt_model.png) | Clip skip, negative prompt and model comparison |
| [plot_clip_distribution.png](outputs/milestone3/plot_clip_distribution.png) | Distribution of CLIP scores per configuration |
| [qualitative_comparison.png](outputs/milestone3/qualitative_comparison.png) | Four prompts across the real photo and all 10 configurations |
| [best_worst_alignment_sd15_tuned.png](outputs/milestone3/best_worst_alignment_sd15_tuned.png), [best_worst_alignment_sdxl.png](outputs/milestone3/best_worst_alignment_sdxl.png) | Best and worst aligned images for tuned SD v1.5 and SDXL |
| [gallery/](outputs/milestone3/gallery) | The first 20 prompts generated by SDXL (`sdxl/`) and tuned SD v1.5 (`sd15_tuned/`), for side by side comparison |
| [eval_set.csv](outputs/milestone3/eval_set.csv), [ref_set.csv](outputs/milestone3/ref_set.csv) | The 500 evaluation captions and the 500 reference photos |
| [timing.json](outputs/milestone3/timing.json) | Seconds per image for each configuration |

## Milestone 4 Results

Notebook: `notebooks/IE7615_Demo_v2.ipynb`. Outputs: `outputs/milestone4/`.

Following the Milestone 3 feedback, we tested both final models on prompts that are not from Flickr30k, with several seeds per prompt, and built a live demo that compares SD v1.5 and SDXL on any prompt.

**Final settings**

| Model | Sampler | Steps | Guidance | Negative prompt |
| --- | --- | --- | --- | --- |
| SD v1.5 | DPM++ | 20 | 7.5 | none |
| SDXL | DPM++ | 25 | 7.5 | illustration, cartoon, drawing, painting, poster, sepia, black and white, monochrome, text, watermark |

The SDXL negative prompt targets the style drift seen in Milestone 3. It reduces drift on some prompts but does not remove it, and we have not measured its effect on FID or KID.

**Unseen prompt test**

* 12 new prompts covering simple scenes, objects, people and actions, lighting, counting, attributes, a spatial relation, text in an image, an unusual combination and a viewpoint
* 3 seeds per prompt (42, 7, 123) for each model, 72 images in total, on a Colab T4
* Each image was scored with CLIP and checked by eye for whether it followed the prompt

| | SD v1.5 | SDXL |
| --- | --- | --- |
| Mean CLIP score | 33.42 | 34.37 |
| Mean seed to seed spread in CLIP (lower is more consistent) | 3.92 | 1.82 |
| Seconds per image (T4) | about 3.5 | about 24 |
| Images that followed the prompt | 21 of 36 | 30 of 36 |

Main findings:

* **SDXL follows prompts more reliably.** It drew the open book next to the coffee in all 3 seeds (SD v1.5 in none), spelled the OPEN sign in all 3 (SD v1.5 in none), and put the astronaut on a horse in all 3 (SD v1.5 in 1).
* **SDXL is more consistent across seeds,** with about half the seed to seed spread in CLIP score.
* **Both models fail at counting and spatial relations.** "Three apples on a white plate" gave 2, 4 or 5 apples, and "a red cube on top of a blue sphere" failed in all 3 seeds for both models.
* **CLIP score does not catch these failures.** The cube and sphere prompt still scored about 33.7 on average.
* **Final choice:** SDXL for prompt alignment and consistency, and SD v1.5 with DPM++ at 20 steps when speed matters, since SDXL is about 7 times slower.

**Live demo**

* Gradio web interface with a prompt box, a model choice (SDXL, SD v1.5 or both side by side), sliders for guidance and steps, a seed field and a negative prompt box for SDXL
* Each result shows the image, its CLIP score and the generation time

| Output | Contents |
| --- | --- |
| [unseen_test_scores.csv](outputs/milestone4/unseen_test_scores.csv) | CLIP score and time for every image |
| [unseen_test_per_prompt.csv](outputs/milestone4/unseen_test_per_prompt.csv), [unseen_test_summary.csv](outputs/milestone4/unseen_test_summary.csv) | Per prompt and per model summaries |
| [unseen_test_correctness.csv](outputs/milestone4/unseen_test_correctness.csv) | Images that followed the prompt, out of 3 seeds, per prompt and model |
| [unseen_grid_1.png](outputs/milestone4/unseen_grid_1.png), [unseen_grid_2.png](outputs/milestone4/unseen_grid_2.png) | All 72 images, 6 prompts per grid |
| [IE7615_Group10_FinalReport.pdf](IE7615_Group10_FinalReport.pdf) | Final report |
| [Deep_Learning_Group10_Final.pptx](Deep_Learning_Group10_Final.pptx) | Final presentation |

## Repository Structure

```
text-to-image-project/
├── notebooks/
│   └── IE7615_Text_to_Image_Project.ipynb   # full Milestone 1 notebook
├── outputs/
│   └── samples/                             # 5 generated images + sample_prompts.csv
├── data/                                    # processed data (images not uploaded, too large)
├── requirements.txt
├── proposal.pdf
└── README.md
```

Added in Milestone 2:

```
text-to-image-project/
├── notebooks/
│   └── IE7615_Milestone2.ipynb              # Milestone 2 experiments
└── outputs/
    └── milestone2/
        ├── early_samples/                   # 10 early samples
        ├── early_samples_grid.png
        ├── grid_baseline.png, grid_cfg.png, grid_scheduler.png, grid_steps.png
        ├── metrics.png
        └── experiment_log.csv
```

Added in Milestone 3:

```
text-to-image-project/
├── notebooks/
│   └── IE7615_Milestone3_Evaluation.ipynb   # Milestone 3 evaluation and draft report
└── outputs/
    └── milestone3/
        ├── gallery/
        │   ├── sdxl/                        # 20 SDXL images
        │   └── sd15_tuned/                  # the same 20 prompts with tuned SD v1.5
        ├── table1_results_n100.csv, table1b_results_n500.csv, table2_qualitative.csv
        ├── results_table_n100.csv, results_table_n500.csv, per_image_clip_scores.csv
        ├── plot_metrics_n100.png, plot_metrics_n500.png
        ├── plot_guidance_sensitivity.png, plot_cfg_tradeoff.png
        ├── plot_embedding_negprompt_model.png, plot_clip_distribution.png
        ├── qualitative_comparison.png
        ├── best_worst_alignment_sd15_tuned.png, best_worst_alignment_sdxl.png
        ├── eval_set.csv, ref_set.csv
        └── timing.json
```

Added in Milestone 4:

```
text-to-image-project/
├── notebooks/
│   └── IE7615_Demo_v2.ipynb                 # live demo and unseen prompt test
├── outputs/
│   └── milestone4/
│       ├── unseen_test_scores.csv, unseen_test_per_prompt.csv, unseen_test_summary.csv
│       ├── unseen_test_correctness.csv
│       └── unseen_grid_1.png, unseen_grid_2.png
├── IE7615_Group10_FinalReport.pdf
└── Deep_Learning_Group10_Final.pptx
```

## How to Run

1. Open `notebooks/IE7615_Text_to_Image_Project.ipynb` in Google Colab.
2. Go to Runtime, then Change runtime type, and select a T4 GPU.
3. Run all cells. The notebook mounts Google Drive, downloads the dataset, cleans it, builds the embeddings and generates the sample images.

**Milestone 2**

1. Make sure `captions_clean.csv` from Milestone 1 is in `My Drive/IE7615_Project/`.
2. Open `notebooks/IE7615_Milestone2.ipynb` in Google Colab and select a T4 GPU.
3. Run all cells. The full run generates about 210 images in roughly 20 to 25 minutes and saves everything to `My Drive/IE7615_Project/milestone2_outputs/`.

**Milestone 3**

1. Open `notebooks/IE7615_Milestone3_Evaluation.ipynb` on a GPU with at least 24 GB of memory. We used an NVIDIA RTX 5090 on Vast.ai; SDXL at 500 prompts is too slow for a Colab T4.
2. Run the install cell, restart the kernel, then run all cells. The notebook builds its own evaluation set from Flickr30k, so it does not need any files from earlier milestones.
3. The full run generates 3,000 images in about 1 hour on an RTX 5090. Results are saved to `IE7615_Project/milestone3_eval/` (in Google Drive on Colab, or a local folder elsewhere), and the last cell zips the tables and plots for download.

**Milestone 4 (demo)**

1. Open `notebooks/IE7615_Demo_v2.ipynb` in Google Colab and select a T4 GPU.
2. Run the install cell and the cell that loads both models (about 8 to 10 minutes). If memory runs short, set `LOW_MEMORY = True` in that cell.
3. Option 1 generates one image with one model, and Option 2 shows both models side by side for one prompt.
4. Option 3 runs the unseen prompt test (72 images, about 15 minutes on a T4) and zips the results. Finished images are skipped if it is run again.
5. Option 4 starts the Gradio web interface and prints a public link. If the page loses its connection, refresh it or run the cell again for a new link.

## Future Work

* Evaluate compositional prompts (counting, spatial relations, text) with a benchmark such as T2I-CompBench, with several seeds per prompt
* Tune SDXL properly: sweep guidance and steps, and measure whether the negative prompt against illustration styles improves FID and KID
* Fine tune SD v1.5 on our 2,000 pair subset, for example with LoRA, and evaluate it with the Milestone 3 protocol
* Check bias and misleading imagery with the safety checker turned back on
