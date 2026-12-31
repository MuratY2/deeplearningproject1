# Recovering the Prompt and the Seed of a Stable Diffusion Image from the Image Alone

Code of the course project by Murat Yazgan (Deep Learning Course Project 2026).

Given one image made with Stable Diffusion 1.4, the method recovers

1. **a prompt**: Qwen3-VL-4B, fine-tuned with LoRA on 5,000 pairs of image and user prompt, writes more like users; a plain
   description by the same model before the fine-tuning follows them;
2. **the seed**: a small convolutional network (254,164 weights) reads the start noise from the image, and a search over all 2^32
   seeds finds the one that makes this noise;

and then renders 16 such prompts from the seed and keeps the closest image.

## Reproduce the results of the paper (CPU, about 12 minutes, no account needed)

`results/` holds the prompts and scores of every test image. One command computes the tables and all intervals from them again and
writes every number of the paper into `generated/`:

```bash
git clone https://github.com/MuratY2/deeplearningproject1 && cd deeplearningproject1
pip install torch --index-url https://download.pytorch.org/whl/cpu   # only on a computer without a graphics card
pip install -e ".[reproduce]"
bash reproduce_paper.sh results
```

| In the paper | Command in `reproduce_paper.sh` | Reads |
|---|---|---|
| Table II, Section V-A (words, 700 images) | `promptrec.analysis.word_match` | `results/writers/prompts`, `rows.json` |
| Section V-B (seeds) | `promptrec.experiments.paper_numbers` | `results/seed_reader` |
| Table III, upper part, Section V-C (PromptMiner's search, 42 images) | `promptrec.experiments.seed_test report` | `results/arms42` |
| Table III, lower part, Section V-D (ablation, 700 images) | `promptrec.experiments.writers report` | `results/writers/scores` |
| Section V-E and VI, single values of older runs | `results/records.json` | typed in, with their source |

## Demo: find the seed of an image (CPU, about a minute)

`results/example/` holds an image of DiffusionDB. The search finds its seed, 1765003135, from the image alone (needs gcc; downloads the
image encoder of Stable Diffusion, 170 MB):

```bash
python -m promptrec.gen.seed_search results/example/rain.png --config configs/seed_search_network.yaml \
    --reader results/seed_reader/noise_reader.pt --out seeds.json
```

It works for 512 x 512 images of Stable Diffusion 1.x whose start noise was made on a graphics card.

Notebooks 20, 21 and 25 are demos of an earlier version of the method (without the seed, with other generators), not of the paper's.

## Run the steps themselves (GPU)

The images come from the public dataset [DiffusionDB](https://huggingface.co/datasets/poloclub/diffusiondb); `data/selection/` lists
the ones used for training, validation and test. Every step has its settings in `configs/` and a thin notebook for Colab or Kaggle.

| Step | Settings | Notebook or command | Time |
|---|---|---|---|
| Select and download the data | `configs/data.yaml` | `notebooks/00_prepare_data` | CPU |
| Render the training images | `configs/turbo_pairs.yaml` | `notebooks/14_turbo_pairs` | T4 |
| Fine-tune the prompt model | `configs/train_turbo.yaml` | `notebooks/15_train_turbo` | 1 h, T4 |
| Train the noise network | `configs/noise_reader.yaml` | `python -m promptrec.train.noise_reader` | 3 h, CPU |
| Fine-tune the single model for both parts | `configs/whole_prompt.yaml`, `configs/train_whole.yaml` | `notebooks/29_whole_prompt` | 2 h, two T4 |
| The ablation on 700 images | `configs/writers.yaml` | `notebooks/28_writers` | about 22 h, two T4 |
| Comparison with PromptMiner's search | `configs/seed_test.yaml` | `python -m promptrec.experiments.seed_test compare` | GPU |

The noise network is in this repository (`results/seed_reader/noise_reader.pt`). The LoRA weights of the prompt model and the rendered
images are not; the notebooks read and write them in the Hugging Face repositories named in `configs/hub.yaml`, which you replace by
your own. The first cell of every notebook asks for two secrets, `HF_TOKEN` and `GITHUB_TOKEN`.

## Layout

`src/promptrec/` code, `configs/` settings (no numbers in the code), `tests/` CPU tests (`pytest`), `notebooks/` one step each,
`results/` stored prompts and scores (the prompts come from users of DiffusionDB and from the models, unfiltered).

## What is ours and what is not

Ready-made: Qwen3-VL-4B, Stable Diffusion, SDXL-Turbo, CLIP, DINOv2, DreamSim, LPIPS, the dataset, and PromptMiner's search phase,
which `src/promptrec/` contains as our own port for the comparison. Ours: the two trained networks, the seed search, the method and all
tests.
