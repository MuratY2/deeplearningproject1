"""Web page for the live demo (Gradio) on top of LiveDemo. Settings: configs/demo_app.yaml.

    python -m promptrec.experiments.demo_app --config configs/demo_app.yaml

Loads the models once (LiveDemo), then serves a page with two buttons:
  "Recover the prompt"         LiveDemo.run on the uploaded picture with the chosen number of renders and the search
                               kind of live_demo.yaml; shows the returned prompt in an editable text box, the closest
                               render, its CLIP similarity, the seconds and the audience sheet. The returned prompt is
                               the closest render's, except for a race with more renders than k: there it is the race's
                               mean pick, and the message says so and names the closest render's prompt if it differs.
                               Every run is saved with LiveDemo.save.
  "Generate with this prompt"  LiveDemo.render_prompt with the text box's prompt on a new evaluation seed of the
                               picture: derive_seed(eval, image key, i), i = generate.first_index, then one more per
                               click; it starts again at first_index for another picture or a new browser session.
                               Every call is logged (JSON and PNG).
One request runs at a time: both buttons share one queue group with concurrency 1, later requests wait. Both handlers
also hold DemoApp.lock throughout; the site of our own (demo_site) runs its requests under the same
lock, so the page and the site never use the models at the same time.

The handlers (DemoApp.recover, DemoApp.generate) take and return plain Python values and do not need gradio; only
`build` and `serve` import it (pip install -e ".[demo]").
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from promptrec.experiments import live_demo as ld
from promptrec.experiments.rank_test import _atomic_save_png, _atomic_write_json
from promptrec.seeds import derive_seed

log = logging.getLogger("promptrec.demo_app")
CONFIG = "configs/demo_app.yaml"
CONCURRENCY = 1             # one request at a time: the models are not safe for concurrent use (not a setting)
QUEUE_GROUP = "models"      # both buttons are in this concurrency group, so they never run at the same time
SEED_PURPOSE = "eval"       # as run_seeds' fresh seed: new seeds of a prompt, never search seeds


def load_app_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    first = cfg["generate"]["first_index"]
    if isinstance(first, bool) or not isinstance(first, int) or first < 1:
        raise ValueError(f"generate.first_index must be a whole number >= 1 (0 is the run's fresh seed), not {first!r}")
    if not isinstance(cfg["queue"]["max_size"], int) or cfg["queue"]["max_size"] < 1:
        raise ValueError(f"queue.max_size must be a whole number >= 1, not {cfg['queue']['max_size']!r}")
    return cfg


def renders_slider(demo_cfg: dict) -> dict:
    """The slider of the render budget: from k to max_renders, starting at the config's renders."""
    return {"minimum": demo_cfg["k"], "maximum": demo_cfg["max_renders"], "value": demo_cfg["renders"]}


def page_spec(cfg: dict, demo_cfg: dict) -> dict:
    """Every text and number the page shows before a request, as plain values (used by `build`)."""
    t = cfg["texts"]
    return {"title": t["title"], "intro": t["intro"], "analytics": bool(cfg["analytics"]), "format": cfg["images"]["format"],
            "sources": list(cfg["images"]["sources"]),
            "prompt_lines": cfg["prompt_lines"],
            "labels": {k: t[k] for k in ("image", "renders", "renders_info", "recover", "prompt", "best", "score", "seconds",
                                         "sheet", "generate", "generated", "generated_score", "generated_seed", "status")},
            "slider": renders_slider(demo_cfg)}


def launch_kwargs(cfg: dict) -> dict:
    s = cfg["server"]
    return {"share": bool(s["share"]), "server_name": s["name"], "server_port": s["port"], "max_file_size": s["max_file_size"]}


def queue_kwargs(cfg: dict) -> dict:
    # api_open False: requests cannot skip the queue through the REST routes
    return {"max_size": cfg["queue"]["max_size"], "default_concurrency_limit": CONCURRENCY, "api_open": False}


def _whole(x):
    """A slider value (int or a float like 8.0) as int; anything else is returned unchanged for check_renders."""
    return int(x) if isinstance(x, float) and x.is_integer() else x


class DemoApp:
    """The request handlers. `demo` is a LiveDemo (or a fake with the same methods and attributes cfg, seed_cfg)."""

    def __init__(self, cfg: dict, demo):
        self.cfg, self.demo = cfg, demo
        self.texts = cfg["texts"]
        out = cfg["output"]
        self.root = Path(out["dir"])
        self.runs_dir, self.gen_dir = self.root / out["recover"], self.root / out["generate"]
        self.push = bool(out["push"])
        self.first_index = cfg["generate"]["first_index"]
        self.digits = cfg["digits"]
        # held for the whole of each request (models, files, upload), as the queue's concurrency 1 did alone before;
        # re-entrant, so a caller that holds it already (demo_site's worker) can call recover and generate
        self.lock = threading.RLock()

    def image_key(self, image) -> str:
        """The key LiveDemo.run gives this picture (after the same input preparation)."""
        c = self.demo.cfg
        return ld.image_key(ld.fit_input(image, c["input_max_side"]), c["seeds"]["key_chars"])

    def _push(self) -> str | None:
        """Uploads the output folder if the config says so; returns an error message or None."""
        if not self.push:
            return None
        try:
            self.demo.push(self.root)
        except Exception as e:                                  # the page keeps running; the files stay here
            log.exception("upload to the Hub failed")
            return self.texts["push_failed"].format(error=e)
        return None

    def recover(self, image, renders, on_event=None) -> dict:
        """One run. Returns prompt, best (PIL), score, seconds, sheet (PIL), message, folder and result (LiveDemo.run's
        dict); on a problem only message. `on_event` is passed to LiveDemo.run (progress steps) when given.
        Holds `lock` throughout."""
        with self.lock:
            return self._recover(image, renders, on_event)

    def _recover(self, image, renders, on_event) -> dict:
        if image is None:
            return {"message": self.texts["no_image"]}
        try:
            extra = {} if on_event is None else {"on_event": on_event}
            result = self.demo.run(image, renders=_whole(renders), **extra)
            folder = self.demo.save(result, self.runs_dir)
            sheet = self.demo.sheet(result)
        except Exception as e:                                  # shown on the page; the traceback goes to the log
            log.exception("recover failed")
            return {"message": self.texts["failed"].format(error=e)}
        seconds = round(sum(result["seconds"].values()), self.digits["seconds"])
        prompt, best = result["fresh"]["prompt"], result["best"]
        same = prompt == best["prompt"]
        if result["fresh"]["pick"] == "mean_pick":              # a race beyond the first renders: the prompt is its mean pick
            text = self.texts["recovered_mean" if same else "recovered_mean_other"]
            message = text.format(renders=result["renders"], seconds=seconds, best_prompt=best["prompt"],
                                  pick_renders=result["search"]["mean_pick"]["renders"], seed_index=best["seed_index"])
        elif same:                                              # the prompt of the closest render
            message = self.texts["recovered"].format(renders=result["renders"], seconds=seconds)
        else:
            message = self.texts["recovered_other"].format(renders=result["renders"], seconds=seconds, best_prompt=best["prompt"])
        pushed = self._push()
        if pushed:
            message = f"{message}\n\n{pushed}"
        log.info("recover: %s saved in %s", ld.summary(result), folder)
        return {"prompt": prompt, "best": result["images"]["best"], "score": round(best["score"], self.digits["score"]),
                "seconds": seconds, "sheet": sheet, "message": message, "folder": str(folder), "result": result}

    def generate(self, image, prompt, state: dict | None) -> tuple[dict, dict | None]:
        """The text box's prompt on the next evaluation seed of this picture. `state` is {"key", "next"} of the
        browser session (None at first). Returns (out, new state): out has image (PIL), score, seed, index, seconds,
        message, files; on a problem only message, and the state is unchanged. Holds `lock` throughout."""
        with self.lock:
            return self._generate(image, prompt, state)

    def _generate(self, image, prompt, state: dict | None) -> tuple[dict, dict | None]:
        if image is None:
            return {"message": self.texts["no_image"]}, state
        if not isinstance(prompt, str) or not prompt.strip():
            return {"message": self.texts["no_prompt"]}, state
        prompt = prompt.strip()
        try:
            key = self.image_key(image)
            index = state["next"] if state and state.get("key") == key else self.first_index
            seed = derive_seed(self.demo.seed_cfg, SEED_PURPOSE, key, index)
            out = self.demo.render_prompt(image, prompt, seed)
            if out["image_key"] != key:
                raise RuntimeError(f"image key {out['image_key']} of the render differs from {key}")
            files = self._log_generate(key, index, out)
        except Exception as e:
            log.exception("generate failed")
            return {"message": self.texts["failed"].format(error=e)}, state
        seconds = round(out["seconds"], self.digits["seconds"])
        message = self.texts["generated_done"].format(seed=seed, index=index, seconds=seconds)
        pushed = self._push()
        if pushed:
            message = f"{message}\n\n{pushed}"
        return ({"image": out["image"], "score": round(out["score"], self.digits["score"]), "seed": seed, "index": index,
                 "seconds": seconds, "message": message, "files": files},
                {"key": key, "next": index + 1})

    def _log_generate(self, key: str, index: int, out: dict) -> list[str]:
        """<gen_dir>/<key>/<index>_<UTC time>.json and .png (the time keeps calls of other sessions apart)."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        base = self.gen_dir / key / f"{index}_{stamp}"
        record = {"image_key": key, "seed_purpose": SEED_PURPOSE, "seed_index": index, "seed": out["seed"],
                  "prompt": out["prompt"], "score": out["score"], "seconds": out["seconds"], "generator": out["generator"],
                  "time_utc": stamp}
        png, js = base.with_suffix(".png"), base.with_suffix(".json")
        _atomic_save_png(out["image"], png)
        _atomic_write_json(js, record)
        return [str(js), str(png)]


# --------------------------------------------------------------------------
# the page (needs gradio)

def build(cfg: dict, app: DemoApp):
    """The Gradio page with its queue (not launched)."""
    import gradio as gr
    p = page_spec(cfg, app.demo.cfg)
    lab, fmt = p["labels"], p["format"]

    def get(out: dict, name: str):
        return out[name] if name in out else gr.skip()      # a failed request leaves the shown values as they are

    def on_recover(image, renders):
        out = app.recover(image, renders)
        return tuple(get(out, n) for n in ("prompt", "best", "score", "seconds", "sheet")) + (out["message"],)

    def on_generate(image, prompt, state):
        out, state = app.generate(image, prompt, state)
        seed = str(out["seed"]) if "seed" in out else gr.skip()  # as text: a 63-bit seed does not fit a browser number
        return get(out, "image"), get(out, "score"), seed, out["message"], state

    with gr.Blocks(title=p["title"], analytics_enabled=p["analytics"]) as page:
        gr.Markdown(f"# {p['title']}\n\n{p['intro']}")
        state = gr.State(None)
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", image_mode="RGB", sources=p["sources"], label=lab["image"], format=fmt)
                renders = gr.Slider(**p["slider"], step=1, precision=0, label=lab["renders"], info=lab["renders_info"])
                recover_btn = gr.Button(lab["recover"], variant="primary")
            with gr.Column():
                best = gr.Image(label=lab["best"], format=fmt, interactive=False)
                with gr.Row():
                    score = gr.Number(label=lab["score"], interactive=False)
                    seconds = gr.Number(label=lab["seconds"], interactive=False)
        prompt = gr.Textbox(label=lab["prompt"], lines=p["prompt_lines"], interactive=True)
        status = gr.Markdown(label=lab["status"])
        with gr.Row():
            generate_btn = gr.Button(lab["generate"], variant="primary")
        with gr.Row():
            generated = gr.Image(label=lab["generated"], format=fmt, interactive=False)
            with gr.Column():
                gen_score = gr.Number(label=lab["generated_score"], interactive=False)
                gen_seed = gr.Textbox(label=lab["generated_seed"], interactive=False)
        sheet = gr.Image(label=lab["sheet"], format=fmt, interactive=False)

        group = {"concurrency_limit": CONCURRENCY, "concurrency_id": QUEUE_GROUP}
        recover_btn.click(on_recover, inputs=[image, renders], outputs=[prompt, best, score, seconds, sheet, status],
                          api_name="recover", **group)
        generate_btn.click(on_generate, inputs=[image, prompt, state], outputs=[generated, gen_score, gen_seed, status, state],
                           api_name="generate", **group)
    page.queue(**queue_kwargs(cfg))
    return page


def _join(url: str, path: str) -> str:
    """The address of `path` on the server at `url` (Gradio's local address ends in "/", its public link does not)."""
    return f"{url.rstrip('/')}/{path}" if path else url


def serve(page, cfg: dict, on_launch=None, path: str = "") -> None:
    """Starts the server, prints the links and blocks until the process is stopped. `on_launch(app)`, if given, is
    called with the launched server's FastAPI app before the links are printed (demo_site adds its routes there);
    `path` is appended to the printed links (demo_site's page)."""
    kw = launch_kwargs(cfg)
    app, local_url, share_url = page.launch(**kw, prevent_thread_lock=True)
    try:
        if on_launch is not None:
            on_launch(app)
        print(f"local address: {_join(local_url, path)}", flush=True)
        if kw["share"] and not share_url:
            print("The public link could not be made (see Gradio's message above; the share service or its helper "
                  "download may be blocked). The page still runs at the local address, which only this machine can open.",
                  flush=True)
        elif share_url:
            print(f"public link: {_join(share_url, path)}\nAnyone who has this link can use the page while this runs. "
                  "Stop it to close the page.", flush=True)
        page.block_thread()
    finally:
        page.close()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_app_config(args.config)
    t = time.perf_counter()
    demo = ld.LiveDemo(cfg["live_demo"])
    log.info("models loaded in %.0f s", time.perf_counter() - t)
    page = build(cfg, DemoApp(cfg, demo))
    serve(page, cfg)


if __name__ == "__main__":
    main()
