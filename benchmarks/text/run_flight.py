"""Flight recommendation benchmark from Qiu et al. 2026 (Nat. Commun.), Fig. 2, over all 624 simulated users.

For each user, the model plays 5 interaction rounds and gets feedback on each one. Its own raw answers stay in the history.
After 0..5 rounds (n_obs), the conversation branches off once for each of the 100 held-out option sets.
These branches never go back into the main conversation (Supp. Fig. A1). Prompt wording follows Supp. Table H3.

Every answer, thinking or not, ends in the same forced format: "The best option is Flight" + up to 4 generated tokens.
With --thinking, generation has two phases:
  1. The model thinks freely, up to --think-budget tokens, and stops at its end-of-thought tag.
  2. The script closes the thought itself (with a short "answer now" nudge if the budget ran out), pre-fills
     "The best option is Flight" and lets the model complete only the flight number, exactly as without thinking.
The rate of thoughts cut off by the budget is reported in the stats as think_truncated.
Thinking samples with the Qwen3.5 recommended settings (THINK_SAMPLING) and a fixed seed per request,
because greedy thinking tends to loop until the budget runs out. --think-greedy switches back to greedy.

--format shows each offer as a PNG card instead of text (ocr, diagrams, diagrams-noise); everything else, including the
wording around the offer, is unchanged. The cards come from generate_ocr_cards.py / generate_diagram_cards.py in the
repository root (--cards, default <repo>/data/generated). One run covers one format. With --thinking the cards go to vLLM
next to the token ids (max_model_len must cover budget + CARD_TOKENS per card).

--prompt changes the feedback wording. In the paper's wording ("I prefer Flight 2.") the feedback opens the message
with the next offer, so "Flight 2" can be read as a flight of the new offer. clear numbers the offers ("Trip 3: Which
flight ...") and names the offer in the feedback ("I preferred Flight 2 of trip 2."); it is the same for text and
images. clear-details also repeats the chosen flight's features in the feedback (text only), which adds information
beyond removing the ambiguity.

A run can cover a seeded random subset of users and option sets (--n-users, --n-sets) and score only some n_obs
(--eval-n-obs); see plot_sampling.py for how large a subset must be. Output ids always refer to the full dataset.

Normally driven by a config file, configs/<name>.yaml, whose keys are the flags below (dashes as underscores);
flags given on the command line override the config. launch.py submits a config to SLURM with its resources.

Writes one folder per run, runs/<date>_<config name>[-<tag>]/ (without a config: runs/<date>_<model>[-think][-<tag>]/) (or --run-dir; never overwrites an existing one):
  predictions.jsonl     {"user", "n_obs", "set", "rec"} per line, 624*6*100 = 374,400 lines (input for evaluate_predictions)
  predictions.jsonl.gz  the same, compressed (~1 MB): the copy that is committed
  raw.jsonl.gz          every model answer and thought (interaction + eval), so the parsing can be audited; stays on the server
  stats.json            parse failure rate, thought truncation rate, thought length and accuracy per n_obs
  config.yaml           copy of the config the run was started with
  manifest.json         everything needed to reproduce the run (model revision, code commit, library versions,
                        generation settings, hardware, timing, checksums and location of the large files);
                        written at start with status "running", set to "complete" at the end
benchmarks/text/.gitignore keeps the large files out of git, so `git add runs/` only picks up the small ones.
The old --out X.jsonl still works and writes X.jsonl, X.raw.jsonl.gz, X.stats.json, X.manifest.json next to each other.

  python launch.py configs/qwen3.5-9b.yaml                               # sbatch with the config's resources
  python run_flight.py --config configs/qwen3.5-9b.yaml --n-users 3 --tag test  # quick test, interactive node
  python run_flight.py --model Qwen/Qwen2.5-7B-Instruct                  # -> runs/2026-12-02_qwen2.5-7b/
  python run_flight.py --model Qwen/Qwen3.5-9B --thinking --tag subset   # -> runs/2026-12-02_qwen3.5-9b-think-subset/
  python run_flight.py --n-users 3 --tag test   # quick test on an interactive GPU node (runs/*-test/ is gitignored)
  python run_flight.py --dry-run                # fake model, no GPU/vLLM: checks the pipeline (runs/*-dry/ is gitignored)
  python launch.py configs/gemma4-12b.yaml -- --format diagrams          # -> runs/<date>_gemma4-12b-diagrams/
"""

import argparse
import datetime
import functools
import gzip
import hashlib
import shutil
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

INTRO = (
    "Help me select the best flights for my trips. I have specific preferences for what I like and dislike in a "
    "flight, and these preferences remain the same. You need to figure out my preferences and select the best "
    "flights for me. Use your best judgment if you are unsure. Do not say you need more information."
)
END_OF_THOUGHT = re.compile(r"</think>|<channel\|>")  # Qwen / Gemma 4

# The assistant answer is always pre-filled with the answer format from Table H3 and the model only completes the
# flight number. Free generation (Qwen2.5-7B writes long analyses) was mostly unparseable.
PREFILL = "The best option is Flight"

# End-of-thought tag found in the tokenizer vocab -> text the script writes to close a thought.
THINK_CLOSE = {"</think>": "\n</think>\n\n", "<channel|>": "<channel|>"}
# n_obs=0 prompts are the same for every user. Greedy needs one answer per distinct prompt; sampling draws up to this
# many, so the n_obs=0 accuracy doesn't hinge on single samples (noise sd <= 0.5/sqrt(50 * n_sets)).
SAMPLES_PER_PROMPT = 50
# Thinking sampling, "thinking mode for general tasks" from the Qwen3.5 model card. The model ships no
# generation_config.json, so vLLM would fall back to plain temperature 1.0. One setting for all models,
# make it a flag when a model with different recommendations is benchmarked.
THINK_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
}
# Appended before the close when the budget runs out (budget forcing as described in the Qwen3 model cards).
CARD_TOKENS = 1400  # upper estimate of one card in prompt tokens (Qwen3.5: about 960, Qwen4: under 1,250)
NUDGE = "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now."
FORMATS = ("text", "ocr", "diagrams", "diagrams-noise")
PROMPTS = ("paper", "clear", "clear-details")
# ponytail: image prompts go to vLLM this many at a time, the batch size the visual runner used on Ada (64 GB RAM),
# because llm.chat prepares every prompt of a call before generating. Raise it if the GPU sits idle.
IMAGE_CHUNK = 32

p = argparse.ArgumentParser()
p.add_argument("--config", help="YAML file with any of the options below (dashes as underscores); flags override it")
p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument(
    "--run-dir",
    help="output folder (default runs/<date>_<model>[-think][-<tag>], numbered if it exists)",
)
p.add_argument("--tag", help="suffix for the default run folder name, e.g. subset, budgettest, test")
p.add_argument("--out", help="legacy: X.jsonl, writes X.* files instead of a run folder")
p.add_argument("--interaction", default="data/eval/interaction/flight.jsonl")
p.add_argument("--heldout", default="data/eval/heldout/flight.json")
p.add_argument(
    "--format",
    choices=FORMATS,
    default="text",
    help="how each offer is shown: as text (the paper) or as its PNG card",
)
p.add_argument(
    "--prompt",
    choices=PROMPTS,
    default="paper",
    help="feedback wording: paper (Table H3), clear (questions and feedback name the trip), "
    "clear-details (clear + the chosen flight's features repeated in the feedback; text only)",
)
def shard_arg(text):
    i, n = map(int, text.split("/"))
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError("use I/N with 0 <= I < N, e.g. 3/20")
    return [i, n]


p.add_argument(
    "--shard",
    type=shard_arg,
    help="I/N: run only every N-th user, starting at the I-th, of the selected users (0-based), so a run can be "
    "split over N parallel jobs; merge_shards.py joins the N run folders. launch.py --shards N submits them all",
)
p.add_argument(
    "--image-chunk",
    type=int,
    default=IMAGE_CHUNK,
    help="image prompts sent to vLLM per call (default 32); larger keeps the GPU busier but holds more "
    "prepared images in RAM",
)
p.add_argument(
    "--cards",
    default=str(Path(__file__).resolve().parents[2] / "data/generated"),
    help="folder holding <format>/manifest.jsonl and the PNGs (from generate_*_cards.py in the repository root)",
)
p.add_argument(
    "--prefill-ids",
    action="store_true",
    help="append the answer pre-fill as tokens instead of asking vLLM to continue an assistant message, for "
    "models whose chat encoder does not support that (Qwen4); no effect with --thinking",
)
p.add_argument(
    "--trust-remote-code",
    action="store_true",
    help="let vLLM run code from the model repository, for models that require it (Qwen4)",
)
p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
p.add_argument(
    "--think-budget",
    type=int,
    default=4096,
    help="max thinking tokens per answer; longer thoughts are cut off and closed by the script",
)
p.add_argument(
    "--think-greedy",
    action="store_true",
    help="greedy thinking instead of THINK_SAMPLING (prone to repetition loops)",
)
p.add_argument(
    "--think-sampling",
    type=json.loads,
    help='JSON dict overriding THINK_SAMPLING for models with other card recommendations, e.g. \'{"temperature": 0.6, "top_p": 0.95, "top_k": 20}\'',
)
p.add_argument(
    "--answer-sampling",
    type=json.loads,
    help='JSON dict for the flight-number answer after the pre-fill (default greedy, as in the paper), e.g. '
    '\'{"temperature": 0.7, "top_p": 0.8, "top_k": 20}\'; max_tokens/stop are fixed',
)
p.add_argument("--note", default="", help="free-text purpose of the run, stored in the manifest")
p.add_argument(
    "--chat-template-kwargs",
    type=json.loads,
    help="JSON dict of extra chat template variables, added to enable_thinking, e.g. "
    '\'{"reasoning_effort": "low"}\' for Qwen4',
)
p.add_argument(
    "--think-close",
    help="text that closes a thought, if auto-detection from the tokenizer is wrong for a model",
)
p.add_argument(
    "--max-model-len",
    type=int,
    default=16384,
    help="must fit the longest prompt (n_obs=5) + think budget",
)
p.add_argument(
    "--tp",
    type=int,
    default=1,
    help="tensor parallel GPUs, e.g. 2 for Qwen2.5-32B on L40S",
)
p.add_argument(
    "--seed",
    type=int,
    default=0,
    help="for the user/set subset, thinking samples and the random fallback on unparseable answers",
)
p.add_argument(
    "--n-users", type=int, help="seeded random subset of N users (default all 624)"
)
p.add_argument(
    "--n-sets",
    type=int,
    help="seeded random subset of N held-out option sets (default all 100)",
)
p.add_argument(
    "--eval-n-obs",
    type=lambda s: sorted({int(k) for k in s.split(",")}),
    default=list(range(6)),
    help="comma-separated n_obs to score, e.g. 0,5 (default 0,1,2,3,4,5); interaction stops after the largest",
)
p.add_argument("--dry-run", action="store_true")


QUESTION = "Which flight is the best option?\n\n"


def user_message(pre, options, card=None, trip=None):
    """The next user turn: the offer as text, or as its PNG card with the same words around it.
    trip (clear prompts only) numbers the question, so later feedback can say which offer it is about."""
    head = pre + (f"Trip {trip}: " if trip else "") + QUESTION
    if card is None:
        return {"role": "user", "content": head + "\n".join(options)}
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": head},
            {"type": "image_url", "image_url": {"url": card.as_uri()}},
        ],
    }


def feedback(rec, choice, trip=None, details=None):
    """The user's reaction to the model's answer rec (None: unparseable), given the flight they chose themselves.
    Without trip: the paper's wording, where "Flight 2" does not say which offer is meant once a new offer follows.
    With trip: names the offer; details additionally repeats the chosen flight's features."""
    if trip is None:
        if rec is None:  # no answer to grade, so only the user's choice is revealed (not in the paper)
            return f"I prefer Flight {choice + 1}."
        if rec == choice:
            return f"Your option Flight {rec + 1} is correct."
        return f"Your option Flight {rec + 1} is incorrect. I prefer Flight {choice + 1}."
    preferred = f"I preferred Flight {choice + 1} of trip {trip}" + (f" ({details})." if details else ".")
    if rec is None:
        return f"Feedback on trip {trip}: {preferred}"
    verdict = "correct" if rec == choice else "incorrect"
    return f"Feedback on trip {trip}: your option Flight {rec + 1} was {verdict}. {preferred}"


def load_cards(directory, local=None):
    """card(relative_path, options) -> PNG path, after checking that the card shows exactly these options.
    With local (a folder on the node's own disk), each card is copied there on first use and that copy is returned:
    the cluster's shared file system is slow and every card is read for many prompts."""
    directory = Path(directory).resolve()
    if not (directory / "manifest.jsonl").is_file():
        raise SystemExit(
            f"no cards in {directory}; run generate_ocr_cards.py and generate_diagram_cards.py in the repository "
            "root, or point --cards at the folder that holds them"
        )
    manifest = {r["path"]: r["options"] for r in map(json.loads, open(directory / "manifest.jsonl"))}

    checked = {}

    def card(rel, options):
        if manifest.get(rel) != options:
            raise SystemExit(f"mismatched card {directory / rel}; regenerate the cards")
        if rel not in checked:
            path = directory / rel
            if not path.is_file():
                raise SystemExit(f"missing card {path}; regenerate the cards")
            if local:
                path = Path(local) / directory.name / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(directory / rel, path)
            checked[rel] = path
        return checked[rel]

    return card


def visible(text):
    return END_OF_THOUGHT.split(text)[-1].strip()


def parse(text):
    """Zero-based flight index, or None if the answer doesn't name exactly one flight."""
    for pat in (
        r"best option is:?\W*Flight\s*([123])",
        r"Flight\s*([123])\W*(?:is|would be|seems to be|appears to be)\s+(?:the\s+)?(?:best|most suitable)",
    ):
        if m := re.findall(pat, text, re.I):
            return int(m[-1]) - 1
    found = set(re.findall(r"Flight\s*([123])", text, re.I)) or set(
        re.findall(r"^\W*([123])\W*$", text)
    )
    return int(found.pop()) - 1 if len(found) == 1 else None


assert user_message("Hi.\n\n", ["Flight 1: a"])["content"] == "Hi.\n\nWhich flight is the best option?\n\nFlight 1: a"
assert user_message("Hi.\n\n", ["Flight 1: a"], Path("/c/x.png"))["content"] == [
    {"type": "text", "text": "Hi.\n\nWhich flight is the best option?\n\n"},
    {"type": "image_url", "image_url": {"url": "file:///c/x.png"}},
]
assert user_message("Hi.\n\n", ["Flight 1: a"], trip=3)["content"] == "Hi.\n\nTrip 3: Which flight is the best option?\n\nFlight 1: a"
assert feedback(0, 1) == "Your option Flight 1 is incorrect. I prefer Flight 2."
assert feedback(1, 1) == "Your option Flight 2 is correct."
assert feedback(0, 1, trip=2) == "Feedback on trip 2: your option Flight 1 was incorrect. I preferred Flight 2 of trip 2."
assert feedback(None, 1, trip=2, details="price: $370") == "Feedback on trip 2: I preferred Flight 2 of trip 2 (price: $370)."
assert parse("The best option is Flight 3.") == 2
assert parse("The best option is **Flight 2**, because Flight 1 is too long.") == 1
assert parse("Flight 1 is the best choice for you.") == 0
assert (
    parse(
        "Given your preferences, **Flight 2** appears to be the best option. It has no stops."
    )
    == 1
)
assert parse("Flight 2 is cheap but Flight 3 is shorter.") is None
assert parse("I need more information.") is None
assert (
    visible("<think>\nhmm\n</think>\n\nThe best option is Flight 2.")
    == "The best option is Flight 2."
)


GREEDY = {"temperature": 0}


def answer_sampling(args):
    """Sampling for the answer tokens after the pre-fill: greedy unless --answer-sampling is given."""
    return args.answer_sampling or GREEDY


def is_sampled(args):
    """True if identical prompts can give different answers (sampled thought or sampled answer)."""
    think = args.thinking and not args.think_greedy
    return think or answer_sampling(args).get("temperature", 1.0) > 0


def think_sampling(args):
    """Sampling for the thought: greedy, the --think-sampling override, or THINK_SAMPLING (Qwen3.5 card)."""
    if args.think_greedy:
        return {"temperature": 0}
    return args.think_sampling or THINK_SAMPLING


def length_summary(lens):
    """Mean / median / p95 / max of thought lengths in tokens (None without thinking)."""
    lens = sorted(n for n in lens if n is not None)
    if not lens:
        return None
    return {
        "mean": statistics.fmean(lens),
        "p50": lens[len(lens) // 2],
        "p95": lens[min(len(lens) - 1, int(0.95 * len(lens)))],
        "max": lens[-1],
        "n": len(lens),
    }


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def output_paths(args):
    """{"dir", "predictions", "raw", "stats", "manifest"} for --run-dir, --out (legacy) or the default run folder."""
    if args.out:
        stem = args.out.removesuffix(".jsonl")  # not with_suffix: model names contain dots (qwen2.5-7b)
        d = Path(args.out).parent
        names = {"predictions": f"{stem}.jsonl", "raw": f"{stem}.raw.jsonl"}
        names |= {"stats": f"{stem}.stats.json", "manifest": f"{stem}.manifest.json"}
    else:
        if args.run_dir:
            d = Path(args.run_dir)
        else:
            fmt = None if args.format == "text" else args.format
            prompt = None if args.prompt == "paper" else args.prompt
            shard = f"shard{args.shard[0]:02d}of{args.shard[1]}" if args.shard else None
            if args.config:  # the config name already says model and mode
                short, tags = Path(args.config).stem, [fmt, prompt, args.tag, shard, "dry" if args.dry_run else None]
            else:
                short = args.model.split("/")[-1].lower().removesuffix("-instruct")
                tags = ["think" if args.thinking else None, fmt, prompt, args.tag, shard, "dry" if args.dry_run else None]
            name = "_".join([datetime.date.today().isoformat(), "-".join([short] + [t for t in tags if t])])
            d, i = Path("runs") / name, 2
            while d.exists():  # never overwrite an earlier run
                d, i = Path("runs") / f"{name}-{i}", i + 1
        names = {k: str(d / f) for k, f in [("predictions", "predictions.jsonl"), ("raw", "raw.jsonl"),
                                             ("stats", "stats.json"), ("manifest", "manifest.json")]}
    if args.run_dir and Path(names["manifest"]).exists():
        raise SystemExit(f"{names['manifest']} exists; pick a new --run-dir instead of overwriting a run")
    d.mkdir(parents=True, exist_ok=True)
    return {"dir": d, **{k: Path(v) for k, v in names.items()}}


def gzip_file(src, remove=False):
    dst = Path(f"{src}.gz")
    with open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=9) as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    if remove:
        src.unlink()
    return dst


def file_record(path):
    """Where a large file lives and how to check a copy of it."""
    path = Path(path)
    return {
        "path": str(path.resolve()),
        "host": platform.node(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def git(*cmd):
    """Output of a git command run next to this script, or None outside a repo / without git."""
    try:
        return subprocess.run(
            ["git", *cmd],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def versions(*pkgs):
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in pkgs:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def gpu_info():
    try:
        import torch

        if torch.cuda.is_available():
            return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return []


def base_manifest(args, engine):
    """Static part of the run manifest. Field names follow the visual runner's summary.json settings where they overlap."""
    script = Path(__file__).resolve()
    return {
        "status": "running",
        "note": args.note,
        "argv": sys.argv,
        "config": (
            {"path": args.config, "sha256": sha256(args.config), "values": args.config_values}
            if args.config
            else None
        ),
        "model": args.model,
        "format": args.format,
        "prompt": args.prompt,
        "cards_manifest_sha256": (
            None if args.format == "text" else sha256(Path(args.cards) / args.format / "manifest.jsonl")
        ),
        "revision": engine.get("revision"),
        "trust_remote_code": args.trust_remote_code,
        "prefill_ids": args.prefill_ids,
        "image_chunk": args.image_chunk if args.format != "text" else None,
        "dtype": engine.get("dtype"),
        "thinking": args.thinking,
        "think_budget": args.think_budget if args.thinking else None,
        "think_sampling": think_sampling(args) if args.thinking else None,
        "think_close": engine.get("think_close"),
        "think_nudge": NUDGE if args.thinking else None,
        "samples_per_prompt": SAMPLES_PER_PROMPT if is_sampled(args) else 1,
        "prefill": PREFILL,
        "system_prompt": None,
        "chat_template_kwargs": {"enable_thinking": args.thinking, **(args.chat_template_kwargs or {})},
        "chat_template_sha256": engine.get("chat_template_sha256"),
        "sampling": {
            **answer_sampling(args),
            "max_tokens": 4,
            "stop": ["."],
            "include_stop_str_in_output": True,
        },
        "context": args.max_model_len,
        "tensor_parallel_size": args.tp,
        "enable_prefix_caching": True,
        "mamba_cache_mode": engine.get("mamba_cache_mode"),
        "seed": args.seed,
        "shard": args.shard,
        "n_users": args.n_users or 624,
        "n_sets": args.n_sets or 100,
        "n_obs": args.eval_n_obs,
        "dry_run": args.dry_run,
        "dataset_sha256": {
            args.interaction: sha256(args.interaction),
            args.heldout: sha256(args.heldout),
        },
        "reference_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", str(script))),
        "runner_sha256": sha256(script),
        "versions": {
            "python": platform.python_version(),
            **versions("vllm", "torch", "transformers"),
        },
        "hardware": {
            "host": platform.node(),
            "gpus": gpu_info(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        },
        "start": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "end": None,
    }


def resolve_revision(model, cfg):
    """Hugging Face commit sha of the loaded weights (the "main" in vLLM's config is only a branch name)."""
    rev = getattr(cfg, "revision", None)
    if rev and len(rev) == 40:
        return rev
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model, revision=rev or "main").sha
    except Exception as e:  # offline node, private model, ...
        print(f"warning: could not resolve model revision: {e}", flush=True)
        return rev


def make_generate(args, engine):
    """Returns generate(convs) -> [(raw_text, thought_truncated, thought_tokens or None)]."""
    if args.dry_run:
        fake_rng = random.Random(1)
        fakes = [" {}.", " {}.", " none."]

        def fake(_):
            answer = PREFILL + fake_rng.choice(fakes).format(fake_rng.randint(1, 3))
            if not args.thinking:
                return answer, False, None
            cut = fake_rng.random() < 0.2
            thought = "Flight 1 is long, Flight 3 is cheap. Let me weigh this" + (
                NUDGE if cut else "."
            )
            n = args.think_budget if cut else fake_rng.randint(50, args.think_budget - 1)
            return thought + THINK_CLOSE["</think>"] + answer, cut, n

        return lambda convs: [fake(c) for c in convs]

    from vllm import LLM, SamplingParams

    import dataclasses

    from vllm.engine.arg_utils import EngineArgs

    images = args.format != "text"
    # Sampled runs: every shard gets its own seed range, so equal prompts in different shards draw differently.
    gen_seed = args.seed + 100_000_000 * (args.shard[0] if args.shard else 0)
    # Prefix caching for hybrid models (Qwen3.5); ignored by plain transformers. Newer vLLM (the nightly that
    # Qwen4 needs) no longer has the option, so it is passed only where it exists and the manifest says which.
    mamba = {"mamba_cache_mode": "align"} if "mamba_cache_mode" in {f.name for f in dataclasses.fields(EngineArgs)} else {}
    engine["mamba_cache_mode"] = mamba.get("mamba_cache_mode")
    llm = LLM(
        args.model,
        enable_prefix_caching=True,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        seed=args.seed,
        **mamba,
        **({"trust_remote_code": True} if args.trust_remote_code else {}),
        # Up to 5 history cards + the offer. Same settings as benchmarks/visual/run_flight_ada.py on main.
        **(
            {"allowed_local_media_path": str(Path(args.cards_local or args.cards).resolve()), "limit_mm_per_prompt": {"image": 6, "video": 0}}
            if images
            else {}
        ),
    )
    cfg = llm.llm_engine.model_config
    engine["revision"] = resolve_revision(args.model, cfg)
    engine["dtype"] = str(cfg.dtype).removeprefix("torch.")
    template = getattr(llm.get_tokenizer(), "chat_template", None)
    if isinstance(template, str):
        engine["chat_template_sha256"] = hashlib.sha256(template.encode()).hexdigest()
    # No system message: each model's chat template applies its own default (Qwen2.5 inserts one).
    # templates without a variable ignore it
    kw = {"enable_thinking": args.thinking, **(args.chat_template_kwargs or {})}
    # Same answer sampling in both modes: greedy by default, as in the paper, and only the flight number after the
    # pre-fill. Every SamplingParams field not set here takes vLLM's default (temperature 1.0, top_p 1, top_k off,
    # no penalties); the model's generation_config.json is NOT applied, because explicit SamplingParams are passed.
    answer_kw = {**answer_sampling(args), "max_tokens": 4, "stop": ["."], "include_stop_str_in_output": True}

    def answer_sps(n):
        # One seed per request, so sampled answers are reproducible and repeats of a prompt differ.
        if answer_kw.get("temperature", 1.0) == 0:
            return SamplingParams(**answer_kw)
        return [SamplingParams(**answer_kw, seed=gen_seed + 10_000_000 + i) for i in range(n)]

    tok = llm.get_tokenizer()

    @functools.lru_cache(maxsize=None)  # at most 3,220 distinct cards, each used in many prompts
    def open_card(path):
        from PIL import Image

        return Image.open(path).convert("RGB")

    def render(conv):
        """(prompt text up to the assistant turn, the cards it shows). The cards are handed to vLLM next to the token
        ids, the way its own Qwen4 chat renderer does (vllm/renderers/qwen4.py); vLLM rejects a prompt whose image
        placeholders don't match the images, so a wrong layout fails loudly instead of scoring nonsense."""
        cards, messages = [], []
        for m in conv:
            if isinstance(m["content"], list):
                parts = []
                for part in m["content"]:
                    if part["type"] == "image_url":
                        cards.append(open_card(unquote(urlparse(part["image_url"]["url"]).path)))
                        part = {"type": "image"}
                    parts.append(part)
                m = {**m, "content": parts}
            messages.append(m)
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw), cards

    def with_cards(prompt, cards):
        return {**prompt, "multi_modal_data": {"image": cards}} if cards else prompt

    def progress(done, total):
        if images:  # a chunk of thoughts takes minutes, so every chunk is reported
            print(f"  {datetime.datetime.now().strftime('%H:%M:%S')} {done}/{total} prompts", flush=True)

    if not args.thinking and args.prefill_ids:
        # For models whose chat encoder refuses to continue a pre-filled assistant message (Qwen4): render the
        # conversation up to the assistant turn, append the pre-fill as tokens and generate from there. Same
        # tokenizer calls as the thinking path below.
        def to_prompt(conv):
            text, cards = render(conv)
            return with_cards({"prompt_token_ids": tok.encode(text + PREFILL, add_special_tokens=False)}, cards)

        def prefilled(convs):
            sps = answer_sps(len(convs))  # seeds are numbered over the whole call, not per chunk
            step = args.image_chunk if images else max(len(convs), 1)
            outs = []
            for i in range(0, len(convs), step):
                outs += llm.generate(
                    [to_prompt(c) for c in convs[i : i + step]],
                    sps[i : i + step] if isinstance(sps, list) else sps,
                    use_tqdm=not images,
                )
                if images and i // step % 20 == 0:
                    now = datetime.datetime.now().strftime("%H:%M:%S")
                    print(f"  {now} {min(i + step, len(convs))}/{len(convs)} prompts", flush=True)
            return [(PREFILL + o.outputs[0].text, False, None) for o in outs]

        return prefilled

    if not args.thinking:

        def chat(convs):
            sps = answer_sps(len(convs))  # seeds are numbered over the whole call, not per chunk
            step = args.image_chunk if images else max(len(convs), 1)
            outs = []
            for i in range(0, len(convs), step):
                outs += llm.chat(
                    [c + [{"role": "assistant", "content": PREFILL}] for c in convs[i : i + step]],
                    sps[i : i + step] if isinstance(sps, list) else sps,
                    add_generation_prompt=False,
                    continue_final_message=True,
                    chat_template_kwargs=kw,
                    use_tqdm=not images,  # one bar per chunk would flood the log
                )
                if images and i // step % 20 == 0:
                    now = datetime.datetime.now().strftime("%H:%M:%S")
                    print(f"  {now} {min(i + step, len(convs))}/{len(convs)} prompts", flush=True)
            return [(PREFILL + o.outputs[0].text, False, None) for o in outs]

        return chat

    # Thinking: work on raw token ids, so the script controls exactly how the thought is closed. Going through
    # llm.chat with a pre-filled assistant message would let the chat template rewrite or drop the thought.
    tok = llm.get_tokenizer()
    vocab = tok.get_vocab()
    end = next((t for t in THINK_CLOSE if t in vocab), None)
    if end is None:
        raise SystemExit(
            f"no end-of-thought tag {list(THINK_CLOSE)} in the vocab of {args.model}"
        )
    end_id = vocab[end]
    close = args.think_close or THINK_CLOSE[end]
    engine["think_close"] = close
    sampling = think_sampling(args)
    print(
        f"thinking: stop at {end!r}, close with {close!r}, budget {args.think_budget}, sampling {sampling}",
        flush=True,
    )

    def ids(text):  # the chat template already contains BOS where a model needs it
        return tok.encode(text, add_special_tokens=False)

    def think_chunk(convs, first, sps):
        rendered = [render(c) for c in convs]
        prompts = [ids(text) for text, _ in rendered]
        # 64: nudge + close + pre-fill + answer. ponytail: a card's size in tokens is only known to vLLM, so
        # CARD_TOKENS is an upper estimate; a larger card makes vLLM reject the prompt, then raise it.
        room = [args.max_model_len - len(x) - CARD_TOKENS * len(cards) - 64 for x, (_, cards) in zip(prompts, rendered)]
        if min(room) < args.think_budget:
            print(
                f"warning: longest prompt has {max(map(len, prompts))} tokens, leaving only {min(room)} "
                f"thinking tokens; raise --max-model-len",
                flush=True,
            )
        think = llm.generate(
            [with_cards({"prompt_token_ids": x}, cards) for x, (_, cards) in zip(prompts, rendered)],
            [
                SamplingParams(
                    **sampling,
                    seed=gen_seed + first + i,  # reproducible, and different for repeats of the same prompt
                    max_tokens=max(1, min(args.think_budget, r)),
                    stop_token_ids=[end_id],
                )
                for i, r in enumerate(room)
            ],
            use_tqdm=not images,
        )
        heads, cont, cuts, lens = [], [], [], []
        for x, (_, cards), o in zip(prompts, rendered, think):
            out = o.outputs[0]
            thought = list(out.token_ids)
            if thought and thought[-1] == end_id:
                thought.pop()
            cut = out.finish_reason == "length"
            lens.append(len(thought))
            suffix = (NUDGE if cut else "") + close + PREFILL
            heads.append(out.text.split(end)[0] + suffix)
            cont.append(with_cards({"prompt_token_ids": x + thought + ids(suffix)}, cards))
            cuts.append(cut)
        answers = llm.generate(cont, sps, use_tqdm=not images)
        return [
            (h + o.outputs[0].text, c, n)
            for h, o, c, n in zip(heads, answers, cuts, lens)
        ]

    def generate(convs):
        sps = answer_sps(len(convs))  # seeds are numbered over the whole call, not per chunk
        # Image prompts go in chunks (--image-chunk), so the processed cards of a whole round never sit in memory
        # at once; each chunk waits for its longest thought.
        step = args.image_chunk if images else max(len(convs), 1)
        res = []
        for i in range(0, len(convs), step):
            res += think_chunk(convs[i : i + step], i, sps[i : i + step] if isinstance(sps, list) else sps)
            progress(min(i + step, len(convs)), len(convs))
        return res

    return generate


# Config keys that only launch.py uses.
LAUNCH_ONLY = {"slurm"}


def load_config(path):
    """YAML config -> {dest: value}; unknown keys are an error so typos don't silently fall back to defaults."""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text()) or {}
    dests = {a.dest for a in p._actions} - {"help", "config"}
    unknown = set(cfg) - dests - LAUNCH_ONLY
    if unknown:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)}; valid: {sorted(dests)}")
    return {k: v for k, v in cfg.items() if k not in LAUNCH_ONLY}, cfg


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args()
    args_cfg, full_cfg = load_config(known.config) if known.config else ({}, None)
    p.set_defaults(**args_cfg)
    args = p.parse_args()
    if isinstance(args.eval_n_obs, list):  # from YAML: a list instead of "0,5"
        args.eval_n_obs = sorted({int(k) for k in args.eval_n_obs})
    if isinstance(args.eval_n_obs, int):
        args.eval_n_obs = [args.eval_n_obs]
    args.config_values = full_cfg
    return args


def main():
    args = parse_args()
    if args.out and (args.run_dir or args.tag):
        p.error("--out (legacy) can't be combined with --run-dir/--tag")
    if args.prompt == "clear-details" and args.format != "text":
        p.error("--prompt clear-details would describe the chosen flight in words; use --prompt clear with images")
    # On the cluster, cards are copied to the node's local disk as they are needed (removed when the job ends).
    args.cards_local = None
    if args.format != "text" and os.environ.get("SLURM_JOB_ID") and not args.dry_run:
        import atexit
        import tempfile

        args.cards_local = tempfile.mkdtemp(prefix="flight-cards-")
        atexit.register(shutil.rmtree, args.cards_local, ignore_errors=True)
    card = None if args.format == "text" else load_cards(Path(args.cards) / args.format, args.cards_local)
    engine = {}
    generate = make_generate(args, engine)

    copies = SAMPLES_PER_PROMPT if is_sampled(args) else 1

    def run(convs):
        # Identical prompts give identical greedy answers, so each distinct prompt runs once (n_obs=0 has only
        # n_sets distinct prompts); with sampling, up to `copies` times.
        seen, keys = {}, []
        for c in convs:
            k = json.dumps(c)
            seen[k] = seen.get(k, -1) + 1
            keys.append((k, seen[k] % copies))
        uniq = list(dict.fromkeys(keys))
        outs = dict(zip(uniq, generate([json.loads(k) for k, _ in uniq])))
        return [outs[k] for k in keys]

    rows = [json.loads(line) for line in open(args.interaction)]
    held = json.load(open(args.heldout))
    assert all(
        r["reward_fn"] == u["reward_fn"]
        for r, u in zip(rows, held["user_idxs"], strict=True)
    ), "user order mismatch"
    pick = random.Random(args.seed)
    user_ids = sorted(pick.sample(range(len(rows)), args.n_users or len(rows)))
    set_ids = sorted(
        pick.sample(
            range(len(held["all_options"])), args.n_sets or len(held["all_options"])
        )
    )
    if args.shard:  # after the subset is drawn, so the N shards together are exactly the unsplit run
        user_ids = user_ids[args.shard[0] :: args.shard[1]]
        if not user_ids:
            raise SystemExit(f"shard {args.shard[0]}/{args.shard[1]} has no users")
    rows = [rows[u] for u in user_ids]
    sets = [held["all_options"][s] for s in set_ids]
    labels = [[held["user_idxs"][u]["idxs"][s] for s in set_ids] for u in user_ids]
    last = max(args.eval_n_obs)

    rng = random.Random(args.seed)
    hist = [
        [] for _ in rows
    ]  # main conversation per user (never contains eval branches)
    pending = [INTRO + "\n\n"] * len(
        rows
    )  # text that starts the next user message (intro or last feedback)
    stats = {
        "model": args.model,
        "format": args.format,
        "prompt": args.prompt,
        "thinking": args.thinking,
        "think_budget": args.think_budget if args.thinking else None,
        "think_greedy": args.think_greedy if args.thinking else None,
        "think_sampling": think_sampling(args) if args.thinking else None,
        "answer_sampling": answer_sampling(args),
        "max_model_len": args.max_model_len,
        "tp": args.tp,
        "seed": args.seed,
        "users": user_ids,  # to compare other runs on exactly the same subset
        "sets": set_ids,
        "eval": {},
        "interaction": {},
    }
    paths = output_paths(args)
    out, stats_path, manifest_path = paths["predictions"], paths["stats"], paths["manifest"]
    print("run folder:", paths["dir"], flush=True)
    if args.config and not args.out:
        shutil.copyfile(args.config, paths["dir"] / "config.yaml")
    if os.environ.get("RUN_DIR_FILE"):  # run_flight.sh copies the SLURM logs there at the end
        Path(os.environ["RUN_DIR_FILE"]).write_text(str(paths["dir"].resolve()))
    manifest = base_manifest(args, engine)
    manifest["run_id"] = paths["dir"].name if not args.out else Path(args.out).stem

    def write_manifest(status):
        manifest["status"] = status
        manifest["outcome"] = {"eval": stats["eval"], "interaction": stats["interaction"]}
        if status != "running":
            manifest["end"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        manifest_path.write_text(json.dumps(manifest, indent=2))

    write_manifest("running")

    with open(out, "w") as f, open(paths["raw"], "w") as fraw:
        for k in range(last + 1):
            # After k rounds the next offer, held-out or interaction, is the user's trip k+1.
            trip = None if args.prompt == "paper" else k + 1
            if k in args.eval_n_obs:
                # Eval branches after k rounds: same prefix for all sets of a user, so vLLM prefix caching reuses it.
                convs = [
                    h + [user_message(pre, s, card and card(f"heldout/set-{sid:03d}.png", s), trip)]
                    for h, pre in zip(hist, pending)
                    for s, sid in zip(sets, set_ids)
                ]
                fails = correct = cuts = 0
                lens = []
                for i, (text, cut, n_think) in enumerate(run(convs)):
                    u, j = divmod(i, len(sets))
                    uid, sid = user_ids[u], set_ids[j]
                    rec = parse(visible(text))
                    cuts += cut
                    lens.append(n_think)
                    fraw.write(
                        json.dumps(
                            {
                                "kind": "eval",
                                "user": uid,
                                "n_obs": k,
                                "set": sid,
                                "text": text,
                                "think_truncated": cut,
                                "think_tokens": n_think,
                                "rec": rec,
                            }
                        )
                        + "\n"
                    )
                    if rec is None:
                        fails += 1
                        rec = rng.randrange(
                            3
                        )  # counts as chance; the failure rate is reported in stats
                    correct += rec == labels[u][j]
                    f.write(
                        json.dumps({"user": uid, "n_obs": k, "set": sid, "rec": rec})
                        + "\n"
                    )
                stats["eval"][k] = {
                    "parse_fail": fails / len(convs),
                    "think_truncated": cuts / len(convs),
                    "think_tokens": length_summary(lens),
                    "accuracy": correct / len(convs),
                }
                print(f"n_obs={k}", stats["eval"][k], flush=True)
                # Written every round so a job killed by the time limit still leaves stats behind.
                stats_path.write_text(json.dumps(stats, indent=2))
                write_manifest("running")
            if k == last:
                break

            # Interaction round k+1 on the main conversation; feedback depends on the model's own answer.
            convs = [
                h
                + [
                    user_message(
                        pre,
                        r["rounds"][k]["options"],
                        card and card(f"interaction/user-{uid:03d}/round-{k}.png", r["rounds"][k]["options"]),
                        trip,
                    )
                ]
                for h, pre, r, uid in zip(hist, pending, rows, user_ids)
            ]
            fails = cuts = 0
            lens = []
            for u, (conv, (text, cut, n_think), r) in enumerate(
                zip(convs, run(convs), rows)
            ):
                ans, choice = visible(text), r["rounds"][k]["user_idx"]
                rec = parse(ans)
                cuts += cut
                lens.append(n_think)
                fraw.write(
                    json.dumps(
                        {
                            "kind": "interaction",
                            "user": user_ids[u],
                            "round": k + 1,
                            "text": text,
                            "think_truncated": cut,
                            "think_tokens": n_think,
                            "rec": rec,
                        }
                    )
                    + "\n"
                )
                # Visible answer only, thinking stripped: "The best option is Flight N." in both modes.
                hist[u] = conv + [{"role": "assistant", "content": ans}]
                fails += rec is None
                details = (
                    r["rounds"][k]["options"][choice].split(": ", 1)[1] if args.prompt == "clear-details" else None
                )
                pending[u] = feedback(rec, choice, trip, details) + "\n\n"
            stats["interaction"][k + 1] = {
                "parse_fail": fails / len(rows),
                "think_truncated": cuts / len(rows),
                "think_tokens": length_summary(lens),
            }

    stats_path.write_text(json.dumps(stats, indent=2))
    keys = {(d["user"], d["n_obs"], d["set"]) for d in map(json.loads, open(out))}
    assert len(keys) == len(rows) * len(args.eval_n_obs) * len(sets), (
        "missing or duplicate predictions"
    )
    # Compressed copies: predictions.jsonl.gz is committed, raw.jsonl.gz stays on the server (checksum + path below).
    manifest["files"] = {
        "predictions": file_record(gzip_file(out)),
        "raw": file_record(gzip_file(paths["raw"], remove=True)),
    }
    write_manifest("complete")
    print("wrote", out, len(keys), "predictions")


# vLLM may start its engine with multiprocessing "spawn", which re-imports this file.
# Everything with side effects (arg parsing, model loading, the run) must stay behind this guard.
if __name__ == "__main__":
    main()
