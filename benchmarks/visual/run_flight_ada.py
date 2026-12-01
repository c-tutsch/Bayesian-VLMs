"""Run the interactive flight benchmark with text and PNG inputs using vLLM."""
import argparse
from collections.abc import Iterable
from contextlib import contextmanager
import fcntl
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bvlm.flight_data import PaperDataset

FORMATS = ("text", "ocr", "diagrams", "diagrams-noise")
MODEL = "Qwen/Qwen3.5-9B"
LARGE_MODELS = ("Qwen/Qwen3.5-27B", "Qwen/Qwen3-VL-32B-Instruct")
REFERENCE_COMMIT = "9128b3fc4ab31ac16972010eed8eff654d3c2fb7"
# Dialogue wording and decoding follow the text benchmark at REFERENCE_COMMIT.
INTRO = (
    "Help me select the best flights for my trips. I have specific preferences for what I like and dislike in a "
    "flight, and these preferences remain the same. You need to figure out my preferences and select the best "
    "flights for me. Use your best judgment if you are unsure. Do not say you need more information."
)
QUESTION = "Which flight is the best option?"
PREFILL = "The best option is Flight"
SAMPLING = dict(temperature=0, max_tokens=4, stop=["."], include_stop_str_in_output=True)
QWEN_THINKING_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5)
END_OF_THOUGHT = re.compile(r"</think>|<channel\|>")
DATA = ROOT / "benchmarks/text/data"


def recommendation(text):
    for pattern in (
        r"best option is:?\W*Flight\s*([123])",
        r"Flight\s*([123])\W*(?:is|would be|seems to be|appears to be)\s+(?:the\s+)?(?:best|most suitable)",
    ):
        if matches := re.findall(pattern, text, re.I):
            return int(matches[-1]) - 1
    matches = set(re.findall(r"Flight\s*([123])", text, re.I))
    return int(matches.pop()) - 1 if len(matches) == 1 else None


def feedback(rec, choice):
    if rec is None:
        return f"I prefer Flight {choice + 1}."
    if rec == choice:
        return f"Your option Flight {rec + 1} is correct."
    return f"Your option Flight {rec + 1} is incorrect. I prefer Flight {choice + 1}."


def user_message(prefix, options, image=None):
    text = f"{prefix}\n\n{QUESTION}\n\n"
    if image is None:
        content = text + "\n".join(options)
    else:
        content = [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": image.as_uri()}},
        ]
    return {"role": "user", "content": content}


def read_rows(path):
    with path.open(encoding="utf-8") as rows:
        yield from map(json.loads, rows)


def validate_indices(values, count, label):
    if not isinstance(values, list) or not values or any(
        type(value) is not int or not 0 <= value < count for value in values
    ):
        raise ValueError(f"Expected a non-empty list of valid indices for {label}.")
    if len(set(values)) != len(values):
        raise ValueError(f"Repeated indices in {label}.")
    return sorted(values)


def read_users(path, count):
    return validate_indices(json.loads(path.read_text(encoding="utf-8")), count, path)


def read_case_file(path, dataset):
    selection = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(selection, dict) or set(selection) != {"users", "sets", "n_obs", "formats"}:
        raise ValueError(f"Expected users, sets, n_obs and formats in {path}.")
    formats = selection["formats"]
    if not isinstance(formats, list) or not formats or any(mode not in FORMATS for mode in formats):
        raise ValueError(f"Expected a non-empty list of flight formats in {path}.")
    if len(formats) != len(set(formats)):
        raise ValueError(f"Repeated formats in {path}.")
    return (
        validate_indices(selection["users"], len(dataset.users), f"{path}: users"),
        validate_indices(selection["sets"], len(dataset.heldout["all_options"]), f"{path}: sets"),
        validate_indices(selection["n_obs"], 6, f"{path}: n_obs"),
        formats,
    )


def write_rows(path, rows):
    """A finished file is the checkpoint. Incomplete files never replace it."""
    checkpoint = path.with_suffix(".part")
    with checkpoint.open("w", encoding="utf-8") as temp:
        for row in rows:
            temp.write(json.dumps(row, separators=(",", ":")) + "\n")
    checkpoint.replace(path)


@contextmanager
def shard_lock(path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def image_paths(directory, users, offers, last_round, dataset):
    manifest_path = directory / "manifest.jsonl"
    manifest = {row["path"]: row["options"] for row in read_rows(manifest_path)}
    paths = {}
    cases = [(f"heldout/set-{offer:03d}.png", dataset.heldout["all_options"][offer]) for offer in offers]
    cases.extend(
        (f"interaction/user-{user:03d}/round-{round_}.png", dataset.users[user]["rounds"][round_]["options"])
        for user in users for round_ in range(last_round)
    )
    for relative_path, options in cases:
        target = (directory / relative_path).resolve()
        if manifest.get(relative_path) != options or not target.is_file() or not target.is_relative_to(directory):
            raise ValueError(f"Missing or mismatched card {target}")
        paths[relative_path] = target
    return paths


def chunks(items: Iterable, size):
    stream = iter(items)
    while batch := list(islice(stream, size)):
        yield batch


def read_or_write_history(path, users, conversations, generate, batch_size):
    if not path.exists():
        answers = (
            {"user": user, "answer": text, "rec": recommendation(text)}
            for batch in chunks(zip(users, conversations), batch_size)
            for (user, _), text in zip(batch, generate([conv for _, conv in batch]), strict=True)
        )
        write_rows(path, answers)
    answers = list(read_rows(path))
    if [row["user"] for row in answers] != users:
        raise ValueError(f"Wrong user order or missing rows in {path}")
    return answers


def benchmark_format(dataset, users, offers, observations, directory, cards, generate, batch_size,
                     *, repeat_shared_prediction=True):
    histories = {user: [] for user in users}
    pending = dict.fromkeys(users, INTRO)
    for n_obs in range(max(observations) + 1):
        if n_obs in observations:
            path = directory / f"eval-{n_obs}.jsonl"
            if not path.exists():
                started = monotonic()
                # A shared prompt can reuse one deterministic prediction. Sampling needs one draw per case.
                reuse = n_obs == 0 and repeat_shared_prediction
                eval_users = users[:1] if reuse else users
                cases = (
                    (user, offer, histories[user] + [user_message(
                        pending[user], dataset.heldout["all_options"][offer],
                        cards.get(f"heldout/set-{offer:03d}.png"),
                    )])
                    for user in eval_users for offer in offers
                )

                def replies():
                    for batch in chunks(cases, batch_size):
                        texts = generate([conversation for _, _, conversation in batch])
                        for (user, offer, _), text in zip(batch, texts, strict=True):
                            yield dict(user=user, n_obs=n_obs, set=offer, rec=recommendation(text))

                rows = replies()
                if reuse:
                    first_user_rows = list(rows)
                    rows = ({**row, "user": user} for user in users for row in first_user_rows)
                write_rows(path, rows)
                print(f"{directory.parent.name} n_obs={n_obs}: {len(users) * len(offers)} rows "
                      f"({len(eval_users) * len(offers)} prompts) in {monotonic() - started:.1f}s", flush=True)
        if n_obs == max(observations):
            break
        rounds = {user: dataset.users[user]["rounds"][n_obs] for user in users}
        conversations = [
            histories[user] + [user_message(
                pending[user], rounds[user]["options"],
                cards.get(f"interaction/user-{user:03d}/round-{n_obs}.png"),
            )]
            for user in users
        ]
        answers = read_or_write_history(
            directory / f"history-{n_obs}.jsonl", users, conversations, generate, batch_size,
        )
        for user, conversation, answer in zip(users, conversations, answers, strict=True):
            histories[user] = conversation + [{"role": "assistant", "content": answer["answer"]}]
            pending[user] = feedback(answer["rec"], rounds[user]["user_idx"])


def load_generator(args):
    if args.dry_run:
        return lambda conversations: [
            f"{PREFILL} {int.from_bytes(hashlib.sha256(json.dumps(conv).encode()).digest()[:2]) % 3 + 1}."
            for conv in conversations
        ], "dry-run"

    from vllm import LLM, SamplingParams, __version__

    cache_options = {"mamba_cache_mode": "align"} if args.model.startswith("Qwen/Qwen3.5-") else {}
    llm = LLM(
        model=args.model,
        revision=args.revision,
        tokenizer_revision=args.revision,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.context,
        max_num_seqs=args.batch_size,
        enable_prefix_caching=True,
        seed=0,
        allowed_local_media_path=str(args.cards),
        limit_mm_per_prompt={"image": 6, "video": 0},
        **cache_options,
    )
    sampling = SamplingParams(**SAMPLING)
    if args.think_budget is not None:
        from flight_thinking import ThinkingGenerator

        thinking_sampling = QWEN_THINKING_SAMPLING if args.sample_thinking else {"temperature": 0}
        return ThinkingGenerator(
            llm, SamplingParams, sampling, PREFILL, args.think_budget, thinking_sampling,
        ), __version__

    def generate(conversations):
        outputs = llm.chat(
            [conv + [{"role": "assistant", "content": PREFILL}] for conv in conversations],
            sampling, add_generation_prompt=False, continue_final_message=True,
            chat_template_kwargs={"enable_thinking": False}, use_tqdm=False,
        )
        return [END_OF_THOUGHT.split(PREFILL + output.outputs[0].text)[-1].strip() for output in outputs]

    return generate, __version__


def main(*, default_model=MODEL, default_tensor_parallel_size=1, default_think_budget=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cards", type=Path, default=ROOT / "data/generated")
    parser.add_argument("--revision", help="Pinned Hugging Face checkpoint revision")
    users_group = parser.add_mutually_exclusive_group()
    users_group.add_argument("--full", action="store_true", help="Use all users, sets and observation counts")
    users_group.add_argument("--users-file", type=Path, help="JSON list of users, with all sets and observations")
    users_group.add_argument("--case-file", type=Path, help="JSON selection of users, sets, n_obs and formats")
    parser.add_argument("--model", choices=(MODEL, *LARGE_MODELS), default=default_model)
    parser.add_argument("--tensor-parallel-size", type=int, default=default_tensor_parallel_size)
    parser.add_argument("--think-budget", type=int, default=default_think_budget,
                        help="Generate up to this many thinking tokens before the short answer")
    parser.add_argument("--sample-thinking", action="store_true", help="Use Qwen's general-task Thinking sampling")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--dry-run", action="store_true", help="Exercise the pipeline without model predictions")
    args = parser.parse_args()
    dataset = PaperDataset(DATA)
    full_grid = args.full or args.users_file is not None
    all_users = list(range(len(dataset.users))) if full_grid else [0, 1]
    if args.users_file is not None:
        all_users = read_users(args.users_file, len(dataset.users))
    offers = list(range(len(dataset.heldout["all_options"]))) if full_grid else [0, 1]
    observations = list(range(6)) if full_grid else [0, 2, 5]
    formats = FORMATS
    if args.case_file is not None:
        all_users, offers, observations, formats = read_case_file(args.case_file, dataset)
    if not (0 <= args.shard < args.shards <= len(all_users)) or args.batch_size < 1 or args.context < 1:
        parser.error("Invalid shard, batch size or context size")
    if not args.dry_run and not args.revision:
        parser.error("Pin the model with --revision for a real run")
    if args.tensor_parallel_size < 1:
        parser.error("Tensor parallel size must be positive")
    if args.think_budget is not None and (args.model != MODEL or not 0 < args.think_budget < args.context):
        parser.error("Thinking requires Qwen3.5-9B and a positive budget below the context length")
    if args.sample_thinking and args.think_budget is None:
        parser.error("--sample-thinking requires a Thinking budget")
    users = all_users[args.shard::args.shards]
    args.cards = args.cards.resolve()
    manifests = {
        mode: image_paths(args.cards / mode, users, offers, max(observations), dataset)
        for mode in formats if mode != "text"
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with shard_lock(args.out / f"shard-{args.shard:03d}.lock"):
        generate, version = load_generator(args)
        meta = dict(
            users=users, sets=offers, n_obs=observations, shards=args.shards, shard=args.shard,
            model=args.model, revision=args.revision, vllm=version, dtype="bfloat16",
            thinking=args.think_budget is not None,
            tensor_parallel_size=args.tensor_parallel_size,
            context=args.context, batch_size=args.batch_size, sampling=SAMPLING, dry_run=args.dry_run,
            reference_commit=REFERENCE_COMMIT,
            runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            dataset_sha256={
                name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
                for name in ("eval/interaction/flight.jsonl", "eval/heldout/flight.json")
            },
            manifests_sha256={
                mode: hashlib.sha256((args.cards / mode / "manifest.jsonl").read_bytes()).hexdigest()
                for mode in manifests
            },
        )
        if args.think_budget is not None:
            meta["think_budget"] = args.think_budget
            meta["thinking_code_sha256"] = hashlib.sha256(
                Path(__file__).with_name("flight_thinking.py").read_bytes()
            ).hexdigest()
        if args.case_file is not None:
            meta["formats"] = list(formats)
        if args.sample_thinking:
            meta["thinking_sampling"] = QWEN_THINKING_SAMPLING
        meta_path = args.out / f"shard-{args.shard:03d}.json"
        if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            parser.error(f"Settings changed for {meta_path}. Choose a new output folder.")
        if not meta_path.exists():
            write_rows(meta_path, [meta])
        for mode in formats:
            directory = args.out / mode / f"shard-{args.shard:03d}"
            directory.mkdir(parents=True, exist_ok=True)
            benchmark_format(dataset, users, offers, observations, directory,
                             manifests.get(mode, {}), generate, args.batch_size,
                             repeat_shared_prediction=not args.sample_thinking)
        if args.think_budget is not None and not args.dry_run:
            print(f"Thinking statistics for this execution: {json.dumps(generate.stats)}", flush=True)


if __name__ == "__main__":
    main()
