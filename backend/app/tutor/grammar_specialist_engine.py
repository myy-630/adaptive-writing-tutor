"""Offline specialist inference primitives, loaded only in the research worker."""

from collections import Counter


def chunks(words, tokenizer, limit):
    encoding = tokenizer(words, is_split_into_words=True, add_special_tokens=False)
    lengths = Counter(encoding.word_ids())
    assert set(lengths) == set(range(len(words)))
    batch = []
    size = 0
    for i, word in enumerate(words):
        if lengths[i] > limit:
            raise ValueError("One word exceeds the specialist context")
        if size + lengths[i] > limit:
            yield batch
            batch, size = [], 0
        batch.append(word)
        size += lengths[i]
    if batch:
        yield batch


def load_specialist(model_dir):
    from unittest.mock import patch

    import torch
    from gector import GECToR, GECToRConfig, load_verb_dict
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer, RobertaConfig

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    cfg = GECToRConfig.from_pretrained(model_dir, local_files_only=True)
    base = RobertaConfig.from_json_file(str(model_dir / "base-config.json"))
    # The checkpoint includes the entire encoder. Construct its architecture locally,
    # then require every tensor to load from the pinned specialist checkpoint.
    with (
        patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer),
        patch.object(
            AutoModel,
            "from_pretrained",
            side_effect=lambda _id, **kw: AutoModel.from_config(base, **kw),
        ),
    ):
        model = GECToR(cfg)
    weights = load_file(str(model_dir / "model.safetensors"))
    # Earlier Transformers versions serialized the fixed position-id buffer.
    position_ids = weights.pop("bert.embeddings.position_ids", None)
    if position_ids is not None:
        assert torch.equal(position_ids, model.bert.embeddings.position_ids)
    model.load_state_dict(weights, strict=True)
    del weights
    model.eval()
    encode, decode = load_verb_dict(str(model_dir / "verb-form-vocab.txt"))
    return model, tokenizer, encode, decode


def token_edit(tokens, i, label, encode, decode):
    from gector.predict import process_token

    if label.startswith("$APPEND_"):
        return i + 1, i + 1, [label.removeprefix("$APPEND_")]
    if i < 0 or label in {"$KEEP", "<PAD>", "<OOV>"}:
        return None
    if label == "$DELETE":
        return i, i + 1, []
    if label.startswith("$MERGE_"):
        if i + 1 >= len(tokens) or label not in {"$MERGE_SPACE", "$MERGE_HYPHEN"}:
            return None
        joiner = "-" if label == "$MERGE_HYPHEN" else ""
        return i, i + 2, [tokens[i] + joiner + tokens[i + 1]]
    result = process_token(tokens[i], label, encode, decode)
    if not result or result == tokens[i]:
        return None
    return i, i + 1, result.split()


def infer_tags(inputs, model, tokenizer, encode, decode):
    import torch

    cfg = model.config
    queue = []
    for key, words in inputs.items():
        start = 0
        for part in chunks(words, tokenizer, cfg.max_length - 8):
            queue.append((key, start, part))
            start += len(part)
    queue.sort(key=lambda row: len(row[2]))
    results = {k: [] for k in inputs}
    for base in range(0, len(queue), 12):
        group = queue[base : base + 12]
        batch = tokenizer(
            [["$START", *part] for _, _, part in group],
            return_tensors="pt",
            padding=True,
            is_split_into_words=True,
            add_special_tokens=not cfg.is_official_model,
        )
        assert batch["input_ids"].shape[1] <= cfg.max_length
        with torch.inference_mode():
            y = model(batch["input_ids"], batch["attention_mask"])
            prob = y.logits_labels.softmax(-1)
            conf, labels = prob.topk(6, dim=-1)
            keep = prob[:, :, cfg.label2id[cfg.keep_label]]
            det = y.logits_d.softmax(-1)[:, :, cfg.d_label2id[cfg.incorrect_label]]
        for b, (key, offset, words) in enumerate(group):
            prev = None
            for j, idx in enumerate(batch.word_ids(b)):
                if idx is None or idx == prev:
                    continue
                prev = idx
                for rank, (p, lid) in enumerate(
                    zip(conf[b, j].tolist(), labels[b, j].tolist(), strict=False)
                ):
                    if p < 0.01:
                        break
                    label = cfg.id2label[lid]
                    op = token_edit(words, idx - 1, label, encode, decode)
                    if op is None:
                        continue
                    a, end, fix = op
                    results[key].append(
                        [
                            offset + a,
                            offset + end,
                            fix,
                            label,
                            round(p, 6),
                            round(keep[b, j].item(), 6),
                            round(det[b, j].item(), 6),
                            rank,
                        ]
                    )
    return results
