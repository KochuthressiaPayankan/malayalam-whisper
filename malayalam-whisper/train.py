import json

import jiwer
import matplotlib.pyplot as plt
import torch
from datasets import Audio, load_dataset
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

from text_utils import normalize

BASE, OUT = "openai/whisper-small", "whisper-small-ml"

processor = WhisperProcessor.from_pretrained(BASE, language="malayalam", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(BASE)
model.generation_config.language = "malayalam"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
model.config.use_cache = False

data = load_dataset("vrclc/openslr63")
print(data)
text_col = next(c for c in ("sentence", "text", "transcription", "transcript")
                if c in data["train"].column_names)


def prepare(row):
    audio = row["audio"]
    return {
        "input_features": processor.feature_extractor(
            audio["array"], sampling_rate=16000).input_features[0],
        "labels": processor.tokenizer(row[text_col]).input_ids,
    }


def encode(split):
    split = split.cast_column("audio", Audio(sampling_rate=16000))
    return split.map(prepare, remove_columns=split.column_names)


# Validation comes out of train. The test split (unseen speakers) is used only for final numbers.
parts = data["train"].train_test_split(test_size=0.05, seed=42)
train, val, test = encode(parts["train"]), encode(parts["test"]), encode(data["test"])


def collate(rows):
    batch = processor.feature_extractor.pad(
        [{"input_features": r["input_features"]} for r in rows], return_tensors="pt")
    labels = processor.tokenizer.pad(
        [{"input_ids": r["labels"]} for r in rows], return_tensors="pt")
    ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
    if (ids[:, 0] == model.config.decoder_start_token_id).all():
        ids = ids[:, 1:]
    batch["labels"] = ids
    return batch


def metrics(pred):
    labels = pred.label_ids.copy()
    labels[labels == -100] = processor.tokenizer.pad_token_id
    decode = lambda x: [normalize(t) for t in
                        processor.batch_decode(x, skip_special_tokens=True)]
    refs, hyps = decode(labels), decode(pred.predictions)
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps)}


args = Seq2SeqTrainingArguments(
    output_dir=OUT, per_device_train_batch_size=16, per_device_eval_batch_size=8,
    learning_rate=1e-5, warmup_steps=100, max_steps=1500,
    gradient_checkpointing=False, fp16=torch.cuda.is_available(),
    eval_strategy="steps", eval_steps=250, save_steps=250, logging_steps=25,
    predict_with_generate=True, generation_max_length=225,
    load_best_model_at_end=True, metric_for_best_model="wer",
    greater_is_better=False, save_total_limit=2, report_to="none",
)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                         data_collator=collate, compute_metrics=metrics,
                         processing_class=processor.feature_extractor)

before = trainer.evaluate(test, metric_key_prefix="test")
trainer.train()
after = trainer.evaluate(test, metric_key_prefix="test")

trainer.save_model(OUT)
processor.save_pretrained(OUT)
with open("results.json", "w") as f:
    json.dump({"before": before, "after": after}, f, indent=2)
print(f"WER {before['test_wer']:.3f} -> {after['test_wer']:.3f}")
print(f"CER {before['test_cer']:.3f} -> {after['test_cer']:.3f}")

for key, label in (("loss", "train loss"), ("eval_loss", "validation loss")):
    points = [(h["step"], h[key]) for h in trainer.state.log_history if key in h]
    plt.plot(*zip(*points), label=label)
plt.xlabel("step")
plt.legend()
plt.savefig("loss_curves.png", dpi=150)
