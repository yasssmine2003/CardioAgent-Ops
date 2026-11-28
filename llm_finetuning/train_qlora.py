"""QLoRA fine-tuning (Unsloth + TRL) of Qwen-2.5-7B-Instruct or Llama-3.1-8B-Instruct.

Meant for a free Colab / Kaggle GPU (T4 16 GB): a 7B model does not fit in 4 GB for training.

    python train_qlora.py --family qwen                 # Qwen-2.5-7B-Instruct, 4-bit QLoRA
    python train_qlora.py --family llama --epochs 2     # Llama-3.1-8B-Instruct

Outputs (in --out):
    adapter/            LoRA adapter
    gguf/               quantised GGUF for Ollama (q4_k_m)  -> served by llm-server
    loss_curve.png/csv  training + validation loss
MLflow: loss, params and artifacts are logged (local ./mlruns unless MLFLOW_TRACKING_URI is set).
"""
import argparse
import csv
import json
import os
from pathlib import Path

FAMILIES = {
    "qwen": dict(
        model="unsloth/Qwen2.5-7B-Instruct-bnb-4bit", template="qwen-2.5",
        instruction="<|im_start|>user\n", response="<|im_start|>assistant\n"),
    "llama": dict(
        model="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", template="llama-3.1",
        instruction="<|start_header_id|>user<|end_header_id|>\n\n",
        response="<|start_header_id|>assistant<|end_header_id|>\n\n"),
}

p = argparse.ArgumentParser()
p.add_argument("--family", choices=FAMILIES, default="qwen")
p.add_argument("--model", default=None, help="override the Hugging Face model id")
p.add_argument("--train", default="data/train.jsonl")
p.add_argument("--val", default="data/val.jsonl")
p.add_argument("--out", default="outputs")
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--max-seq", type=int, default=2048)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--batch", type=int, default=2)
p.add_argument("--accum", type=int, default=4)
p.add_argument("--no-gguf", action="store_true")
args = p.parse_args()
cfg = FAMILIES[args.family]
model_id = args.model or cfg["model"]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "cardio-llm-finetuning")
os.environ.setdefault("HF_MLFLOW_LOG_ARTIFACTS", "0")

# Unsloth must be imported before transformers / trl
from unsloth import FastLanguageModel                                   # noqa: E402
from unsloth.chat_templates import get_chat_template, train_on_responses_only  # noqa: E402
from datasets import load_dataset                                       # noqa: E402
from trl import SFTConfig, SFTTrainer                                   # noqa: E402
import mlflow                                                           # noqa: E402

# --- model: 4-bit base + LoRA adapters (this is "QLoRA") -----------------------
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id, max_seq_length=args.max_seq, dtype=None, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model, r=args.rank, lora_alpha=args.rank, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407)
tokenizer = get_chat_template(tokenizer, chat_template=cfg["template"])

# --- data: chat messages -> one training string ---------------------------------
data = load_dataset("json", data_files={"train": args.train, "validation": args.val})
data = data.map(lambda b: {"text": [
    tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
    for m in b["messages"]]}, batched=True)

trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    train_dataset=data["train"], eval_dataset=data["validation"],
    args=SFTConfig(
        output_dir=str(out / "checkpoints"), dataset_text_field="text",
        max_seq_length=args.max_seq, per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum, num_train_epochs=args.epochs,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.05,
        weight_decay=0.01, optim="adamw_8bit", logging_steps=5,
        eval_strategy="steps", eval_steps=20, save_strategy="no",
        seed=3407, report_to="mlflow", run_name=f"qlora-{args.family}"))
# the loss is computed on the assistant's answer only, not on the prompt/context
trainer = train_on_responses_only(
    trainer, instruction_part=cfg["instruction"], response_part=cfg["response"])

with mlflow.start_run(run_name=f"qlora-{args.family}") if mlflow.active_run() is None else mlflow.active_run():
    mlflow.log_params({"base_model": model_id, "lora_rank": args.rank, "lr": args.lr,
                       "epochs": args.epochs, "max_seq": args.max_seq,
                       "effective_batch": args.batch * args.accum,
                       "train_examples": len(data["train"]), "val_examples": len(data["validation"]),
                       "quantisation": "4-bit NF4 (QLoRA)"})
    result = trainer.train()
    mlflow.log_metric("final_train_loss", result.training_loss)

    # --- loss curve (spec: "suivi des courbes de perte sous MLflow") -------------
    hist = trainer.state.log_history
    with open(out / "loss_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "train_loss", "eval_loss"])
        for h in hist:
            if "loss" in h or "eval_loss" in h:
                w.writerow([h["step"], h.get("loss", ""), h.get("eval_loss", "")])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    plt.figure(figsize=(7, 4))
    plt.plot(*zip(*tr), label="train")
    if ev:
        plt.plot(*zip(*ev), label="validation", marker="o")
    plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(out / "loss_curve.png", dpi=130)
    mlflow.log_artifact(str(out / "loss_curve.png"))
    mlflow.log_artifact(str(out / "loss_curve.csv"))

    model.save_pretrained(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    mlflow.log_artifacts(str(out / "adapter"), artifact_path="adapter")

    if not args.no_gguf:   # 4-bit GGUF for the Ollama llm-server
        model.save_pretrained_gguf(str(out / "gguf"), tokenizer, quantization_method="q4_k_m")

print(json.dumps({"final_train_loss": result.training_loss,
                  "outputs": str(out.resolve())}, indent=2))
