import argparse
from pathlib import Path
import torch
import yaml
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_scheduler
)
from accelerate import Accelerator
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

from torch.optim import AdamW

from finetune_utils import set_seed, save_config
from collators import DataCollatorForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # reproducibility
    set_seed(cfg["seed"])
    save_config(cfg, str(out_dir))

    accelerator = Accelerator(
        mixed_precision="fp16" if torch.cuda.is_available() else "no"
    )

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Model
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        load_in_4bit=cfg["bitsandbytes"]["load_in_4bit"]
    )

    model = prepare_model_for_kbit_training(model)

    # LoRA
    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        target_modules=cfg["lora"]["target_modules"],
        lora_dropout=cfg["lora"]["dropout"],
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Dataset
    dataset = load_dataset("json", data_files=cfg["dataset_path"])["train"]

    collator = DataCollatorForCausalLM(
        tokenizer=tokenizer,
        max_length=cfg["max_length"]
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg["per_device_train_batch_size"],
        shuffle=True,
        collate_fn=collator
    )

    optimizer = AdamW(model.parameters(), lr=float(cfg["learning_rate"]))

    model, optimizer, dataloader = accelerator.prepare(
        model, optimizer, dataloader
    )

    max_steps = len(dataloader) * cfg["train_epochs"]
    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=cfg["warmup_steps"],
        num_training_steps=max_steps
    )

    # Training loop
    global_step = 0
    model.train()

    for epoch in range(cfg["train_epochs"]):
        for batch in dataloader:
            outputs = model(**batch)
            loss = outputs.loss
            accelerator.backward(loss)

            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            if global_step % 10 == 0:
                accelerator.print(
                    f"epoch={epoch} step={global_step} loss={loss.item():.4f}"
                )

        if accelerator.is_main_process:
            model.save_pretrained(out_dir / f"checkpoint-epoch-{epoch}")

    if accelerator.is_main_process:
        model.save_pretrained(out_dir / "final_lora")
        accelerator.print("✅ Training complete")


if __name__ == "__main__":
    main()
