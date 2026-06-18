"""Starter SFT training entrypoint for the class project.

This file is intentionally incomplete. Students are expected to implement
`train(...)` while reusing the data/model setup provided here.
"""

import sys
from pathlib import Path

# Allow `python sft_trainer/sft.py` to resolve imports from project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import gc
import argparse
import os
from sft_trainer.sft_dataset import get_dataloaders
import wandb
import torch.nn.functional as F
import tqdm.auto as tqdm
# os.environ['WANDB_MODE'] = 'offline'

def get_model(model_name, device='cuda', use_gradient_checkpointing=True):
    """Load policy model + tokenizer for SFT training."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Enable gradient checkpointing to reduce memory (trades compute for memory)
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")
    
    model.train()
    return model, tokenizer

def clear_cache(model):
    """Best-effort GPU/CPU cache cleanup between heavy steps."""
    torch.cuda.empty_cache()
    gc.collect()

def save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir):
    """Save model/tokenizer plus optimizer/scheduler states."""
    os.makedirs(output_dir, exist_ok=True)

    model_dir = os.path.join(output_dir, 'model')
    os.makedirs(model_dir, exist_ok=True)

    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"Model and tokenizer saved to {model_dir}")

    torch.save({
        'scheduler': scheduler.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, os.path.join(output_dir, 'train_states.pth'))
    print(f"Model saved to {output_dir}")

def train(
    model, 
    tokenizer, 
    train_dataloader, 
    test_dataloader, 
    optimizer, 
    scheduler, 
    num_epochs, 
    device='cuda', 
    save_model=1, 
    output_dir='sft_model', 
    gradient_accumulation_steps=1, 
    gradient_clipping=1.0
):
    # TODO(student): implement the SFT optimization loop.
    # Expected high-level flow:
    # 1) Forward pass on `input_ids` and compute token-level log-probs.
    # 2) Mask loss to response tokens only using `is_response_token`.
    # 3) Backprop, optionally clip gradients, then optimizer/scheduler steps.
    # 4) Periodically evaluate on `test_dataloader` and log metrics to W&B.
    # 5) Save checkpoints under `output_dir` when requested.
    
    test_iter = iter(test_dataloader)

    for epoch in range(num_epochs):
        model.train()

        batch_count = 0
        training_loss_sum = 0
        training_correct_tokens = 0
        training_total_tokens = 0

        for batch in train_dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            is_response_token = batch["is_response_token"].to(device)
                        
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            # outputs.logits has shape (batch, seq len, vocab size)
            logits = outputs.logits[:, :-1, :].reshape(-1, outputs.logits.size(-1)) # (batch * (seq_len - 1), vocab size)
            true_labels = input_ids[:, 1:].reshape(-1) # (batch * (seq_len - 1), )
            is_response_token = is_response_token[:, 1:].reshape(-1)

            
            loss = F.cross_entropy(logits, true_labels, reduction='none')

            # 2) Mask loss to response tokens only using `is_response_token`.
            masked_loss = (loss * is_response_token).sum()
            num_response_tokens = is_response_token.sum()
            
            batch_avg_loss = masked_loss/num_response_tokens
            avg_loss = batch_avg_loss/gradient_accumulation_steps
            avg_loss.backward()
            
            with torch.no_grad():
                preds = torch.argmax(logits, dim=-1)
                correct = (preds == true_labels) & is_response_token.bool()
                training_correct_tokens += correct.sum().item()
                training_total_tokens += is_response_token.sum().item()
                training_loss_sum += masked_loss.item()



            if (batch_count+1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
          
            if batch_count % 10 == 0:
                avg_train_acc = training_correct_tokens/training_total_tokens
                wandb.log({"training loss":batch_avg_loss.item(), "training token acc": avg_train_acc})

            batch_count += 1

            # as per Ed, sample random eval batch for each train batch
            model.eval()
            with torch.no_grad():
                try:
                    test_batch = next(test_iter)
                except StopIteration:
                    test_iter = iter(test_dataloader)
                    test_batch = next(test_iter)
                
                input_ids = test_batch["input_ids"].to(device)
                attention_mask = test_batch["attention_mask"].to(device)
                is_response_token = test_batch["is_response_token"].to(device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits[:, :-1, :].reshape(-1, outputs.logits.size(-1))
                true_labels = input_ids[:, 1:].reshape(-1)
                is_response_token = is_response_token[:, 1:].reshape(-1)

                loss = F.cross_entropy(logits, true_labels, reduction='none')
                masked_loss = (loss * is_response_token).sum()
                num_response_tokens = is_response_token.sum()
                
                val_loss = masked_loss.item()/num_response_tokens.item()
                
                preds = torch.argmax(logits, dim=-1)
                num_correct_tokens = ((preds == true_labels) & is_response_token.bool()).sum().item()
                val_acc = num_correct_tokens/num_response_tokens.item()
                
                wandb.log({"interleaved val loss": val_loss, "interleaved val token acc": val_acc})
            
            model.train()
            
        print(f"Epoch {epoch} training loss: {training_loss_sum/training_total_tokens}")
        print(f"Epoch {epoch} training token acc: {training_correct_tokens/training_total_tokens}")


        model.eval()
        validation_loss_sum = 0
        validation_total_tokens = 0
        validation_correct_tokens = 0

        with torch.no_grad():
            for batch in test_dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                is_response_token = batch["is_response_token"].to(device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits # shape (batch, seq len, vocab size)

                logits = logits[:, :-1, :].reshape(-1, logits.size(-1)) # (batch * (seq_len - 1), vocab size)
                true_labels = input_ids[:, 1:].reshape(-1) # (batch * (seq_len - 1), )
                is_response_token = is_response_token[:, 1:].reshape(-1)

                loss = F.cross_entropy(logits, true_labels, reduction='none') # label wise loss

                # 2) Mask loss to response tokens only using `is_response_token`.
                masked_loss = (loss * is_response_token).sum() # a single float
                num_response_tokens = is_response_token.sum()

                validation_loss_sum += masked_loss.item()
                validation_total_tokens += num_response_tokens.item()

                # get val token accuracy
                preds = torch.argmax(logits, dim=-1)
                validation_correct_tokens += ((preds == true_labels) & is_response_token.bool()).sum().item()


            avg_val_loss = validation_loss_sum/validation_total_tokens
            avg_val_acc = validation_correct_tokens/validation_total_tokens
            
            print(f"Epoch {epoch} validation loss: {avg_val_loss}")
            print(f"Epoch {epoch} validation token acc: {avg_val_acc}")
            wandb.log({"validation loss": avg_val_loss, "validation token acc": avg_val_acc})


    if save_model:
        save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--dataset_name', type=str, default='Asap7772/cog_behav_all_strategies')
    parser.add_argument('--output_dir', type=str, default='sft_model')
    parser.add_argument('--max_prompt_length', type=int, default=512)
    parser.add_argument('--max_response_length', type=int, default=1024)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--num_epochs', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=5e-6)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_ratio', type=float, default=0.05)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--wandb_project', type=str, default='sft_default_project')
    parser.add_argument('--wandb_name', type=str, default='test')
    parser.add_argument('--save_model', type=int, default=1)
    parser.add_argument('--gradient_checkpointing', type=int, default=1)
    parser.add_argument('--gradient_clipping', type=float, default=1.0)
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_name)
    wandb.config.update(vars(args))

    model, tokenizer = get_model(args.model_name, args.device, use_gradient_checkpointing=args.gradient_checkpointing)

    dataloaders = get_dataloaders(
        dataset_name=args.dataset_name, 
        tokenizer=tokenizer, 
        max_prompt_length=args.max_prompt_length, 
        max_response_length=args.max_response_length, 
        batch_size=args.batch_size, 
        splits=['train', 'test'],
        pin_memory=True,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    train_dataloader, test_dataloader = dataloaders['train'], dataloaders['test']
    # Scheduler steps happen only after an optimizer step, so account for
    # gradient accumulation when estimating total training steps.
    num_steps = len(train_dataloader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(num_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps)

    full_output_dir = os.path.join(args.output_dir, args.wandb_project, args.wandb_name)
    os.makedirs(full_output_dir, exist_ok=True)

    train(
        model, 
        tokenizer, 
        train_dataloader, 
        test_dataloader, 
        optimizer, 
        scheduler, 
        args.num_epochs, 
        args.device, 
        args.save_model, 
        full_output_dir, 
        args.gradient_accumulation_steps, 
        args.gradient_clipping
    )

if __name__ == "__main__":
    main()
