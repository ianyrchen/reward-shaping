"""Starter IPO training entrypoint for the class project.

This script wires model loading, data loading, and optimizer setup.
Students are expected to implement `train(...)` for the IPO objective.
"""

import sys
from pathlib import Path

# Allow `python ipo_trainer/ipo.py` to resolve imports from project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import gc
import argparse
import os
from ipo_trainer.ipo_dataset import get_dataloaders
import wandb
import torch.nn.functional as F
import tqdm.auto as tqdm
import copy
# os.environ['WANDB_MODE'] = 'offline'

def get_model(model_name, device, use_gradient_checkpointing=True):
    """Load trainable policy model and frozen reference model."""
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

    # IPO compares policy preferences to a fixed baseline policy.
    reference_model = copy.deepcopy(model)
    for param in reference_model.parameters():
        param.requires_grad = False
    reference_model.eval()
    return model, tokenizer, reference_model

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


# my helper function (hopefully ok to have helpers?)
@torch.no_grad()
def evaluate_full_test_set(model, reference_model, dataloader, device, beta, average_logps=False):
    
    model.eval()
    reference_model.eval()
    
    all_losses = []
    
    for batch in dataloader:
        input_ids_w = batch["input_ids_w"].to(device)
        attention_mask_w = batch["attention_mask_w"].to(device)
        is_response_token_w = batch["is_response_token_w"].to(device)
        input_ids_l = batch["input_ids_l"].to(device)
        attention_mask_l = batch["attention_mask_l"].to(device)
        is_response_token_l = batch["is_response_token_l"].to(device)
        
        outputs_w = model(input_ids=input_ids_w, attention_mask=attention_mask_w)
        logits_w = outputs_w.logits[:, :-1, :]
        logprobs_w = F.log_softmax(logits_w, dim=-1)
        labels_w = input_ids_w[:, 1:].unsqueeze(-1)
        token_logprobs_w = torch.gather(logprobs_w, dim=2, index=labels_w).squeeze(-1)
        mask_w = is_response_token_w[:, 1:]
        log_pi_theta_yw = (token_logprobs_w * mask_w).sum(dim=1)
        
        ref_outputs_w = reference_model(input_ids=input_ids_w, attention_mask=attention_mask_w)
        ref_logits_w = ref_outputs_w.logits[:, :-1, :]
        ref_logprobs_w = F.log_softmax(ref_logits_w, dim=-1)
        token_logprobs_wr = torch.gather(ref_logprobs_w, dim=2, index=labels_w).squeeze(-1)
        log_pi_ref_yw = (token_logprobs_wr * mask_w).sum(dim=1)
        
        outputs_l = model(input_ids=input_ids_l, attention_mask=attention_mask_l)
        logits_l = outputs_l.logits[:, :-1, :]
        logprobs_l = F.log_softmax(logits_l, dim=-1)
        labels_l = input_ids_l[:, 1:].unsqueeze(-1)
        token_logprobs_l = torch.gather(logprobs_l, dim=2, index=labels_l).squeeze(-1)
        mask_l = is_response_token_l[:, 1:]
        log_pi_theta_yl = (token_logprobs_l * mask_l).sum(dim=1)
        
        ref_outputs_l = reference_model(input_ids=input_ids_l, attention_mask=attention_mask_l)
        ref_logits_l = ref_outputs_l.logits[:, :-1, :]
        ref_logprobs_l = F.log_softmax(ref_logits_l, dim=-1)
        token_logprobs_lr = torch.gather(ref_logprobs_l, dim=2, index=labels_l).squeeze(-1)
        log_pi_ref_yl = (token_logprobs_lr * mask_l).sum(dim=1)
        
        if average_logps:
            len_w = mask_w.sum(dim=1).clamp(min=1)
            len_l = mask_l.sum(dim=1).clamp(min=1)
            log_pi_theta_yw = log_pi_theta_yw / len_w
            log_pi_ref_yw = log_pi_ref_yw / len_w
            log_pi_theta_yl = log_pi_theta_yl / len_l
            log_pi_ref_yl = log_pi_ref_yl / len_l

        h = (log_pi_theta_yw - log_pi_ref_yw) - (log_pi_theta_yl - log_pi_ref_yl)
        inner = h - 1/(2*beta)
        batch_loss = (inner**2).mean().item()
        all_losses.append(batch_loss)
    
    model.train()
    if all_losses:
        return sum(all_losses) / len(all_losses) 
    else:
        return float('inf')


def train(
    model, 
    tokenizer, 
    reference_model,
    train_dataloader, 
    test_dataloader, 
    optimizer, 
    scheduler, 
    num_epochs, 
    device='cuda', 
    save_model=1, 
    output_dir='sft_model', 
    gradient_accumulation_steps=1, 
    gradient_clipping=1.0,
    beta=0.1,
    average_logps=False,
    loss_type='ipo',
):
    best_model = None
    best_full_test_loss = float('inf')
    reference_model.eval()
    
    test_iter = iter(test_dataloader)

    for epoch in range(num_epochs):
        model.train()

        batch_count = 0

        for batch in train_dataloader:
            input_ids_w = batch["input_ids_w"].to(device)
            attention_mask_w = batch["attention_mask_w"].to(device)
            is_response_token_w = batch["is_response_token_w"].to(device)
            input_ids_l = batch["input_ids_l"].to(device)
            attention_mask_l = batch["attention_mask_l"].to(device)
            is_response_token_l = batch["is_response_token_l"].to(device)
            
            # get pi_theta (y_w | x)
            outputs_w = model(input_ids=input_ids_w, attention_mask=attention_mask_w)
            logits_w = outputs_w.logits[:, :-1, :]  # (batch, seq_len-1, vocab_size)
            logprobs_w = F.log_softmax(logits_w, dim=-1) # (batch, seq_len-1, vocab_size)
            
            labels_w = input_ids_w[:, 1:].unsqueeze(-1) # (batch, seq_len-1, 1)
            token_logprobs_w = torch.gather(logprobs_w, dim=2, index=labels_w).squeeze(-1) # (batch, seq_len-1)
            mask_w = is_response_token_w[:, 1:]
            
            log_pi_theta_yw = (token_logprobs_w * mask_w).sum(dim=1)

            # get pi_ref (y_w | x)
            with torch.no_grad():
                outputs_wr = reference_model(input_ids=input_ids_w, attention_mask=attention_mask_w)
                logits_wr = outputs_wr.logits[:, :-1, :]  # (batch, seq_len-1, vocab_size)
                logprobs_wr = F.log_softmax(logits_wr, dim=-1) # (batch, seq_len-1, vocab_size)
                
                labels_wr = input_ids_w[:, 1:].unsqueeze(-1) # (batch, seq_len-1, 1)
                token_logprobs_wr = torch.gather(logprobs_wr, dim=2, index=labels_wr).squeeze(-1) # (batch, seq_len-1)
                
                log_pi_ref_yw = (token_logprobs_wr * mask_w).sum(dim=1)

            # get pi_theta (y_l | x)
            outputs_l = model(input_ids=input_ids_l, attention_mask=attention_mask_l)
            logits_l = outputs_l.logits[:, :-1, :]  # (batch, seq_len-1, vocab_size)
            logprobs_l = F.log_softmax(logits_l, dim=-1) # (batch, seq_len-1, vocab_size)
            
            labels_l = input_ids_l[:, 1:].unsqueeze(-1) # (batch, seq_len-1, 1)
            token_logprobs_l = torch.gather(logprobs_l, dim=2, index=labels_l).squeeze(-1) # (batch, seq_len-1)
            mask_l = is_response_token_l[:, 1:]

            log_pi_theta_yl = (token_logprobs_l * mask_l).sum(dim=1)

            # get pi_ref (y_l | x)
            with torch.no_grad():
                outputs_lr = reference_model(input_ids=input_ids_l, attention_mask=attention_mask_l)
                logits_lr = outputs_lr.logits[:, :-1, :]  # (batch, seq_len-1, vocab_size)
                logprobs_lr = F.log_softmax(logits_lr, dim=-1) # (batch, seq_len-1, vocab_size)
                
                labels_lr = input_ids_l[:, 1:].unsqueeze(-1) # (batch, seq_len-1, 1)
                token_logprobs_lr = torch.gather(logprobs_lr, dim=2, index=labels_lr).squeeze(-1) # (batch, seq_len-1)
                
                log_pi_ref_yl = (token_logprobs_lr * mask_l).sum(dim=1)

            if average_logps:
                len_w = mask_w.sum(dim=1).clamp(min=1)
                len_l = mask_l.sum(dim=1).clamp(min=1)
                log_pi_theta_yw = log_pi_theta_yw / len_w
                log_pi_ref_yw = log_pi_ref_yw / len_w
                log_pi_theta_yl = log_pi_theta_yl / len_l
                log_pi_ref_yl = log_pi_ref_yl / len_l

            h = (log_pi_theta_yw - log_pi_ref_yw) - (log_pi_theta_yl - log_pi_ref_yl)
            inner =  h - 1/(2*beta)
            loss = (inner**2).mean()

            wandb.log({
                "train_loss": loss.item(),
                "train_reward_margin": (beta*h).mean().item()
            })
            if batch_count % 100 == 0:
                print(f"Epoch {epoch}, batch {batch_count} train loss: {loss.item()}")
                print(f"Epoch {epoch}, batch {batch_count} train reward margin: {(beta*h).mean().item()}")

            try:
                test_batch = next(test_iter)
            except StopIteration:
                test_iter = iter(test_dataloader)
                test_batch = next(test_iter)

            with torch.no_grad():
                model.eval()
                test_input_ids_w = test_batch["input_ids_w"].to(device)
                test_attention_mask_w = test_batch["attention_mask_w"].to(device)
                test_is_response_token_w = test_batch["is_response_token_w"].to(device)
                test_input_ids_l = test_batch["input_ids_l"].to(device)
                test_attention_mask_l = test_batch["attention_mask_l"].to(device)
                test_is_response_token_l = test_batch["is_response_token_l"].to(device)

                # get pi_theta (y_w | x)
                test_outputs_w = model(input_ids=test_input_ids_w, attention_mask=test_attention_mask_w)
                test_logits_w = test_outputs_w.logits[:, :-1, :]
                test_logprobs_w = F.log_softmax(test_logits_w, dim=-1)
                test_labels_w = test_input_ids_w[:, 1:].unsqueeze(-1)
                test_token_logprobs_w = torch.gather(test_logprobs_w, dim=2, index=test_labels_w).squeeze(-1)
                test_mask_w = test_is_response_token_w[:, 1:]
                
                test_log_pi_theta_yw = (test_token_logprobs_w * test_mask_w).sum(dim=1)

                # get pi_ref (y_w | x)
                with torch.no_grad():
                    test_outputs_wr = reference_model(input_ids=test_input_ids_w, attention_mask=test_attention_mask_w)
                    test_logits_wr = test_outputs_wr.logits[:, :-1, :]
                    test_logprobs_wr = F.log_softmax(test_logits_wr, dim=-1)
                    test_labels_wr = test_input_ids_w[:, 1:].unsqueeze(-1)
                    test_token_logprobs_wr = torch.gather(test_logprobs_wr, dim=2, index=test_labels_wr).squeeze(-1)

                    test_log_pi_ref_yw = (test_token_logprobs_wr * test_mask_w).sum(dim=1)

                # get pi_theta (y_l | x)
                test_outputs_l = model(input_ids=test_input_ids_l, attention_mask=test_attention_mask_l)
                test_logits_l = test_outputs_l.logits[:, :-1, :]
                test_logprobs_l = F.log_softmax(test_logits_l, dim=-1)
                test_labels_l = test_input_ids_l[:, 1:].unsqueeze(-1)
                test_token_logprobs_l = torch.gather(test_logprobs_l, dim=2, index=test_labels_l).squeeze(-1)
                test_mask_l = test_is_response_token_l[:, 1:]

                test_log_pi_theta_yl = (test_token_logprobs_l * test_mask_l).sum(dim=1)

                # get pi_ref (y_l | x)
                with torch.no_grad():
                    test_outputs_lr = reference_model(input_ids=test_input_ids_l, attention_mask=test_attention_mask_l)
                    test_logits_lr = test_outputs_lr.logits[:, :-1, :]
                    test_logprobs_lr = F.log_softmax(test_logits_lr, dim=-1)
                    test_labels_lr = test_input_ids_l[:, 1:].unsqueeze(-1)
                    test_token_logprobs_lr = torch.gather(test_logprobs_lr, dim=2, index=test_labels_lr).squeeze(-1)

                    test_log_pi_ref_yl = (test_token_logprobs_lr * test_mask_l).sum(dim=1)

                if average_logps:
                    len_w = test_mask_w.sum(dim=1).clamp(min=1)
                    len_l = test_mask_l.sum(dim=1).clamp(min=1)
                    test_log_pi_theta_yw = test_log_pi_theta_yw / len_w
                    test_log_pi_ref_yw = test_log_pi_ref_yw / len_w
                    test_log_pi_theta_yl = test_log_pi_theta_yl / len_l
                    test_log_pi_ref_yl = test_log_pi_ref_yl / len_l

                test_h = (test_log_pi_theta_yw - test_log_pi_ref_yw) - (test_log_pi_theta_yl - test_log_pi_ref_yl)
                test_inner =  test_h - 1/(2*beta)
                test_loss = (test_inner**2).mean()
                
                wandb.log({
                    "test_loss_single_batch": test_loss.item(),
                    "test_reward_margin_single_batch": (beta*test_h).mean().item()
                })
                if batch_count % 100 == 0:
                    print(f"Epoch {epoch}, batch {batch_count} test loss (single batch): {test_loss.item()}")
                    print(f"Epoch {epoch}, batch {batch_count} test reward margin (single batch): {(beta*test_h).mean().item()}")
            model.train()


            loss = loss/gradient_accumulation_steps
            loss.backward()

            if (batch_count+1) % gradient_accumulation_steps == 0:
                if gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
          
            batch_count += 1
            
         
            '''
            # full test set eval
            if batch_count % 1000 == 0 and batch_count > 0:
                full_test_loss = evaluate_full_test_set(model, reference_model, test_dataloader, device, beta, average_logps)
                
                wandb.log({"full_test_loss": full_test_loss})
                wandb.log({"eval_batch_count": batch_count})
                print(f"batch {batch_count} full test loss: {full_test_loss}\n")
                
                if full_test_loss < best_full_test_loss:
                    best_full_test_loss = full_test_loss
                    best_model = {name: param.data.clone() for name, param in model.named_parameters()}
                    print(f"new best model on batch {batch_count} with full_test_loss {best_full_test_loss}")
                    save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir)
            '''
   
    if save_model:
        if best_model is not None:
            for name, param in model.named_parameters():
                if name in best_model:
                    param.data.copy_(best_model[name])
            save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir)
            print(f"best model has test loss {best_full_test_loss}")
        else:
            save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--dataset_name', type=str, default='asingh15/countdown_tasks_3to4-dpo')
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
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--average_logps', type=int, default=0)
    parser.add_argument('--loss_type', type=str, default='dpo')
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_name)
    wandb.config.update(vars(args))

    model, tokenizer, reference_model = get_model(args.model_name, args.device, use_gradient_checkpointing=args.gradient_checkpointing)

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
    
    num_steps = len(train_dataloader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(num_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps)

    full_output_dir = os.path.join(args.output_dir, args.wandb_project, args.wandb_name)
    os.makedirs(full_output_dir, exist_ok=True)

    train(
        model, 
        tokenizer, 
        reference_model,
        train_dataloader, 
        test_dataloader, 
        optimizer, 
        scheduler, 
        args.num_epochs, 
        args.device, 
        args.save_model, 
        full_output_dir, 
        args.gradient_accumulation_steps, 
        args.gradient_clipping,
        args.beta,
        args.average_logps,
        args.loss_type
    )

if __name__ == "__main__":
    main()