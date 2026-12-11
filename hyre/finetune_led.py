#!/usr/bin/env python3
"""
Fine-tune LED-large-16384 on custom format dataset
Format: {"source": "...", "target": "..."}
Uses rouge_scorer (no hanging issue)
FIXED: Handle list predictions from CPU eval
"""

import torch
import argparse
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    TrainerCallback
)
from datasets import load_dataset
from rouge_score import rouge_scorer
import numpy as np
from pathlib import Path
import json

def load_jsonl_dataset(jsonl_path, split='train', limit=None):
    """Load custom JSONL dataset with source/target format"""
    
    examples = {'source': [], 'target': []}
    
    with open(jsonl_path, 'r') as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            
            sample = json.loads(line)
            examples['source'].append(sample['source'])
            examples['target'].append(sample['target'])
    
    print(f"✓ Loaded {len(examples['source'])} samples from {jsonl_path}")
    
    # Convert to HuggingFace dataset
    from datasets import Dataset
    dataset = Dataset.from_dict(examples)
    return dataset

def preprocess_function(examples, tokenizer, max_input_length=16384, max_target_length=1024):
    """Tokenize and prepare examples"""
    
    inputs = examples['source']
    targets = examples['target']
    
    # Tokenize inputs
    model_inputs = tokenizer(
        inputs,
        max_length=max_input_length,
        truncation=True,
        padding='max_length'
    )
    
    # CRITICAL FOR LED: Add global_attention_mask
    # LED uses Longformer-style attention (local + global)
    # Set first token to have global attention
    batch_size = len(model_inputs['input_ids'])
    seq_length = len(model_inputs['input_ids'][0])
    
    global_attention_mask = [[0] * seq_length for _ in range(batch_size)]
    # Set first token (CLS) to 1 for global attention
    for i in range(batch_size):
        global_attention_mask[i][0] = 1
    
    model_inputs['global_attention_mask'] = global_attention_mask
    
    # Tokenize targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            max_length=max_target_length,
            truncation=True,
            padding='max_length'
        )
    
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

class MoveModelToCpuForEval(TrainerCallback):
    """Move model to CPU during eval to save GPU memory"""
    def on_step_end(self, args, state, control, **kwargs):
        # Check if this step will trigger eval
        if args.eval_steps > 0 and state.global_step % args.eval_steps == 0:
            # Move model to CPU BEFORE eval
            model = kwargs.get('model')
            if model is not None:
                if hasattr(model, 'module'):
                    model.module.cpu()
                else:
                    model.cpu()
                torch.cuda.empty_cache()
    
    def on_evaluate(self, args, state, control, **kwargs):
        # Move back to GPU after eval
        model = kwargs.get('model')
        if model is not None:
            if hasattr(model, 'module'):
                model.module.cuda()
            else:
                model.cuda()

def compute_metrics(eval_pred, tokenizer):
    """
    Compute ROUGE scores - handle both GPU (array) and CPU (list) formats
    FIXED: Convert list to numpy array for tokenizer.batch_decode()
    """
    predictions, labels = eval_pred
    
    # ⭐ FIX: Convert to numpy array if it's a list (from CPU eval)
    if isinstance(predictions, list):
        predictions = np.array(predictions)
    if isinstance(labels, list):
        labels = np.array(labels)
    
    # Decode predictions and labels
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    
    # Replace -100 in labels with pad token id
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Compute ROUGE using rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    
    for pred, label in zip(decoded_preds, decoded_labels):
        result = scorer.score(label, pred)
        rouge1_scores.append(result['rouge1'].fmeasure)
        rouge2_scores.append(result['rouge2'].fmeasure)
        rougeL_scores.append(result['rougeL'].fmeasure)
    
    return {
        'rouge1': np.mean(rouge1_scores),
        'rouge2': np.mean(rouge2_scores),
        'rougeL': np.mean(rougeL_scores)
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='allenai/led-large-16384',
                        help='LED-large-16384 (Hugging Face id or local folder)')
    parser.add_argument('--train_file', type=str, required=True,
                       help='Path to training JSONL file (format: {"source": "...", "target": "..."})')
    parser.add_argument('--eval_file', type=str, required=True,
                       help='Path to eval JSONL file')
    parser.add_argument('--test_file', type=str, default=None,
                       help='Path to test JSONL file (optional)')
    parser.add_argument('--output_dir', type=str, default='./led-finetuned',
                       help='Output directory for model')
    parser.add_argument('--train_limit', type=int, default=None,
                       help='Limit training samples (for testing)')
    parser.add_argument('--eval_limit', type=int, default=None,
                       help='Limit eval samples')
    parser.add_argument('--batch_size', type=int, default=2,
                       help='Training batch size')
    parser.add_argument('--eval_batch_size', type=int, default=1,
                       help='Evaluation batch size')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--eval_steps', type=int, default=2000,
                       help='Evaluate every N steps (set to 0 to disable eval)')
    parser.add_argument('--save_steps', type=int, default=500,
                       help='Save checkpoint every N steps')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    parser.add_argument('--max_input_length', type=int, default=16384,
                       help='Max input length')
    parser.add_argument('--max_target_length', type=int, default=1024,
                       help='Max target length')
    
    args = parser.parse_args()
    
    # Validate files exist
    for file_path in [args.train_file, args.eval_file]:
        if not Path(file_path).exists():
            print(f"❌ Error: {file_path} not found!")
            return
    
    if args.test_file and not Path(args.test_file).exists():
        print(f"⚠️ Warning: Test file {args.test_file} not found. Skipping test eval.")
        args.test_file = None
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load model and tokenizer
    print(f"Loading LED-large-16384...")
    model_name = args.model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load with gradient checkpointing (like official script)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        gradient_checkpointing=True,
        use_cache=False  # Required for gradient checkpointing
    )
    print(f"✓ Model loaded: {model_name}")
    
    # Set generation hyperparameters (like official script)
    model.config.num_beams = 4
    model.config.max_length = 1024
    model.config.min_length = 50
    model.config.length_penalty = 2.0
    model.config.early_stopping = True
    model.config.no_repeat_ngram_size = 3
    
    # Load datasets
    print(f"\nLoading datasets...")
    train_dataset = load_jsonl_dataset(args.train_file, limit=args.train_limit)
    eval_dataset = load_jsonl_dataset(args.eval_file, limit=args.eval_limit)
    
    if args.test_file:
        test_dataset = load_jsonl_dataset(args.test_file, limit=args.eval_limit)
    else:
        test_dataset = None
    
    # Preprocess datasets
    print("\nPreprocessing datasets...")
    preprocess_fn = lambda x: preprocess_function(
        x, tokenizer,
        max_input_length=args.max_input_length,
        max_target_length=args.max_target_length
    )
    
    train_dataset = train_dataset.map(
        preprocess_fn,
        batched=True,
        remove_columns=['source', 'target']
    )
    
    eval_dataset = eval_dataset.map(
        preprocess_fn,
        batched=True,
        remove_columns=['source', 'target']
    )
    
    if test_dataset:
        test_dataset = test_dataset.map(
            preprocess_fn,
            batched=True,
            remove_columns=['source', 'target']
        )
    
    print("✓ Preprocessing complete")
    
    # Set format to PyTorch tensors (including global_attention_mask)
    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "global_attention_mask", "labels"]
    )
    eval_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "global_attention_mask", "labels"]
    )
    if test_dataset:
        test_dataset.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "global_attention_mask", "labels"]
        )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    # Determine evaluation strategy
    if args.eval_steps > 0:
        evaluation_strategy = "steps"
    else:
        evaluation_strategy = "no"
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        
        # Training
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=500,
        weight_decay=0.01,
        
        # Evaluation & saving
        evaluation_strategy=evaluation_strategy,
        eval_steps=args.eval_steps if args.eval_steps > 0 else None,
        eval_accumulation_steps=1,  # ← FIX: Eval step-by-step, not accumulate on GPU
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=7,
        load_best_model_at_end=(evaluation_strategy == "steps"),
        metric_for_best_model="rouge1" if evaluation_strategy == "steps" else None,
        
        # Gradient accumulation & fp16
        gradient_accumulation_steps=4,
        fp16=(args.device == 'cuda'),
        
        # Logging
        logging_steps=50,
        logging_strategy="steps",
        
        # Other
        dataloader_pin_memory=True,
        max_grad_norm=1.0,
        seed=42
    )
    
    print("\nTraining arguments:")
    print(f"  Dataset: Custom (source/target format)")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Eval samples: {len(eval_dataset)}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Eval batch size: {args.eval_batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Eval strategy: {evaluation_strategy}")
    if args.eval_steps > 0:
        print(f"  Eval every: {args.eval_steps} steps")
    print(f"  Save every: {args.save_steps} steps")
    print(f"  Max input length: {args.max_input_length}")
    print(f"  Max target length: {args.max_target_length}")
    
    # Trainer
    def compute_metrics_fn(eval_pred):
        return compute_metrics(eval_pred, tokenizer)
    
    # Add callback to move model to CPU during eval if needed
    callbacks = []
    if evaluation_strategy == "steps":
        callbacks.append(MoveModelToCpuForEval())
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_fn if evaluation_strategy == "steps" else None,
        callbacks=callbacks
    )
    
    # Train
    print("\nStarting training...")
    train_result = trainer.train()
    
    print("\nTraining Results:")
    print(f"  Final loss: {train_result.training_loss:.4f}")
    
    # Save model
    print(f"\nSaving model to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("✓ Model saved")
    
    # Evaluate on test set (if available)
    if test_dataset:
        print("\nEvaluating on test set...")
        eval_results = trainer.evaluate(eval_dataset=test_dataset, max_length=args.max_target_length)
        
        print("\nTest Set Results:")
        print(f"  ROUGE-1: {eval_results['eval_rouge1']:.4f}")
        print(f"  ROUGE-2: {eval_results['eval_rouge2']:.4f}")
        print(f"  ROUGE-L: {eval_results['eval_rougeL']:.4f}")
    else:
        print("\n⚠️ No test set provided. Skipping test evaluation.")
        eval_results = {}
    
    # Save summary results
    with open(f"{args.output_dir}/results.txt", 'w') as f:
        f.write(f"Fine-tuning Results\n")
        f.write(f"==================\n\n")
        f.write(f"Model: LED-large-16384\n")
        f.write(f"Dataset format: custom (source/target)\n")
        f.write(f"Training loss: {train_result.training_loss:.4f}\n\n")
        
        if eval_results:
            f.write(f"Test Set ROUGE Scores:\n")
            f.write(f"  ROUGE-1: {eval_results['eval_rouge1']:.4f}\n")
            f.write(f"  ROUGE-2: {eval_results['eval_rouge2']:.4f}\n")
            f.write(f"  ROUGE-L: {eval_results['eval_rougeL']:.4f}\n")
    
    print(f"\n✓ Results saved to {args.output_dir}/results.txt")

if __name__ == '__main__':
    main()
