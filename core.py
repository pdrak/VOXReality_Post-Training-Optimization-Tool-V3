__author__ = "Athanasios Ntovas, Petros Drakoulis"

import json
import sacrebleu
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import os
from tqdm import tqdm
import numpy as np
import random
from functools import cache
import argparse
from transformers import BlipProcessor, BlipForQuestionAnswering
import copy
import re

class CustomVQADataset(Dataset):
    def __init__(self, json_file, image_dir, processor, max_question_length, max_answer_length):
        self.data = json.load(open(json_file, "r"))
        self.image_dir = image_dir
        self.processor = processor
        self.max_question_length = max_question_length
        self.max_answer_length = max_answer_length

    def __len__(self):
        return len(self.data)

    @cache
    def __getitem__(self, idx):
        item = self.data[idx]
        question = item["question"]
        answer = item["answer"]
        image_path = os.path.join(self.image_dir, item["image_path"])
        image = Image.open(image_path).convert("RGB")
        
        inputs = self.processor(images=image, text=question, return_tensors="pt", padding="max_length", max_length=self.max_question_length, truncation=True)
        inputs["labels"] = self.processor.tokenizer(answer, return_tensors="pt", padding="max_length", max_length=self.max_answer_length, truncation=True)["input_ids"]
        inputs = {key: val.squeeze(0) for key, val in inputs.items()}
        
        inputs["question"] = question
        inputs["answer"] = answer
        inputs["image_path"] = image_path
        # inputs contains "attention_mask" by default.
        return inputs

def _collate_fn(batch):
    """Custom collate function to handle PIL images and strings."""
    images, questions, refs = zip(*batch)  # unzip the batch
    return list(images), list(questions), list(refs)

def calculate_bleu_batched(model, processor, val_images, val_questions, val_reference_answers,
                           max_question_length, max_answer_length, batch_size=50, epoch=0, num_epochs=1):
    references = []
    predictions = []

    val_questions = [q.lower() for q in val_questions]
    val_reference_answers = [r.lower() for r in val_reference_answers]

    # Combine into a list of tuples
    dataset = list(zip(val_images, val_questions, val_reference_answers))
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_fn  # Custom collate to allow PIL images
    )

    model.eval()
    for images, questions, refs in tqdm(dataloader, desc=f"Validation epoch {epoch}/{num_epochs-1}", leave=True):
        # Tokenize batch using processor
        inputs = processor(
            images=images,
            text=questions,
            return_tensors="pt",
            padding="max_length",
            max_length=max_question_length,
            truncation=True
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=max_answer_length,
                do_sample=False,
                num_beams=1
            )

        decoded_preds = processor.batch_decode(outputs, skip_special_tokens=True)
        decoded_preds = [pred.lower() for pred in decoded_preds]

        references.extend(refs)
        predictions.extend(decoded_preds)

    return sacrebleu.corpus_bleu(predictions, [references]).score

def set_seeds(seed=0, optimizations=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = optimizations

def _compute_svd(W, rank):
    U, S, V = torch.linalg.svd(W, full_matrices=False)
    A = U[:, :rank] @ torch.diag(S[:rank])
    B = V[:rank, :]
    return A, B

def compute_SVD(initial_state_dict, comp_weight_names):
    svd_model = {}
    svd_model_shapes = {}
    print("Computing SVD of model weights...")
    for name in comp_weight_names:
        W = initial_state_dict[name]
        N, D = W.shape
        mi = int(np.ceil((N * D) / (N + D) - 1))
        A, B = _compute_svd(W, mi)
        svd_model[name] = {'A': A, 'B': B}
        svd_model_shapes[name] = {'A': A.shape, 'B': B.shape}
    print("SVD completed.")
    return svd_model, svd_model_shapes

def h(R, initial_state_dict, uncompressible_model_parameters, total_model_parameters, svd_model, comp_weight_names, svd_model_shapes):
    remaining = 0
    for i, name in enumerate(comp_weight_names):
        mi = svd_model[name]["A"].shape[1]
        ki = int(np.ceil((mi + 1) * (1 - R[i])))
        if ki <= mi:
            remaining += svd_model_shapes[name]["A"][0] * ki + ki * svd_model_shapes[name]["B"][1]
        else:
            remaining += initial_state_dict[name].numel()
    return 1.0 - ((uncompressible_model_parameters + remaining) / total_model_parameters)

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "y", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "n", "false", "f", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected in: 'yes', 'y', 'true', 't', '1', 'no', 'n', 'false', 'f', '0'")
    
def load_model(base_arch, device):
    # Load model and weights
    model = BlipForQuestionAnswering.from_pretrained(base_arch).to(device)
    processor = BlipProcessor.from_pretrained(base_arch)
        
    # Define compressible layers
    min_layer = 0
    max_layer = 11
    layer_prefixes = [
        "vision_model.encoder.layers", 
        "text_encoder.encoder.layer", 
        "text_decoder.bert.encoder.layer"
    ]
    layer_postfixes = [
        "self_attn.qkv.weight",
        "self_attn.projection.weight",
        "mlp.fc1.weight",
        "mlp.fc2.weight",
        "attention.self.query.weight",
        "attention.self.key.weight",
        "attention.self.value.weight",
        "attention.output.dense.weight",
        "crossattention.self.query.weight",
        "crossattention.self.key.weight",
        "crossattention.self.value.weight",
        "crossattention.output.dense.weight",
        "intermediate.dense.weight",
        "output.dense.weight"
    ]
    min_max_layers = [i for i in range(min_layer, max_layer + 1)]

    initial_state_dict = copy.deepcopy(model.state_dict())
    model_weights_names = initial_state_dict.keys()
    comp_weight_names = [
        f"{prefix}.{i}.{postfix}"
        for prefix in layer_prefixes
        for i in min_max_layers
        for postfix in layer_postfixes
        if f"{prefix}.{i}.{postfix}" in model_weights_names
    ]
    
    # Count parameters
    total_model_parameters = sum(p.numel() for p in initial_state_dict.values())
    compressible_model_parameters = sum(initial_state_dict[name].numel() for name in comp_weight_names)
    uncompressible_model_parameters = total_model_parameters - compressible_model_parameters
    print(f"Total parameters: {total_model_parameters}")
    print(f"Compressible parameters: {compressible_model_parameters}")
    print(f"Uncompressible parameters: {uncompressible_model_parameters}")
        
    return model, initial_state_dict, comp_weight_names, total_model_parameters, compressible_model_parameters, uncompressible_model_parameters, processor

@cache
def _g(base_arch, json_file, image_dir, max_question_length, max_answer_length, n_val):
    processor = BlipProcessor.from_pretrained(base_arch)
    dataset = CustomVQADataset(json_file, image_dir, processor, max_question_length, max_answer_length)
    val_dataset = torch.utils.data.Subset(dataset, random.sample(range(0, len(dataset)), n_val))
    print(f"Validation samples: {len(val_dataset)}")
    val_images, val_questions, val_reference_answers = [], [], []
    for v in val_dataset:
        # The v field names as set in CustomVQADataset.
        val_images.append(Image.open(v["image_path"]).convert("RGB"))
        val_questions.append(v["question"])
        val_reference_answers.append(v["answer"])
    return processor, val_images, val_questions, val_reference_answers

def _eval(base_arch, model, json_file, image_dir, max_question_length, max_answer_length, n_val=50, batch_size=50, iter=0, total_iters=1):
    processor, val_images, val_questions, val_reference_answers = _g(base_arch, json_file, image_dir, max_question_length, max_answer_length, n_val)
    model.eval()
    return calculate_bleu_batched(
        model, processor, val_images, val_questions, val_reference_answers, max_question_length, max_answer_length, batch_size=batch_size, epoch=iter, num_epochs=total_iters)

def _synthesize_model(R, model, svd_model, initial_state_dict):
    state_dict = model.state_dict()
    for i, name in enumerate(svd_model.keys()):
        mi = svd_model[name]["A"].shape[1]
        ki = int(np.ceil((mi + 1) * (1 - R[i])))
        if ki <= mi:
            W_rec = svd_model[name]["A"][:, :ki] @ svd_model[name]["B"][:ki, :]
        else:
            W_rec = initial_state_dict[name]
        state_dict[name] = W_rec
    model.load_state_dict(state_dict)
    return model

def f(R, base_arch, svd_model, model, initial_state_dict, json_file, image_dir, max_question_length, max_answer_length, n_val=50, batch_size=50, iter=0, total_iters=1):
    model = _synthesize_model(R, model, svd_model, initial_state_dict)
    return _eval(base_arch, model, json_file, image_dir, max_question_length, max_answer_length, n_val, batch_size, iter, total_iters)

def export_model(export_path, quantize, R, svd_model, initial_state_dict):
    export_state_dict = copy.deepcopy(initial_state_dict)
    for i, name in enumerate(svd_model.keys()):
        mi = svd_model[name]["A"].shape[1]
        ki = int(np.ceil((mi + 1) * (1 - R[i])))
        if ki <= mi:
            A = svd_model[name]["A"][:, :ki].clone()
            B = svd_model[name]["B"][:ki, :].clone()
            
            layer_name = name.split('.')[0:-1]
            layerA_name = '.'.join(layer_name)+'.linearA.weight'
            layerB_name = '.'.join(layer_name)+'.linearB.weight'
            old_bias_name = '.'.join(layer_name)+'.bias'
            new_bias_name = '.'.join(layer_name)+'.linearA.bias'
            
            del export_state_dict[name]
            del export_state_dict[old_bias_name]
            
            export_state_dict[layerA_name] = A.half() if quantize else A
            export_state_dict[layerB_name] = B.half() if quantize else B
            export_state_dict[new_bias_name] = initial_state_dict[old_bias_name].half() if quantize else initial_state_dict[old_bias_name]
    
    torch.save(export_state_dict, os.path.join(export_path, "compressed.pt"))
    print("Done.")

# The model is trained on lower-case (plus other buggy) data. This function is to format the model answer into a better-looking one, reversing training data-specific heuristics.
def process_answer(destination, answer):
    error_msg = "I am so sorry, I am not sure."
    answer = " ".join(answer.split()) # Do not allow starting, trailing or many whitespaces between words.
    if answer.count(":") != 1:
        return error_msg
    answer = answer.replace(" :", ":")
    answer = answer.replace("start by turning around", "start by turning around.")
    answer = answer.replace("start by turning left", "start by turning left.")
    answer = answer.replace("start by turning right", "start by turning right.")
    answer = answer.replace("start by going forward", "start by going forward.")
    if answer.count(destination) != 2:
        return error_msg
    answer = re.sub(r"(^|[.!?:]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), answer) # Capitalize first leters of sentences.
    sentences = re.split(r'(?<=[.!?:])\s+', answer) # Split sentences.
    sentences[0] = f"{sentences[0]}\n" # Add extra newline after the first sentence.
    if sentences[-1].count("You should now be")==1: # If the last sentence is not part of the directions but the summarization 'You should now be...' add an extra newline before it.
        count_stop_idx = len(sentences) - 1
        sentences[-1] = f"\n{sentences[-1]}"
    else:
        count_stop_idx = len(sentences)
    for i in range(1, count_stop_idx):
        sentences[i] = f"{i}. {sentences[i]}"
    answer = "\n".join(sentences) # Add newline between all sentences.
    return answer
