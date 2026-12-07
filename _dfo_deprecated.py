import torch
import nevergrad as ng
from transformers import BlipProcessor, BlipForQuestionAnswering
import random
from core import CustomVQADataset, calculate_bleu_batched, set_seeds
from PIL import Image
from functools import partial, cache
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import os

import warnings
warnings.filterwarnings("ignore", message="Lambda as constraint is not advised because it may not be picklable.")
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

# Set random seeds for reproducibility
set_seeds(5)

# Paths
json_file_path = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\validation\\vqa_data.json"
images_dir = "D:\\Datasets\\Kontopoulos_new\\Kontopoulos_processed_split\\validation\\images"

# Load model and weights
model = BlipForQuestionAnswering.from_pretrained("voxreality/navqa")
state_dict = model.state_dict()
initial_state_dict = model.state_dict()
model_weights_names = state_dict.keys()

bleu_scores = []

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

comp_weight_names = [
    f"{prefix}.{i}.{postfix}"
    for prefix in layer_prefixes
    for i in min_max_layers
    for postfix in layer_postfixes
    if f"{prefix}.{i}.{postfix}" in model_weights_names
]

# Count parameters
total_model_parameters = sum(p.numel() for p in state_dict.values())
compressible_model_parameters = sum(state_dict[name].numel() for name in comp_weight_names)
uncompressible_model_parameters = total_model_parameters - compressible_model_parameters

print(f"All model parameters: {total_model_parameters}")
print(f"Compressible parameters: {compressible_model_parameters}")
print(f"Uncompressible parameters: {uncompressible_model_parameters}")
print("Compressible ratio:", compressible_model_parameters / total_model_parameters)

# SVD preparation
def compute_svd(W, rank):
    U, S, V = torch.linalg.svd(W, full_matrices=False)
    A = U[:, :rank] @ torch.diag(S[:rank])
    B = V[:rank, :]
    return A, B

svd_model = {}
svd_model_shapes = {}
print("Computing SVD of model weights...")
for name in comp_weight_names:
    W = state_dict[name]
    N, D = W.shape
    mi = int(np.ceil((N * D) / (N + D) - 1))
    A, B = compute_svd(W, mi)
    svd_model[name] = {'A': A, 'B': B}
    svd_model_shapes[name] = {'A': A.shape, 'B': B.shape}
print("SVD completed.")

# Compression ratio calculator
def h(R, comp_layer_names, svd_model_shapes):
    remaining = 0
    for i, name in enumerate(comp_layer_names):
        mi = svd_model[name]["A"].shape[1]
        ki = int(np.ceil((mi + 1) * (1 - R[i])))
        if ki <= mi:
            remaining += svd_model_shapes[name]["A"][0] * ki + ki * svd_model_shapes[name]["B"][1]
        else:
            remaining += initial_state_dict[name].numel()
    return 1.0 - ((uncompressible_model_parameters + remaining) / total_model_parameters)

@cache
def g(json_file_path, images_dir):
    max_question_length = 4
    max_answer_length = 169
    dataset_coverage = 0.16

    processor = BlipProcessor.from_pretrained("voxreality/navqa")
    dataset = CustomVQADataset(json_file_path, images_dir, processor, max_question_length, max_answer_length)
    num_validation_samples = int(np.ceil(dataset_coverage * len(dataset)))
    print("*** num_validation_samples: " + str(num_validation_samples) + " ***")
    val_dataset = torch.utils.data.Subset(dataset, random.sample(range(0, len(dataset)), num_validation_samples))

    val_images, val_questions, val_reference_answers = [], [], []
    for v in val_dataset:
        val_images.append(Image.open(v["image_path"]).convert("RGB"))
        val_questions.append(v["question"])
        val_reference_answers.append(v["answer"])

    return processor, val_images, val_questions, val_reference_answers, num_validation_samples, max_question_length, max_answer_length

def eval(model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    processor, val_images, val_questions, val_reference_answers, _, max_question_length, max_answer_length = g(json_file_path, images_dir)
    bleu = calculate_bleu_batched(model, processor, val_images, val_questions, val_reference_answers,
                                  max_question_length, max_answer_length,
                                  batch_size=len(val_images), epoch=0, num_epochs=1)
    bleu_scores.append(bleu)
    return bleu

def f(R, svd_model, state_dict):
    for i, name in enumerate(svd_model.keys()):
        mi = svd_model[name]["A"].shape[1]
        ki = int(np.ceil((mi + 1) * (1 - R[i])))
        if ki <= mi:
            W_rec = svd_model[name]["A"][:, :ki] @ svd_model[name]["B"][:ki, :]
        else:
            W_rec = initial_state_dict[name]
        state_dict[name] = W_rec
    model.load_state_dict(state_dict)
    return eval(model)

def plot_bleu(bleu_scores):
    plt.plot(bleu_scores, marker='o')
    plt.title("BLEU Score Progression")
    plt.xlabel("Step")
    plt.ylabel("BLEU Score")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("bleu_plot.png")
    plt.show()

def main():
    tf = partial(f, svd_model=svd_model, state_dict=state_dict)
    th = partial(h, comp_layer_names=comp_weight_names, svd_model_shapes=svd_model_shapes)

    budget = 500
    target_ratio = 0.3
    max_RRi = 0.9
    sigma = (max_RRi-0.0)/4
    
    init_ratio = min(args.target_ratio * (1.0 + uncompressible_model_parameters / compressible_model_parameters), args.RRi_high)
    init_RRi = np.full((len(comp_weight_names),), init_ratio)
    param = ng.p.Array(init=init_RRi).set_mutation(sigma=sigma).set_bounds(0.0, max_RRi)
    optimizer = ng.optimizers.NGOpt(parametrization=param, budget=budget)

    tr_low = target_ratio - 0.005
    tr_high = target_ratio * 1.1
    optimizer.parametrization.register_cheap_constraint(lambda R: th(R) >= tr_low)
    optimizer.parametrization.register_cheap_constraint(lambda R: th(R) <= tr_high)

    with mlflow.start_run():
        mlflow.log_param("target_ratio", target_ratio)
        mlflow.log_param("budget", budget)

        print("\nInitially uniform RRs for reference:")
        initial_score = -tf(init_RRi)
        initial_compression = th(init_RRi)
        print(f"Step {0}: BLEU={-initial_score:.3f}, Compression={initial_compression:.3f}")
        mlflow.log_metric("BLEU", -initial_score, step=0)
        mlflow.log_metric("compression_ratio", initial_compression, step=0)
        #print("")
        #print(init_RRi)
        #print("")

        initial_candidate = param.spawn_child()
        initial_candidate.value = init_RRi
        optimizer.tell(initial_candidate, initial_score)
        np.save(f"RRi_TR_{target_ratio}_BLEU_{-1*initial_score:.3f}.npy", initial_candidate.value)

        best = initial_score
        previous_rec = initial_candidate.value
        stagnation_count = 0
        for i in range(1, budget):
            print("")
            x = optimizer.ask()
            cr = th(x.value)
            if tr_low <= cr <= tr_high:
                change = np.abs(x.value-previous_rec).sum()
                if change==0:
                    stagnation_count += 1
                else:
                    stagnation_count = 0
                print(f"Changed from previous iteration: {change:.3f}. Stagnation count: {stagnation_count}")
                if stagnation_count > 1:
                    print("*** Stagnated! This should never happen. Adjust 'sigma'. Exiting early... ***")
                    return
                else:
                    previous_rec = x.value
                loss = -tf(x.value)
                optimizer.tell(x, loss)
                print(f"Step {i}: BLEU={-loss:.3f}, Compression={initial_compression:.3f}")
                mlflow.log_metric("BLEU", -loss, step=i)
                mlflow.log_metric("compression_ratio", cr, step=i)
                mlflow.log_metric("change", change, step=i)
                
            if loss < best:
                best = loss
                print("New best!")
                np.save(f"RRi_TR_{target_ratio}_BLEU_{-1*loss:.3f}.npy", optimizer.provide_recommendation().value)

        print(f"\nFinished! Recommendation BLEU: {-best:.3f} -> Recommendation RRs:\n")
        print(optimizer.provide_recommendation().value)
        print("\nExited.")
        
        #plot_bleu(bleu_scores)
        return

if __name__ == "__main__":
    main()
