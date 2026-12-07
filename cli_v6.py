__author__ = "Athanasios Ntovas, Petros Drakoulis"

from core import set_seeds, compute_SVD, h, f, str2bool, load_model, export_model
from argparse import ArgumentParser
import pickle
import os
from functools import partial
import torch
import numpy as np
import nevergrad as ng
import yaml
import mlflow
import sys

import warnings
warnings.filterwarnings("ignore", message="Lambda as constraint is not advised because it may not be picklable.")
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--arch", default='blip_vqa', help="Select the architecture of the target model: ['blip_vqa'].")
    parser.add_argument("--model", default='voxreality/navqa', help="If it is a local path it will load it, else downloads it from HF.")
    parser.add_argument("--device", default='cuda:0' if torch.cuda.is_available() else 'cpu', help="If not set, it automatically choses the 1st GPU, if available.")
    parser.add_argument("--svd_components", required=True, help="A file to save or load the svd components of the model.")
    parser.add_argument("--export_path", required=True, help="The folder to save the exported model.")
    parser.add_argument("--dataset_config_yaml", required=True, help="The path to the dataset configuration file, suitable for your model.")
    parser.add_argument("--seed", default=5, type=int, help="The seed for all involved RNGs. Keep it constant for experiments' reproducibility.")
    parser.add_argument("--budget", default=2000, type=int, help="Number of optimization epochs.")
    parser.add_argument("--target_ratio", default=0.2, type=float, help="Target compression ratio in (0.1=Low comp., 0.9=High comp.).")
    parser.add_argument("--quantize", default=True, type=str2bool, help="If enabled, it quantizes the exported model to FP16.")
    parser.add_argument("--RRi_low", default=0, type=float, help="The lowest individual matrix Reduction Rate.")
    parser.add_argument("--RRi_high", default=0.9, type=float, help="The highest individual matrix Reduction Rate.")
    parser.add_argument("--sigma", default=0, type=float, help="Affects the 'step' with which the optimizer changes the optimized values. 0=Automatic to (RRi_high-RRi_low)/4.")
    parser.add_argument("--n_val", default=64, type=int, help="Number of validation samples.")
    parser.add_argument("--batch_size", default=64, type=int, help="Batch size.")
    parser.add_argument("--save_every_new_best", default=False, type=str2bool, help="If enabled, it exports the model and its RRs every time it finds a new best.")
    args = parser.parse_args()
    
    assert args.budget > 0
    assert args.target_ratio >= 0.1 and args.target_ratio <= 0.9
    assert args.RRi_high >= args.RRi_low
    assert args.RRi_low >= 0 and args.RRi_low <= args.RRi_high
    assert args.RRi_high < 1 and args.RRi_high >= args.RRi_low
    assert args.sigma >= 0
    assert args.n_val > 0
    assert args.batch_size > 0
    
    args.sigma = (args.RRi_high-args.RRi_low)/4 if args.sigma == 0 else args.sigma
    return args

def main(args):
    if args.arch == 'blip_vqa':
        model,\
        initial_state_dict,\
        comp_weight_names,\
        total_model_parameters,\
        compressible_model_parameters,\
        uncompressible_model_parameters,\
        processor = load_model(args.model, args.device)
    else:
        print(f" 'arch': {args.arch} is not supported. Aborting...")
        return 1
    
    if os.path.exists(args.svd_components):
        with open(args.svd_components, "rb") as fil:
            d = pickle.load(fil)
        svd_model = d['svd_model']
        svd_model_shapes = d['svd_model_shapes']
        print(f'SVD components loaded from {args.svd_components}.')
    else:
        svd_model, svd_model_shapes = compute_SVD(initial_state_dict, comp_weight_names)
        with open(args.svd_components, "wb") as fil:
            pickle.dump({"svd_model": svd_model, "svd_model_shapes": svd_model_shapes}, fil)
        print(f'SVD components saved to {args.svd_components}.')
    
    with open(args.dataset_config_yaml, 'r') as fil:
        yaml_data = yaml.safe_load(fil)
    # The yaml_data field names as set in the dataset's creation.
    json_file = yaml_data['json_file']
    image_dir = yaml_data['image_dir']
    max_question_length = yaml_data['max_question_length']
    max_answer_length = yaml_data['max_answer_length']
    
    tf = partial(f,\
        base_arch=args.model,\
        svd_model=svd_model,\
        model=model,\
        initial_state_dict=initial_state_dict,\
        json_file=json_file,\
        image_dir=image_dir,\
        max_question_length=max_question_length,\
        max_answer_length=max_answer_length,\
        n_val=args.n_val,\
        batch_size=args.batch_size,\
        total_iters=args.budget)
    
    th = partial(h,\
        initial_state_dict=initial_state_dict,\
        uncompressible_model_parameters=uncompressible_model_parameters,\
        total_model_parameters=total_model_parameters,\
        svd_model=svd_model,\
        comp_weight_names=comp_weight_names,\
        svd_model_shapes=svd_model_shapes)
    
    with mlflow.start_run():
        mlflow.log_param("arch", args.arch)
        mlflow.log_param("model", args.model)
        mlflow.log_param("device", args.device)
        mlflow.log_param("svd_components", args.svd_components)
        mlflow.log_param("export_path", args.export_path)
        mlflow.log_param("dataset_config_yaml", args.dataset_config_yaml)
        mlflow.log_param("seed", args.seed)
        mlflow.log_param("budget", args.budget)
        mlflow.log_param("target_ratio", args.target_ratio)
        mlflow.log_param("quantize", args.quantize)
        mlflow.log_param("RRi_low", args.RRi_low)
        mlflow.log_param("RRi_high", args.RRi_high)
        mlflow.log_param("sigma", args.sigma)
        mlflow.log_param("n_val", args.n_val)
        mlflow.log_param("batch_size", args.batch_size)
        mlflow.log_param("save_every_new_best", args.save_every_new_best)
        
        init_ratio = min(args.target_ratio * (1.0 + uncompressible_model_parameters / compressible_model_parameters), args.RRi_high)
        init_RRi = np.full((len(comp_weight_names),), init_ratio)
        param = ng.p.Array(init=init_RRi).set_mutation(sigma=args.sigma).set_bounds(args.RRi_low, args.RRi_high)
        optimizer = ng.optimizers.NGOpt(parametrization=param, budget=args.budget)
        tr_low = args.target_ratio - 0.005
        tr_high = args.target_ratio * 1.1
        optimizer.parametrization.register_cheap_constraint(lambda R: th(R) >= tr_low)
        optimizer.parametrization.register_cheap_constraint(lambda R: th(R) <= tr_high)
    
        initial_candidate = param.spawn_child()
        initial_candidate.value = init_RRi
        initial_cr = th(init_RRi)
        print("\nStarting optimization...")
        initial_score = -tf(init_RRi, iter=0)
        optimizer.tell(initial_candidate, initial_score)
        print(f"BLEU={-initial_score:.3f}, Compression={initial_cr:.3f}")
        mlflow.log_metric("BLEU", -initial_score, step=0)
        mlflow.log_metric("compression_ratio", initial_cr, step=0)
        if args.save_every_new_best:
            initial_RRs = initial_candidate.value
            print(initial_RRs)
            np.save(f"RRi_TR_{args.target_ratio}_BLEU_{-1*initial_score:.3f}.npy", initial_RRs)
            print("\nExporting the uniformly reduced model for reference...")
            processor.save_pretrained(args.export_path)
            export_model(args.export_path, args.quantize, initial_RRs, svd_model, initial_state_dict)
        
        best = initial_score
        previous_rec = initial_candidate.value
        stagnation_count = 0
        for i in range(1, args.budget):
            print("")
            x = optimizer.ask()
            cr = th(x.value)
            if tr_low <= cr <= tr_high:
                change = np.abs(x.value-previous_rec).sum()
                if change==0.0:
                    stagnation_count += 1
                else:
                    stagnation_count = 0
                print(f"Change from previous iteration: {change:.3f} -> Stagnation count: {stagnation_count}")
                if stagnation_count > 1:
                    print("Stagnated! This should never happen. Adjust 'sigma'. Exiting early...")
                    return 1
                else:
                    previous_rec = x.value
                loss = -tf(x.value, iter=i)
                optimizer.tell(x, loss)
                print(f"BLEU(best)={-loss:.3f}({-best:.3}), Compression={cr:.3f}")
                mlflow.log_metric("BLEU", -loss, step=i)
                mlflow.log_metric("compression_ratio", cr, step=i)
                mlflow.log_metric("change", change, step=i)
            if loss < best:
                best = loss
                print("New best!")
                if args.save_every_new_best:
                    best_RRs = optimizer.provide_recommendation().value
                    print(best_RRs)
                    np.save(f"RRi_TR_{args.target_ratio}_BLEU_{-1*best:.3f}.npy", best_RRs)
                    print("\nExporting the optmized model using the best RRs found...")
                    processor.save_pretrained(args.export_path)
                    export_model(args.export_path, args.quantize, best_RRs, svd_model, initial_state_dict)

        print(f"\nFinished. Recommendation BLEU: {-best:.3f} -> Recommendation RRs:\n")
        best_RRs = optimizer.provide_recommendation().value
        print(best_RRs)
        np.save(f"RRi_TR_{args.target_ratio}_BLEU_{-1*best:.3f}.npy", best_RRs)
        print("\nExporting the optmized model using the best RRs found...")
        processor.save_pretrained(args.export_path)
        export_model(args.export_path, args.quantize, best_RRs, svd_model, initial_state_dict)
        
        return 0

if __name__ == "__main__":
    args = parse_args()
    set_seeds(args.seed)
    ec = main(args)
    sys.exit(ec)
