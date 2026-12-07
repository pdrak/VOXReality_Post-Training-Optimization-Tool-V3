__author__ = "Athanasios Ntovas, Petros Drakoulis"

from core import set_seeds, str2bool, process_answer
from patch import load_patched_model
from argparse import ArgumentParser
from transformers import BlipProcessor
from PIL import Image
import jellyfish
import sacrebleu
import torch
import time
import json
import sys
import yaml

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message="You are using `torch.load` with `weights_only=False`.*")

def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--sample_id", default=1, type=int, help="The ID of the sample to test.")
    parser.add_argument("--dataset_config_yaml", required=True, help="The path to the dataset configuration file, suitable for your model.")
    parser.add_argument("--export_path", required=True, help="The folder where the model has been exported in (config and processor files).")
    parser.add_argument("--model_pt", required=True, help="The path to the model .pt file")
    parser.add_argument("--deterministic_answer", default=True, type=str2bool, help="If enabled, the model will always return its most probable answer.")
    parser.add_argument("--process_the_answer", default=False, type=str2bool, help="If enabled, it also uses the service post-process function to 'beautify' the answer.")
    parser.add_argument("--show_image", default=True, type=str2bool, help="If enabled, a window pops up showing the test-image.")
    parser.add_argument("--seed", default=5, type=int, help="The seed for all involved RNGs. Keep it constant for experiments' reproducibility.")
    parser.add_argument("--device", default='cuda:0' if torch.cuda.is_available() else 'cpu', help="If not set, it automatically choses the 1st GPU, if available.")
    args = parser.parse_args()
    return args
    
def main(args):
    model = load_patched_model(model_type='blip_vqa', architecture_pretrained_path=args.export_path, compressed_state_dict_path=args.model_pt)
    processor = BlipProcessor.from_pretrained(args.export_path)
    model.to(args.device)
    model.eval()

    with open(args.dataset_config_yaml, 'r') as fil:
        yaml_data = yaml.safe_load(fil)
    # The yaml_data field names as set in the dataset's creation.
    json_file = yaml_data['json_file']
    image_dir = yaml_data['image_dir']
    max_question_length = yaml_data['max_question_length']
    max_answer_length = yaml_data['max_answer_length']
    with open(json_file, "r", encoding="utf-8") as fil:
        dataset = json.load(fil)
    assert args.sample_id >= 0 and args.sample_id < len(dataset)
    image_path = dataset[args.sample_id]['image_path']
    question = dataset[args.sample_id]['question'].lower()
    reference_answer = dataset[args.sample_id]['answer'].lower()

    image = Image.open(image_path).convert("RGB")
    input = processor(images=image, text=question, return_tensors="pt", padding="max_length", max_length=max_question_length, truncation=True).to(model.device)

    t1 = time.time()
    with torch.no_grad():
        outputs = model.generate(**input, max_length=max_answer_length, do_sample=False, num_beams=1) if args.deterministic_answer \
            else model.generate(**input, max_length=max_answer_length, do_sample=True, temperature=0.4, num_beams=4)
    answer = processor.decode(outputs[0], skip_special_tokens=True).lower()
    t1 = time.time() - t1

    if args.process_the_answer:
        reference_answer = process_answer(question, reference_answer)
        answer = process_answer(question, answer)

    if args.show_image:
        image.show()
    print("\nQUESTION (DESTINATION): \n" + question)
    print("\nREFERENCE ANSWER: \n" + reference_answer)
    print("\nPREDICTED ANSWER: \n" + answer)
    print("\nTIME TO AUTOREGRESSIVELY GENERATE ANSWER: " + str(round(t1,2)) +"s")
    jaro_winkler = round(jellyfish.jaro_winkler_similarity(answer, reference_answer), 2)
    print("METRIC JARO-WINKLER SIMILARITY: " + str(jaro_winkler))
    levenshtein = jellyfish.levenshtein_distance(answer, reference_answer)
    print("METRIC LEVENSHTEIN DISTANCE: " + str(levenshtein))
    bleu = round(sacrebleu.corpus_bleu([answer], [[reference_answer]]).score, 2)
    print("METRIC BLEU: " + str(bleu) + "\n")
    
    return 0

if __name__ == "__main__":
    args = parse_args()
    set_seeds(args.seed)
    ec = main(args)
    sys.exit(ec)
    