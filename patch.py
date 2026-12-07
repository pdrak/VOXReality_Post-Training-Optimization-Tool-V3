__author__ = "Athanasios Ntovas, Alexandros Doumanoglou"

import torch
import torch.nn as nn
from typing import Dict, Any
from transformers import BlipConfig, BlipForQuestionAnswering
from transformers import WhisperConfig,WhisperForConditionalGeneration

class LRLinear(nn.Module):

    def __init__(self, in_features: int, out_features: int, rank: int, bias: bool = True,
                 device=None, dtype=None) -> None:
        super().__init__()
        self.linearA = nn.Linear(in_features=rank, out_features=out_features,bias=True,device=device,dtype=dtype)
        self.linearB = nn.Linear(in_features=in_features,out_features=rank,bias=False,device=device,dtype=dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = self.linearB(input)
        x = self.linearA(x)
        return x

def patch_model(model: nn.Module, state_dict: Dict[str,Any]) -> nn.Module:
    for key in state_dict.keys():               
        if key.endswith('linearA.weight'):
            module_path = key.replace(".linearA.weight","")
            module_component_names = module_path.split(".")
            module_name = module_component_names[-1]
            parent_name = ".".join(module_component_names[:-1])
            module = model.get_submodule(parent_name)

            linearA_path = key
            linearB_path = key.replace("linearA.weight",'linearB.weight')

            out_features = state_dict[linearA_path].shape[0]
            rank = state_dict[linearA_path].shape[1]
            in_features = state_dict[linearB_path].shape[1]

            setattr(module,module_name,LRLinear(in_features=in_features,out_features=out_features,rank=rank))

    return model

def load_patched_model(model_type: str, architecture_pretrained_path: str, compressed_state_dict_path: str):
    if model_type.lower() == 'blip' or model_type.lower() == 'blip_vqa':
        config = BlipConfig.from_pretrained(architecture_pretrained_path)
        model = BlipForQuestionAnswering(config=config)        
        state_dict = torch.load(compressed_state_dict_path)
        model = patch_model(model=model,state_dict=state_dict)
        model.load_state_dict(state_dict)
        
    elif  model_type.lower() == "whisper":
        config = WhisperConfig.from_pretrained(architecture_pretrained_path)
        model = WhisperForConditionalGeneration(config=config)        
        state_dict = torch.load(compressed_state_dict_path)
        model = patch_model(model=model,state_dict=state_dict)
        model.load_state_dict(state_dict)
        
    return model
