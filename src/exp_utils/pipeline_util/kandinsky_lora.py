from diffusers.models.lora import LoRALinearLayer
from safetensors.torch import load_file
import torch


def add_lora(unet, rank, device):
    unet.requires_grad_(False)
    for name, module in list(unet.named_modules()):
        if name.endswith(('.to_q', '.to_k', '.to_v', '.to_out.0')):
            module.set_lora_layer(LoRALinearLayer(module.in_features, 
                                                  module.out_features,
                                                  rank=rank, 
                                                  device=device, 
                                                  dtype=torch.float32))


def load_lora(unet, path):
    weights = load_file(path)
    rank = next(value.shape[0] for name, value in weights.items() if name.endswith('.down.weight'))
    add_lora(unet, rank, unet.device)
    expected = {name: parameter for name, parameter in unet.named_parameters() if '.lora_layer.' in name}
    if weights.keys() != expected.keys():
        raise ValueError('Kandinsky adapter keys differ from model attention layers')
    with torch.no_grad():
        for name, parameter in expected.items():
            parameter.copy_(weights[name])
