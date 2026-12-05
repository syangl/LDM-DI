"""
Fine-tune paired diffusion models with designated targets included or excluded.

Read a controlled image plan and pretrained pipeline weights. 
Train LoRA layers in UNet attention projections while keeping the base model, VAE, and text encoders fixed. 
Both sides use identical adapter initialization and training settings. 
Save adapter weights, optimizer checkpoints, and losses under experiments/controlled/training/<side>/.
"""
import argparse
import json
from pathlib import Path
import time

from diffusers import DDPMScheduler, DiffusionPipeline
from diffusers.models.lora import LoRALinearLayer
from diffusers.training_utils import set_seed, unet_lora_state_dict
from PIL import Image
from safetensors.torch import load_file, save_file
import torch
from torchvision.transforms.functional import to_tensor


def train(args):
    torch.set_num_threads(2)
    set_seed(12345)
    plan = json.loads(args.plan.read_text())
    lookup = {row['index']: row for rows in plan['roles'].values() for row in rows}
    keys = plan['training'][args.side]
    if not 0 < args.batch_size <= len(keys):
        raise ValueError('batch-size must be positive and no larger than the training set')
    protocol = {'base_model': str(args.base_model.resolve()), 
                'side': args.side, 
                'training_ids': keys,
                'dataset': plan['dataset'], 
                'seed': 12345, 
                'steps': args.steps,
                'batch_size': args.batch_size, 
                'rank': args.rank, 
                'resolution': args.resolution,
                'learning_rate': 1e-4, 
                'weight_decay': .01, 
                'trainable': 'UNet attention LoRA only',
                'preprocessing': 'RGB square resize, [-1,1], no augmentation', 
                'device': args.device}
    folder = args.output_root / 'experiments/controlled/training'
    directory = folder / args.side
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'checkpoint.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True) if path.exists() else None
    if saved is not None and saved['protocol'] != protocol:
        raise ValueError('Fine-tuning settings changed: use a separate output_root')
    completed = saved['completed_steps'] if saved is not None else 0
    if completed == args.steps:
        save_file(saved['adapter'], directory / 'adapter.safetensors')
        print('Using completed fine-tuning checkpoint', path, flush=True)
        return

    # Load the same pretrained components and initialize attention adapters with the same seed.
    dtype = torch.float32 if args.device == 'cpu' else torch.float16
    pipe = DiffusionPipeline.from_pretrained(args.base_model, torch_dtype=dtype, variant='fp16', local_files_only=True)
    pipe.to(args.device)
    pipe.vae.to(dtype=torch.float32)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    if getattr(pipe, 'text_encoder_2', None) is not None:
        pipe.text_encoder_2.requires_grad_(False)
    pipe.unet.requires_grad_(False)
    set_seed(12345)
    for name, module in list(pipe.unet.named_modules()):
        if name.endswith(('.to_q', '.to_k', '.to_v', '.to_out.0')):
            module.set_lora_layer(LoRALinearLayer(module.in_features, module.out_features, rank=args.rank, device=args.device, dtype=torch.float32))
    initial = {key: value.detach().cpu().contiguous() for key, value in unet_lora_state_dict(pipe.unet).items()}
    initial_path = folder / 'initial_adapter.safetensors'
    if initial_path.exists():
        previous = load_file(initial_path)
        if previous.keys() != initial.keys() or any(not torch.equal(previous[key], value) for key, value in initial.items()):
            raise ValueError('Shared initial adapters changed')
    else:
        save_file(initial, initial_path)
    parameters = [parameter for parameter in pipe.unet.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda', enabled=args.device == 'cuda')
    if saved is not None:
        for name, module in pipe.unet.named_modules():
            if getattr(module, 'lora_layer', None) is not None:
                module.lora_layer.load_state_dict({key: saved['adapter'][f'{name}.lora.{key}']
                                                   for key in module.lora_layer.state_dict()})
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    pipe.unet.enable_gradient_checkpointing()
    pipe.unet.train()
    start = time.perf_counter()

    # Draw matching minibatch positions and noise schedules for the two training lists.
    for step in range(completed, args.steps):
        indices = torch.randperm(len(keys), generator=torch.Generator().manual_seed(12345 + step))[:args.batch_size]
        records = [lookup[keys[index]] for index in indices.tolist()]
        images = []
        for row in records:
            with Image.open(args.dataset_root / plan['dataset'] / row['local_path']) as image:
                images.append(to_tensor(image.convert('RGB').resize((args.resolution, args.resolution))) * 2 - 1)
        images = torch.stack(images).to(args.device)
        generator = torch.Generator(device=args.device).manual_seed(12345 + step)
        with torch.no_grad():
            latent = pipe.vae.encode(images).latent_dist.sample(generator=generator) * pipe.vae.config.scaling_factor
            encoded = pipe.encode_prompt([row['caption'] for row in records], device=args.device,
                                         num_images_per_prompt=1, do_classifier_free_guidance=False)
        latent = latent.to(dtype)
        noise = torch.randn(latent.shape, generator=generator, device=args.device, dtype=dtype)
        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (len(records),),
                                  generator=generator, device=args.device)
        noisy = scheduler.add_noise(latent, noise, timesteps)
        kwargs = {'encoder_hidden_states': encoded[0]}
        if pipe.__class__.__name__ == 'StableDiffusionXLPipeline':
            time_ids = pipe._get_add_time_ids((args.resolution, args.resolution), (0, 0),
                                              (args.resolution, args.resolution), dtype=encoded[0].dtype,
                                              text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim)
            kwargs['added_cond_kwargs'] = {'text_embeds': encoded[2],
                                           'time_ids': time_ids.to(args.device).repeat(len(records), 1)}
        prediction = pipe.unet(noisy, timesteps, **kwargs).sample
        if scheduler.config.prediction_type == 'epsilon':
            target = noise
        elif scheduler.config.prediction_type == 'v_prediction':
            target = scheduler.get_velocity(latent, noise, timesteps)
        else:
            raise ValueError(f'Unsupported prediction type: {scheduler.config.prediction_type}')
        loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite fine-tuning loss at step {step + 1}')
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            row = {'step': step + 1, 'loss': float(loss.detach()), 'elapsed_seconds': time.perf_counter() - start}
            with (directory / 'loss.jsonl').open('a') as log:
                log.write(json.dumps(row) + '\n')
            adapter = {key: value.detach().cpu().contiguous() for key, value in unet_lora_state_dict(pipe.unet).items()}
            pending = path.with_suffix('.partial.pt')
            torch.save({'protocol': protocol, 'completed_steps': step + 1, 'adapter': adapter,
                        'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict()}, pending)
            pending.replace(path)
            print(args.side, row, flush=True)
    save_file(adapter, directory / 'adapter.safetensors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--side', choices=['included', 'excluded'], required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--resolution', type=int, default=512)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.steps < 1 or args.rank < 1 or args.resolution < 64 or args.resolution % 8:
        parser.error('steps and rank must be positive, and resolution must be a multiple of 8 at least 64')
    train(args)
