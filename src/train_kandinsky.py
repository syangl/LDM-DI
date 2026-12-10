"""
Train paired Kandinsky-3 attention LoRA adapters from fixed source roles.
"""
import argparse
import json
from pathlib import Path
import time

from diffusers import Kandinsky3Pipeline
from diffusers.training_utils import set_seed
from PIL import Image
from safetensors.torch import save_file
import torch
from torchvision.transforms.functional import to_tensor

from exp_utils.pipeline_util.kandinsky_lora import add_lora


def batch_positions(size, step):
    epoch, batch = divmod(step, size // 4)
    return torch.randperm(size, generator=torch.Generator().manual_seed(12345 + epoch))[batch * 4:(batch + 1) * 4]


def load_images(rows, dataset_root):
    images = []
    for row in rows:
        with Image.open(dataset_root / row['dataset'] / row['local_path']) as image:
            images.append(to_tensor(image.convert('RGB').resize((512, 512))) * 2 - 1)
    return torch.stack(images)


@torch.no_grad()
def probe_loss(pipe, plan, dataset_root):
    pipe.unet.eval()
    result = {}
    for group in plan.get('probe_groups', ['common', 'validation']):
        values = []
        rows = plan['roles'][group][:plan.get('probe_size', 8)]
        for start in range(0, len(rows), 4):
            batch = rows[start:start + 4]
            images = load_images(batch, dataset_root).to('cuda', dtype=torch.float16)
            latent = pipe.movq.encode(images).latents
            encoded = pipe.encode_prompt([row['caption'] for row in batch], device='cuda',
                                         do_classifier_free_guidance=False)
            for timestep in [100, 500, 900]:
                generator = torch.Generator(device='cuda').manual_seed(12345 + start + timestep)
                noise = torch.randn(latent.shape, generator=generator, device='cuda', dtype=latent.dtype)
                times = torch.full((len(batch),), timestep, device='cuda', dtype=torch.long)
                noisy = pipe.scheduler.add_noise(latent, noise, times)
                prediction = pipe.unet(noisy, times, encoder_hidden_states=encoded[0],
                                        encoder_attention_mask=encoded[2]).sample
                loss = torch.nn.functional.mse_loss(prediction.float(), noise.float())
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite fixed-input loss: {group}')
                values.append(float(loss))
        result[group] = sum(values) / len(values)
    pipe.unet.train()
    return result


def train(args):
    torch.set_num_threads(2)
    if json.loads((args.base_model / "model_index.json").read_text())["_class_name"] != "Kandinsky3Pipeline":
        raise ValueError("Controlled training requires Kandinsky-3 pretrained weights")
    plan = json.loads(args.plan.read_text())
    records = {row['key']: row for rows in plan['roles'].values() for row in rows}
    keys = plan['training'][args.side]
    protocol = {'model': 'kandinsky-3', 
                'base_model': str(args.base_model.resolve()),
                'side': args.side, 
                'training_ids': keys, 
                'dataset': plan['dataset'],
                'steps': args.steps, 
                'batch_size': 4, 
                'rank': args.rank, 
                'resolution': 512,
                'learning_rate': args.learning_rate, 
                'weight_decay': .01, 
                'seed': 12345,
                'trainable': 'UNet attention LoRA only', 
                'augmentation': 'none',
                'sampling': 'shuffle_without_replacement_each_epoch',
                'design': plan.get('design', 'common_plus_A_vs_common'),
                'probe_ids': {name: [row['key'] for row in plan['roles'][name][:plan.get('probe_size', 8)]]
                              for name in plan.get('probe_groups', ['common', 'validation'])},
                'probe_timesteps': [100, 500, 900], 
                'probe_seed': 12345}
    if args.probe_every:
        protocol['probe_every'] = args.probe_every
    folder = args.output_root / 'experiments/controlled/training'
    directory = folder / args.side
    directory.mkdir(parents=True, exist_ok=True)
    protocol['adapter_path'] = str((directory / 'adapter.safetensors').resolve())
    path = directory / 'checkpoint.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True) if path.exists() else None
    if saved is not None and saved['protocol'] != protocol:
        raise ValueError('Training protocol changed: use a separate output root')
    (directory / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    end_step = args.stop_after if args.stop_after is not None else args.steps
    export = directory / ('adapter.safetensors' if end_step == args.steps else f'adapter_step{end_step:04}.safetensors')
    if saved is not None and saved['completed_steps'] > end_step:
        raise ValueError('Checkpoint is beyond the requested stopping point')
    if saved is not None and saved['completed_steps'] == end_step:
        save_file(saved['adapter'], export)
        print('Using completed Kandinsky checkpoint', path, flush=True)
        return
    run_start = time.perf_counter()
    pipe = Kandinsky3Pipeline.from_pretrained(args.base_model, 
                                              torch_dtype=torch.float16,
                                              variant='fp16', 
                                              local_files_only=True).to('cuda')
    pipe.movq.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    set_seed(12345)
    add_lora(pipe.unet, args.rank, 'cuda')
    parameters = {name: p for name, p in pipe.unet.named_parameters() if p.requires_grad}
    initial = {name: p.detach().cpu().contiguous() for name, p in parameters.items()}
    initial_path = folder / 'initial_adapter.safetensors'
    if initial_path.exists():
        from safetensors.torch import load_file
        previous = load_file(initial_path)
        if initial.keys() != previous.keys() or any(not torch.equal(value, previous[name]) for name, value in initial.items()):
            raise ValueError('Shared adapter initialization changed')
    else:
        save_file(initial, initial_path)
    optimizer = torch.optim.AdamW(parameters.values(), lr=args.learning_rate, weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda')
    completed = 0
    if saved is not None:
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(saved['adapter'][name])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        completed = saved['completed_steps']
    pipe.unet.train()
    if completed == 0:
        with (directory / 'loss_probe.jsonl').open('a') as log:
            log.write(json.dumps({'step': 0, 'loss': probe_loss(pipe, plan, args.dataset_root)}) + '\n')
    start = time.perf_counter()
    loss_sum = 0.0
    window_steps = 0
    # Shuffle each training list per epoch and reuse the step-indexed noise schedule.
    for step in range(completed, end_step):
        positions = batch_positions(len(keys), step)
        rows = [records[keys[i]] for i in positions.tolist()]
        images = load_images(rows, args.dataset_root).to('cuda', dtype=torch.float16)
        generator = torch.Generator(device='cuda').manual_seed(12345 + step)
        with torch.no_grad():
            latent = pipe.movq.encode(images).latents
            encoded = pipe.encode_prompt([row['caption'] for row in rows], device='cuda',
                                         do_classifier_free_guidance=False)
        noise = torch.randn(latent.shape, generator=generator, device='cuda', dtype=latent.dtype)
        timesteps = torch.randint(0, pipe.scheduler.config.num_train_timesteps, (len(rows),), generator=generator, device='cuda')
        noisy = pipe.scheduler.add_noise(latent, noise, timesteps)
        if pipe.scheduler.config.prediction_type != 'epsilon':
            raise ValueError('Kandinsky scheduler must predict epsilon')
        # Complete one optimizer update on this batch after AMP adjusts an overflowing scale.
        while True:
            prediction = pipe.unet(noisy, timesteps, encoder_hidden_states=encoded[0], encoder_attention_mask=encoded[2]).sample
            loss = torch.nn.functional.mse_loss(prediction.float(), noise.float())
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss at step {step + 1}')
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if not torch.stack([torch.isfinite(p.grad).all() for p in parameters.values()]).all():
                scale = scaler.get_scale()
                if scale <= 1:
                    raise ValueError(f'Nonfinite gradients at unit loss scale, step {step + 1}')
                scaler.step(optimizer)
                scaler.update()
                row = {'step': step + 1, 
                       'loss': float(loss.detach()),
                       'scale_before': scale, 
                       'scale_after': scaler.get_scale()}
                with (directory / 'amp_overflows.jsonl').open('a') as log:
                    log.write(json.dumps(row) + '\n')
                print(args.side, 'AMP overflow, recomputing the same batch', row, flush=True)
                continue
            gradient_norm = torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            break
        loss_sum += loss.detach()
        window_steps += 1
        if (step + 1) % 100 == 0 or step + 1 == end_step:
            adapter = {name: p.detach().cpu().contiguous() for name, p in parameters.items()}
            pending = path.with_suffix('.partial.pt')
            torch.save({'protocol': protocol, 'completed_steps': step + 1, 'adapter': adapter,
                        'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict()}, pending)
            pending.replace(path)
            row = {'step': step + 1, 'loss': float(loss_sum / window_steps),
                   'loss_last_batch': float(loss.detach()), 'window_steps': window_steps,
                   'gradient_norm_last_batch': float(gradient_norm),
                   'elapsed_seconds': time.perf_counter() - start,
                   'initialization_seconds': start - run_start,
                   'run_elapsed_seconds': time.perf_counter() - run_start}
            with (directory / 'loss.jsonl').open('a') as log:
                log.write(json.dumps(row) + '\n')
            print(args.side, row, flush=True)
            loss_sum = 0.0
            window_steps = 0
        if step + 1 in [100, args.steps] or (args.probe_every and (step + 1) % args.probe_every == 0):
            with (directory / 'loss_probe.jsonl').open('a') as log:
                log.write(json.dumps({'step': step + 1, 'loss': probe_loss(pipe, plan, args.dataset_root)}) + '\n')
    save_file(adapter, export)
    with (directory / 'timing.jsonl').open('a') as log:
        log.write(json.dumps({'from_step': completed, 'to_step': end_step,
                              'initialization_seconds': start - run_start,
                              'elapsed_seconds': time.perf_counter() - run_start,
                              'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                              'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()}) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--side', choices=['included', 'excluded'], required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--probe-every', type=int, default=0)
    parser.add_argument('--stop-after', type=int, choices=[100])
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    if args.rank < 1 or not 0 < args.learning_rate < float('inf') or args.probe_every < 0:
        parser.error('rank and learning-rate must be positive and finite, probe-every must be nonnegative')
    if args.stop_after is not None and args.stop_after > args.steps:
        parser.error('stop-after must not exceed the training budget')
    train(args)
