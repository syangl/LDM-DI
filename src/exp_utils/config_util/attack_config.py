import argparse
import sys
import os
import json
import torch


def create_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # pipeline group
    pipeline_group = parser.add_argument_group("Pipeline Config")
    pipeline_group.add_argument("--dtype",
                                default="float16",
                                choices=["float16", "float32"],
                                help="Pipeline data type")
    pipeline_group.add_argument("--lora_weights", help="Trained UNet attention adapter safetensors file")

    pipeline_group.add_argument("--base_model_id",
                                default="YOUR_MODEL_PATH",
                                help="Diffusion Model path")

    pipeline_group.add_argument("--local_dataset_path",
                                default="YOUR_LOCAL_DATASET_PATH",
                                help="Root directory containing the source datasets")

    pipeline_group.add_argument("--model_name",
                                type=str,
                                default="stable-diffusion-v1p5",
                                choices=[
                                    "stable-diffusion-v1p5",
                                    "commoncanvas-s-c",
                                    "kandinsky-3",
                                    "sdxl-base-1.0",
                                ],
                                help="Diffusion Model name")


    # attack group
    attack_group = parser.add_argument_group("Attack Config")
    attack_group.add_argument("--num_samples",
                              type=int,
                              default=1,
                              help="Generate sample number")

    attack_group.add_argument("--generate_resolution",
                              type=int,
                              default=512,
                              help="Resolution of generation")

    # dataset group
    dataset_group = parser.add_argument_group("Dataset Config")
    dataset_group.add_argument("--splits",
                               default=["train", "val"],
                               choices=["train", "val"],
                               nargs="+",
                               help="Dataset split")
    dataset_group.add_argument(
        "--used_datasets",
        default=[
            "laion_aesthetics_v2_5p0",
            "D_hold_out_laion_aesthetics_v2_5p0",
        ],
        choices=[
            ## non-iid datasets
            # training sets
            "commoncatalog_cc_by_sa",
            "laion_aesthetics_v2_5p0",
            # hold-out source data
            "coco_2017_val",
            "laion2b_multi_translated",
            "nocaps",
            # calibrated hold-out sets
            "D_base_1",
            "D_base_2",
            
            # TPR group hold-out sets
            "D_hold_out_commoncatalog_cc_by_sa",
            "D_hold_out_laion_aesthetics_v2_5p0",

            # FPR group hold-out sets
            "D_hold_out_1",
            "D_hold_out_2",
        ],
        nargs="+",
        help="Used datasets")

    dataset_group.add_argument(
        "--global_seed",
        type=int,
        default=12345,  # int(time.time())
        help="Load seed")

    dataset_group.add_argument("--dataset_total_num",
                               type=int,
                               default=1000,
                               help="Total number of dataset")

    dataset_group.add_argument("--k_base", type=int, default=400,
                               help="Number of empirical null pairs")
    dataset_group.add_argument("--split_times", type=int, default=100,
                               help="Repeated tests per evaluation pair")
    dataset_group.add_argument("--dataset_sizes", type=int, nargs="+",
                               default=[10, 20, 50, 100, 200, 300, 400, 500],
                               help="Dataset sizes for RQ6")
    dataset_group.add_argument("--rq1_steps", type=int, default=6,
                               help="Number of intervals between RQ1 shift levels")
    dataset_group.add_argument("--rq1_candidates", type=int, default=100,
                               help="Number of non-member candidate pairs measured before RQ1 testing")
    dataset_group.add_argument("--rq1_shift_min", type=float, default=0.06,
                               help="Lower joint-distance bound for RQ1")
    dataset_group.add_argument("--rq1_shift_max", type=float, default=0.22,
                               help="Upper joint-distance bound for RQ1")
    dataset_group.add_argument("--rq1_max_mix", type=float, default=0.6,
                               help="Maximum fraction of COCO replaced in RQ1 candidates")
    dataset_group.add_argument("--rq1_nocaps_max", type=float, default=0.3,
                               help="Fill the replacement with NoCaps up to this fraction, then use LAION-2B")
    dataset_group.add_argument("--rq2_root", help="Shared RQ2/RQ5 input directory containing datasets and intermediate")
    dataset_group.add_argument("--prepared_features", help="Image-feature table for saved distribution pairs")
    parser.add_argument("--controlled_phase", choices=["calibration", "evaluation"],
                        help="Controlled model calibration or target evaluation")
    parser.add_argument("--controlled_side", choices=["included", "excluded"],
                        help="Controlled model training side")
    parser.add_argument("--nonmember_phase", choices=["development", "freeze", "evaluation"],
                        help="Explicit nonmember evaluation phase")
    parser.add_argument("--nonmember_input_root", help="Read-only nonmember directory containing clip embeddings and evaluation trials")
    parser.add_argument("--calibration_cache", help="Saved calibration image IDs and original SCNS pairs")
    parser.add_argument("--development_plan", help="Development image-role manifest used to record overlap with controlled training")
    parser.add_argument("--reference_manifest", help="Source image IDs for controlled preparation")
    parser.add_argument("--output_root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../exp_data")), help="Project output root containing experiments and plot_analyze")
    parser.add_argument("--metadata_root", help="Directory containing saved D_base and hold-out metadata")
    parser.add_argument("--sample_manifest", help="Source image IDs generated by prepare_experiment_data.py")
    parser.add_argument("--image_manifest", help="Dated image manifest for non-member feature extraction")
    parser.add_argument("--feature_root", help="Directory containing saved offline feature dictionaries")
    parser.add_argument("--main_results", help="Original RQ3 model-result directories used as the full-feature reference")
    parser.add_argument("--representation_model", default="facebook/dinov2-base",
                        help="DINOv2-B/14 checkpoint or local model directory")
    parser.add_argument("--representation_batch_size", type=int, default=4,
                        help="Image batch size for frozen DINOv2 feature extraction")

    parser.add_argument("--experiment", choices=["rq1", "rq2_rq5", "rq3"], default="rq3",
                        help="Experiment context for shared feature and calibration outputs")
    parser.add_argument("--num_pairs", type=int, default=500, help="Number of null metadata pairs to generate")
    parser.add_argument("--metric_group", choices=["classifier_validation", "5p0_hold", "ccby_hold", "Dhold12"],
                        help="Output group for semantic and textural distribution measurements")

    # baseline group
    baseline_group = parser.add_argument_group("Baseline Config")
    baseline_group.add_argument("--mia_variant", choices=["full", "secmi", "naivelossmi", "piami", "structuralmi", "rediffusemi", "gradient_maskingmi", "multiple_lossmi", "noise_optimmi"],
                                help="Run one case of the leave-one-MIA-out experiment")
    baseline_group.add_argument("--models", nargs='+', choices=["stable-diffusion-v1p5", "commoncanvas-s-c", "kandinsky-3"],
                                help="Models for the complete MIA ablation experiment")
    baseline_group.add_argument("--workers", type=int, default=4,
                                help="Parallel CPU jobs for the complete MIA ablation experiment")
    baseline_group.add_argument(
        "--baseline",
        type=str,
        default="structuralmi",
        choices=["secmi", "structuralmi", "naivelossmi", "piami", "rediffusemi", "gradient_maskingmi", "multiple_lossmi", "noise_optimmi"],
        help="baseline type")

    # debug group
    debug_group = parser.add_argument_group("Debug")
    debug_group.add_argument(
        "--is_visualize",
        action="store_true",
        default=False,
        help="Visualize mode, will save timestep images to output directory")
    debug_group.add_argument(
        "--is_remove",
        action="store_false",
        default=True,
        help="Skip the initial removal of attack output files"
    )

    return parser


# global configuration
print("ArgumentParser Initializing...")

# create attack args
parser = create_parser()
attack_args = parser.parse_args()
# datesetname for plot
dataset_plot_names = {
    "coco_2017_val": "COCO2017-val",
    "laion_aesthetics_v2_5p0": "LAION Aesthetics v2 5+",
    "commoncatalog_cc_by_sa": "CommonCatalog CC-BY-SA",
    "laion2b_multi_translated": "LAION-2B Multi Translated",
    "nocaps": "NoCaps",
    "D_hold_out_commoncatalog_cc_by_sa": "Hold-out of CommonCatalog CC-BY-SA",
    "D_hold_out_laion_aesthetics_v2_5p0": "Hold-out of LAION Aesthetics v2 5+",
    "D_base_1": "Calibrated Hold-out Base-1",
    "D_base_2": "Calibrated Hold-out Base-2",
}
model_plot_names = {
    "stable-diffusion-v1p5": "Stable-Diffusion-v1-5",
    "commoncanvas-s-c": "CommonCanvas-S-C",
    "kandinsky-3": "Kandinsky-3",
    "sdxl-base-1.0": "SDXL-base-1.0",
}
# get model path
if attack_args.dtype == "float16":
    attack_args.base_model_id = os.path.join(
        attack_args.base_model_id, attack_args.model_name, "fp16")
    print(f"Using {attack_args.base_model_id}")
else:
    attack_args.base_model_id = os.path.join(
        attack_args.base_model_id, attack_args.model_name, "fp32")
    print(f"Using {attack_args.base_model_id}")
# set pipeline dtype
PIPE_TYPE = torch.float32 if attack_args.dtype == "float32" else torch.float16
# check args legality
assert len(attack_args.used_datasets) == 2, \
    "attack_args.used_datasets must have two elements."
assert len(attack_args.splits) == 2, \
    "attack_args.splits must have two elements."


# Assign measurement output groups by dataset pair.
metric_groups = {
    ("coco_2017_val", "coco_2017_val"): "classifier_validation",
    ("laion2b_multi_translated", "coco_2017_val"): "classifier_validation",
    ("nocaps", "coco_2017_val"): "classifier_validation",
    ("laion_aesthetics_v2_5p0", "D_hold_out_laion_aesthetics_v2_5p0"): "5p0_hold",
    ("commoncatalog_cc_by_sa", "D_hold_out_commoncatalog_cc_by_sa"): "ccby_hold",
    ("D_hold_out_1", "D_hold_out_2"): "Dhold12",
}
metric_pair = tuple(attack_args.used_datasets)
if attack_args.metric_group is None and metric_pair in metric_groups:
    attack_args.metric_group = metric_groups[metric_pair]

# output root path
OUTPUT_ROOT_PATH = attack_args.output_root
ORIGINAL_DATASETS = [
    "commoncatalog_cc_by_sa",
    "laion_aesthetics_v2_5p0",
    "coco_2017_val",
    "laion2b_multi_translated",
    "nocaps",
]
METADATA_ROOT_PATH = attack_args.metadata_root or os.path.join(OUTPUT_ROOT_PATH, "experiments", "shared_res", "datasets")
if attack_args.experiment == "rq2_rq5":
    BASE_METADATA_ROOT_PATH = attack_args.metadata_root or os.path.join(OUTPUT_ROOT_PATH, "experiments", "shared_res", "RQ2_RQ5_calibration_pool", "datasets")
else:
    BASE_METADATA_ROOT_PATH = METADATA_ROOT_PATH

# statistic path
if attack_args.metric_group == "classifier_validation":
    STATISTIC_ROOT_PATH = f"{OUTPUT_ROOT_PATH}/experiments/shared_res/classifier_validation/"
elif attack_args.metric_group is not None:
    STATISTIC_ROOT_PATH = f"{OUTPUT_ROOT_PATH}/experiments/RQ2_hyperparameters/distribution_metrics/{attack_args.metric_group}/"
else:
    STATISTIC_ROOT_PATH = f"{OUTPUT_ROOT_PATH}/experiments/shared_res/distribution_metrics/"
# plot path
PLOT_DIR = f"{OUTPUT_ROOT_PATH}/plot_analyze/shared_res/distribution_metrics/"
# MI evaluation path
MI_DIR = f"{OUTPUT_ROOT_PATH}/plot_analyze/shared_res/mia_eval/{attack_args.model_name}/"

############################################## train set ##############################################
# create dataset config
dataset_config_1 = {
    "dataset": attack_args.used_datasets[0],
    "load_path": f"{attack_args.local_dataset_path if attack_args.used_datasets[0] in ORIGINAL_DATASETS else METADATA_ROOT_PATH}/{attack_args.used_datasets[0]}/data/{attack_args.splits[0]}",
    "load_num": attack_args.dataset_total_num,
    "split": attack_args.splits[0],
}

# create paths
# output path
TRAIN_OUTPUT_DIR = f"{OUTPUT_ROOT_PATH}/experiments/shared_res/mia_scores/{dataset_config_1['dataset']}/{attack_args.model_name}/"
# statistic path
TRAIN_STATISTIC_DIR = f"{STATISTIC_ROOT_PATH}/{dataset_config_1['dataset']}/{attack_args.model_name}/"

###################################################### hold out set #############################################
# create dataset config
dataset_config_2 = {
    "dataset": attack_args.used_datasets[1],
    "load_path": f"{attack_args.local_dataset_path if attack_args.used_datasets[1] in ORIGINAL_DATASETS else METADATA_ROOT_PATH}/{attack_args.used_datasets[1]}/data/{attack_args.splits[1]}",
    "load_num": attack_args.dataset_total_num,
    "split": attack_args.splits[1],
}

# create paths
# output path
HOLD_OUT_OUTPUT_DIR = f"{OUTPUT_ROOT_PATH}/experiments/shared_res/mia_scores/{dataset_config_2['dataset']}/{attack_args.model_name}/"
# statistic path
HOLD_OUT_STATISTIC_DIR = f"{STATISTIC_ROOT_PATH}/{dataset_config_2['dataset']}/{attack_args.model_name}/"


##################################################### save arguments configuration #####################################
# save arguments configuration
entry_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
config_dataset_names = {
    "laion_aesthetics_v2_5p0": "laion5",
    "commoncatalog_cc_by_sa": "ccsa",
    "coco_2017_val": "coco",
    "laion2b_multi_translated": "laion2b",
    "nocaps": "nocaps",
    "D_hold_out_laion_aesthetics_v2_5p0": "hold_laion5",
    "D_hold_out_commoncatalog_cc_by_sa": "hold_ccsa",
    "D_hold_out_1": "hold1", "D_hold_out_2": "hold2",
    "D_base_1": "base1", "D_base_2": "base2",
}
config_model_names = {"stable-diffusion-v1p5": "sd15", "commoncanvas-s-c": "ccsc", "kandinsky-3": "k3", "sdxl-base-1.0": "sdxl"}
# Ablation archives already contain their inputs and parameters.
if entry_name not in ["run_mia_ablation", "run_mia_ablation_all"]:
    config_dir = os.path.join(OUTPUT_ROOT_PATH, "experiments", "shared_res", "configs", entry_name, attack_args.experiment)
    os.makedirs(config_dir, exist_ok=True)
    config_name = "__".join([config_dataset_names.get(name, name) for name in attack_args.used_datasets]
                            + [config_model_names[attack_args.model_name]]) + ".json"
    with open(
            os.path.join(config_dir, config_name),
            "w",
            encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "attack_args": vars(attack_args),
                    "dataset_config_1": dataset_config_1,
                    "train_output_dir": TRAIN_OUTPUT_DIR,
                    "train_statistic_dir": TRAIN_STATISTIC_DIR,
                    "dataset_config_2": dataset_config_2,
                    "hold_out_output_dir": HOLD_OUT_OUTPUT_DIR,
                    "hold_out_statistic_dir": HOLD_OUT_STATISTIC_DIR,
                    "mi_eval_dir": MI_DIR,
                },
                indent=4,
                ensure_ascii=False))


####################################### Pipeline Inference Related #############################################
# unified parameter configuration
def get_unet_kwargs(pipe, **kwargs):
    # update kwargs
    encode_prompt_addtions = kwargs.get("encode_prompt_addtions", None)
    kwargs.update(encode_prompt_addtions)

    # get unet_kwargs according to pipe type
    pipe_cls_name = pipe.__class__.__name__
    unet_kwargs = {}

    if pipe_cls_name in [
            "StableDiffusionPipeline",
            "StableDiffusionImg2ImgPipeline",
    ]:
        unet_kwargs = {
            'sample': kwargs.get("sample", None),
            'timestep': kwargs.get("timestep", None),
            'encoder_hidden_states':kwargs.get("encoder_hidden_states", None),
            'return_dict':kwargs.get("return_dict", False),
        }
    elif pipe_cls_name in [
        "Kandinsky3Pipeline",
    ]:
        unet_kwargs = {
            'sample': kwargs.get("sample", None),
            'timestep': kwargs.get("timestep", None),
            'encoder_hidden_states':kwargs.get("encoder_hidden_states", None),
            'encoder_attention_mask':kwargs.get("encoder_attention_mask", None),
            'return_dict':kwargs.get("return_dict", False),
        }
    elif pipe_cls_name in [
            "StableDiffusionXLPipeline",
    ]:
        # get prompt_embeds
        prompt_embeds = kwargs.get("encoder_hidden_states", None)
        pooled_prompt_embeds = kwargs.get("pooled_prompt_embeds", None)
        batch_size = prompt_embeds.shape[0]

        # prepare added time ids & embeddings
        add_text_embeds = pooled_prompt_embeds
        if pipe.text_encoder_2 is None:
            text_encoder_projection_dim = int(pooled_prompt_embeds.shape[-1])
        else:
            text_encoder_projection_dim = pipe.text_encoder_2.config.projection_dim

        add_time_ids = pipe._get_add_time_ids(
            (attack_args.generate_resolution, attack_args.generate_resolution),
            (0, 0),
            (attack_args.generate_resolution, attack_args.generate_resolution),
            dtype=prompt_embeds.dtype,
            text_encoder_projection_dim=text_encoder_projection_dim,
        )

        prompt_embeds = prompt_embeds.to(pipe._execution_device)
        add_text_embeds = add_text_embeds.to(pipe._execution_device)
        add_time_ids = add_time_ids.to(pipe._execution_device).repeat(batch_size * 1, 1)

        # unet_kwargs
        added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
        unet_kwargs = {
            'sample': kwargs.get("sample", None),
            'timestep': kwargs.get("timestep", None),
            'encoder_hidden_states':prompt_embeds,
            'added_cond_kwargs':added_cond_kwargs,
            'return_dict':kwargs.get("return_dict", False),
        }

    return unet_kwargs
