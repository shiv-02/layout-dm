import copy
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend
import math
import os
from omegaconf import OmegaConf

import torch
from torch_geometric.utils import to_dense_adj
import torchvision.transforms as T
from fsspec.core import url_to_fs
from hydra.utils import instantiate
from trainer.data.util import AddCanvasElement, AddRelationConstraints, sparse_to_dense
from trainer.global_configs import DATASET_DIR, JOB_DIR
from trainer.helpers.layout_tokenizer import LayoutSequenceTokenizer
from trainer.helpers.sampling import SAMPLING_CONFIG_DICT
from trainer.helpers.task import get_cond, filter_canvas
from trainer.helpers.visualization import (
    save_gif,
    save_image,
    save_label,
    save_label_with_size,
    save_relation,
)
from trainer.hydra_configs import TestConfig


def setup_config(cond_type="cwh", w_canvas=False, n_samples=4, target_index=0):
    """Setup configuration parameters and load training config."""
    SIZE = (360, 240)

    job_dir = os.path.join(JOB_DIR, "layoutdm_publaynet/0")

    config_path = os.path.join(job_dir, "config.yaml")
    fs, _ = url_to_fs(config_path)
    if fs.exists(config_path):
        with fs.open(config_path, "rb") as file_obj:
            train_cfg = OmegaConf.load(file_obj)
    else:
        raise FileNotFoundError
    train_cfg.dataset.dir = DATASET_DIR

    test_cfg = OmegaConf.structured(TestConfig)
    test_cfg.cond = cond_type
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sampling_cfg = OmegaConf.structured(SAMPLING_CONFIG_DICT[test_cfg.sampling])
    OmegaConf.set_struct(sampling_cfg, False)

    return (
        train_cfg,
        test_cfg,
        sampling_cfg,
        device,
        SIZE,
        job_dir,
        fs,
        n_samples,
        target_index,
        w_canvas,
    )


def initialize_model_and_dataset(
    train_cfg, test_cfg, sampling_cfg, device, job_dir, fs, w_canvas, cond_type, SIZE
):
    """Initialize data and model."""
    tokenizer = LayoutSequenceTokenizer(
        data_cfg=train_cfg.data, dataset_cfg=train_cfg.dataset
    )
    model = instantiate(train_cfg.model)(
        backbone_cfg=train_cfg.backbone, tokenizer=tokenizer
    ).to(device)
    model_path = os.path.join(job_dir, "best_model.pt")
    with fs.open(model_path, "rb") as file_obj:
        model.load_state_dict(torch.load(file_obj))
    model = model.to(device)
    model.eval()
    sampling_cfg = model.aggregate_sampling_settings(sampling_cfg, test_cfg)

    if w_canvas:
        # add canvas and shift label id to load relation gts
        assert cond_type == "relation"
        transform = T.Compose(
            [
                AddCanvasElement(),
                AddRelationConstraints(edge_ratio=0.1),
            ]
        )
    else:
        assert cond_type != "relation"
        transform = None
    dataset = instantiate(train_cfg.dataset)(split="test", transform=transform)
    save_kwargs = {
        "colors": dataset.colors,
        "names": dataset.labels,
        "canvas_size": SIZE,
        "use_grid": True,
    }

    return model, tokenizer, dataset, save_kwargs, sampling_cfg


def visualize_real_data(dataset, target_index, model, tokenizer, w_canvas, save_kwargs):
    """Load target data and visualize ground truth."""
    bbox, label, _, mask = sparse_to_dense(dataset[target_index])
    print(f"{bbox=}")
    print(f"{label=}")
    print(f"{mask=}")
    gt_cond = model.tokenizer.encode({"label": label, "mask": mask, "bbox": bbox})
    if "bos" in tokenizer.special_tokens:
        gt = model.tokenizer.decode(gt_cond["seq"][:, 1:])
    else:
        gt = model.tokenizer.decode(gt_cond["seq"])
    if w_canvas:
        gt = filter_canvas(gt)  # remove canvas attributes before visualization

    plt.figure(figsize=(10, 6))
    plt.axis("off")
    plt.title("Ground Truth Layout")
    plt.imshow(save_image(gt["bbox"], gt["label"], gt["mask"], **save_kwargs))
    plt.tight_layout()
    plt.savefig("01_ground_truth_layout.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("Ground truth layout saved to: 01_ground_truth_layout.png")

    return gt


def generate_unconditional(model, n_samples, sampling_cfg, save_kwargs, cond_type):
    """Generate unconditional layouts."""
    assert cond_type == "unconditional"
    pred = model.sample(batch_size=n_samples, cond=None, sampling_cfg=sampling_cfg)

    plt.figure(figsize=(12, 8))
    plt.axis("off")
    plt.title("Unconditional Generation")
    plt.imshow(save_image(pred["bbox"], pred["label"], pred["mask"], **save_kwargs))
    plt.tight_layout()
    plt.savefig("02_unconditional_generation.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("Unconditional generation saved to: 02_unconditional_generation.png")

    return pred


def generate_conditional(
    model, dataset, target_index, cond_type, n_samples, sampling_cfg
):
    """Generate conditional layouts."""
    cond = get_cond(
        batch=dataset[target_index],
        tokenizer=model.tokenizer,
        cond_type=cond_type,
        model_type=type(model).__name__,
    )
    print(f"{dataset[target_index]=}")
    print(f"{cond=}")
    pred = model.sample(batch_size=n_samples, cond=cond, sampling_cfg=sampling_cfg)

    return pred, cond


def visualize_conditional_inputs(pred, cond, model, cond_type, save_kwargs):
    """Visualize conditional inputs based on condition type."""
    plt.figure(figsize=(10, 6))
    plt.axis("off")
    plt.title(f"Conditional Input ({cond_type})")

    input_ = model.tokenizer.decode(cond["seq"].cpu())
    mask = pred["mask"][0]
    label, bbox = pred["label"][0][mask], pred["bbox"][0][mask]

    if cond_type == "c":
        plt.imshow(save_label(label, **save_kwargs))
    elif cond_type == "cwh":
        plt.imshow(save_label_with_size(label, bbox, **save_kwargs))
    elif cond_type == "relation":
        data = cond["batch_w_canvas"]
        edge_attr = to_dense_adj(data.edge_index, data.batch, data.edge_attr)
        plt.imshow(
            save_relation(
                label_with_canvas=data.y.cpu(),
                edge_attr=edge_attr.cpu()[0],
                **save_kwargs,
            )
        )
    elif cond_type == "partial":
        plt.imshow(
            save_image(input_["bbox"], input_["label"], input_["mask"], **save_kwargs)
        )
    elif cond_type == "refinement":
        noisy_input = model.tokenizer.decode(cond["seq_orig"].cpu())
        plt.imshow(
            save_image(
                noisy_input["bbox"][0:1],
                noisy_input["label"][0:1],
                noisy_input["mask"][0:1],
                **save_kwargs,
            )
        )

    plt.tight_layout()
    plt.savefig(f"03_conditional_input_{cond_type}.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(
        f"Conditional input ({cond_type}) saved to: 03_conditional_input_{cond_type}.png"
    )


def visualize_conditional_outputs(pred, n_samples, save_kwargs):
    """Visualize conditional generation outputs."""
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.set_axis_off()
    ax.set_title("Conditional Generation Results")
    ax.imshow(
        save_image(
            pred["bbox"],
            pred["label"],
            pred["mask"],
            **save_kwargs,
            nrow=int(math.sqrt(n_samples) * 2),
        )
    )
    plt.tight_layout()
    plt.savefig("04_conditional_outputs.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("Conditional outputs saved to: 04_conditional_outputs.png")


def make_generation_gif(model, sampling_cfg, save_kwargs):
    """Make GIF for unconditional generation process."""
    new_save_kwargs = copy.deepcopy(save_kwargs)
    new_save_kwargs.pop("use_grid")

    ids_list = model.model.sample(
        batch_size=4,
        sampling_cfg=sampling_cfg,
        get_intermediate_results=True,
    )

    images = []
    for ids in ids_list:
        layouts = model.tokenizer.decode(ids)
        image = save_image(
            layouts["bbox"], layouts["label"], layouts["mask"], **new_save_kwargs
        )
        images.append(image)

    N_step = len(images)
    images = images[int(0.5 * N_step) :]

    gif_folder = "./animation_output"

    # Create tmp directory if it doesn't exist
    os.makedirs(gif_folder, exist_ok=True)
    save_gif(images, os.path.join(gif_folder, "animation_{}.gif"))
    print(f"GIF animation saved to {gif_folder}/animation_*.gif")


def visualize_all_label_colors(save_kwargs):
    """Dump colors of all labels."""
    labels = []
    for i, name in enumerate(save_kwargs["names"]):
        if "_cutout" in name:
            continue
        else:
            labels.append(i)

    plt.figure(figsize=(8, 10))
    plt.axis("off")
    plt.title("All Label Colors")
    plt.imshow(save_label(labels, **save_kwargs))
    plt.tight_layout()
    plt.savefig("06_all_label_colors.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("All label colors saved to: 06_all_label_colors.png")


def main():
    """Main function to run the demo."""
    # User tunable parameters
    cond_type = "cwh"  # choices: unconditional, c, cwh, partial, refinement, relation
    w_canvas = False  # set to True for relation task
    n_samples = 4  # num. of samples to generate at once
    target_index = 0  # index of real data, partial fields in it are used for conditional generation

    print(f"Running demo with condition type: {cond_type}")
    print(f"Canvas mode: {w_canvas}")
    print(f"Number of samples: {n_samples}")

    # Setup configuration
    (
        train_cfg,
        test_cfg,
        sampling_cfg,
        device,
        SIZE,
        job_dir,
        fs,
        n_samples,
        target_index,
        w_canvas,
    ) = setup_config(cond_type, w_canvas, n_samples, target_index)

    # Initialize model and dataset
    model, tokenizer, dataset, save_kwargs, sampling_cfg = initialize_model_and_dataset(
        train_cfg,
        test_cfg,
        sampling_cfg,
        device,
        job_dir,
        fs,
        w_canvas,
        cond_type,
        SIZE,
    )

    # Visualize real data
    print("\n1. Visualizing Ground Truth Data...")
    gt = visualize_real_data(
        dataset, target_index, model, tokenizer, w_canvas, save_kwargs
    )

    # Generate and visualize based on condition type
    if cond_type == "unconditional":
        print("\n2. Generating Unconditional Layouts...")
        pred = generate_unconditional(
            model, n_samples, sampling_cfg, save_kwargs, cond_type
        )
    else:
        print(f"\n2. Generating Conditional Layouts ({cond_type})...")
        pred, cond = generate_conditional(
            model, dataset, target_index, cond_type, n_samples, sampling_cfg
        )

        print("\n3. Visualizing Conditional Inputs...")
        visualize_conditional_inputs(pred, cond, model, cond_type, save_kwargs)

        print("\n4. Visualizing Conditional Outputs...")
        visualize_conditional_outputs(pred, n_samples, save_kwargs)

    # Optional: Make GIF animation
    print("\n5. Creating Generation GIF...")
    try:
        make_generation_gif(model, sampling_cfg, save_kwargs)
    except Exception as e:
        print(f"GIF creation failed: {e}")

    # Show all label colors
    print("\n6. Showing All Label Colors...")
    visualize_all_label_colors(save_kwargs)

    print("\nDemo completed!")


if __name__ == "__main__":
    main()
