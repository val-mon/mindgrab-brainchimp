import argparse
from pathlib import Path

import nibabel as nib
import polars as pl
import torch

from brainchimp.meshnet import MeshNet, predict
from brainchimp.metrics import dice, hd95, volume_error
from brainchimp.utils import print_bar

ROOT = Path.cwd()
OUTPUTS = ROOT / "outputs"


def loss_function(img_to_segment, truth_segementation, model, scale=1.0):
    mask_truth = truth_segementation.get_fdata() > 0
    mask_pred = predict(model, img_to_segment, scale=scale).get_fdata() > 0

    voxel_size = img_to_segment.header.get_zooms()
    percent_vol_error, _ = volume_error(mask_truth, mask_pred, voxel_size)

    return dice(mask_truth, mask_pred), hd95(mask_truth, mask_pred, voxel_size), percent_vol_error


def evaluate(df, output_dir, weights, scale):
    print(f"[INFO](evaluate): loading the model from {weights}")

    model = MeshNet(1, 2, 15, "data/mindgrab/model.json")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)

    data = {
        "dice": [],
        "hd95 [mm]": [],
        "volume_error [%]": [],
    }
    total = len(df)
    print("[INFO](evaluate): computing metrics")
    print_bar(0, total)

    for i, row in enumerate(df.iter_rows(named=True)):
        img = nib.load(row["img_path"])
        truth = nib.load(row["mask_path"])

        computed_dice, computed_hd95, computed_vol_error = loss_function(
            img, truth, model, scale=scale
        )

        data["dice"].append(computed_dice)
        data["hd95 [mm]"].append(computed_hd95)
        data["volume_error [%]"].append(computed_vol_error)

        print_bar(i + 1, total)

    metrics = pl.DataFrame(data)
    assert metrics.height == df.height

    out = output_dir / "results.tsv"
    print(f"[INFO](evaluate): exporting to {out.relative_to(ROOT)}")
    print()
    combine = df.hstack(metrics)
    combine.write_csv(out, separator="\t")


def stats(output_dir):
    print("[INFO](stats): loading parquet")

    stats = ""
    file = output_dir / "results.tsv"
    df = pl.read_csv(file, separator="\t")

    metrics = ["dice", "hd95 [mm]", "volume_error [%]"]
    species = df["species"].unique().to_list()

    stats += "### unique species\n" + str(species) + "\n\n"

    def _metric_stats(df, metric):
        mean_val = round(df[metric].mean(), 2)
        median_val = round(df[metric].median(), 2)
        std_val = round(df[metric].std(), 2)
        return f"| {metric} | {mean_val} | {median_val} | {std_val} |\n"

    def _df_stats(df, title):
        res = ""
        res += f"### {title} ({df.height} subjects)\n"
        res += "| metric | mean | median | std |\n"
        res += "| :--- | :--- | :--- | :--- |\n"
        for metric in metrics:
            res += _metric_stats(df, metric)
        return res + "\n"

    print("[INFO](stats): computing stats")
    stats += _df_stats(df, "global")
    for s in species:
        stats += _df_stats(df.filter(df["species"] == s), s)

    out = file.with_name("results.md")
    print(f"[INFO](stats): exporting to {out.relative_to(ROOT)}")
    print()
    out.write_text(stats, encoding="utf-8")


if __name__ == "__main__":
    """
    usage:
        mindgrab-s2.6   : `python -m brainchimp.evaluate`
        mindgrab-s1.0   : `python -m brainchimp.evaluate --system mindgrab-s1.0 --scale 1.0`
        finetuned-s2.6  : `python -m brainchimp.evaluate --system finetuned-s2.6 --weights data/mindgrab_finetuned/final_model/final.pth`
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--system", type=str, default="mindgrab-s2.6")
    parser.add_argument("--weights", type=str, default="data/mindgrab/model.pth")
    parser.add_argument("--scale", type=float, default=2.6)
    args = parser.parse_args()

    df = pl.read_parquet("data/complete_dataset.parquet")[:]
    df_testsite = df.filter(df["site"] == "ion")

    output_dir = OUTPUTS / args.system
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluate(df_testsite, output_dir, args.weights, args.scale)
    stats(output_dir)
