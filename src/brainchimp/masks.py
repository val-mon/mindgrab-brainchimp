from pathlib import Path

import ants
import polars as pl

import brainchimp
from brainchimp.utils import print_bar

ROOT = Path(brainchimp.__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/masks"
OUT_DIR.mkdir(exist_ok=True)

MB_TEMPLATE = "data/nmt/tpl-NMT31Sym_res-1_T1w.nii.gz"
MB_TEMPLATE_MASK = "data/nmt/tpl-NMT31Sym_res-1_desc-brain_mask.nii.gz"


def compute_mask():
    tpl = ants.image_read(MB_TEMPLATE)
    tpl_mask = ants.image_read(MB_TEMPLATE_MASK)
    df = pl.read_parquet("data/dataset.parquet")

    mask_paths = df["mask_path"].to_list()
    all_mri = df["img_path"][:]
    total = len(all_mri)
    print_bar(0, total)

    # pipeline
    for i, mri_path in enumerate(all_mri):
        original = ants.image_read(mri_path)
        subject = ants.n4_bias_field_correction(original)

        affine = ants.registration(
            fixed=tpl,
            moving=subject,
            type_of_transform="Affine",
            mask=tpl_mask,
            mask_all_stages=True,
        )
        aff_syn = ants.registration(
            fixed=tpl,
            moving=subject,
            type_of_transform="SyN",
            initial_transform=affine["fwdtransforms"],
            mask=tpl_mask,
            mask_all_stages=False,
        )
        mask = ants.apply_transforms(
            fixed=subject,
            moving=tpl_mask,
            transformlist=aff_syn["invtransforms"],
            interpolator="nearestNeighbor",
        )

        # export
        subject_id = Path(mri_path).name.split("_")[0]
        filename = OUT_DIR / f"{subject_id}_mask.nii.gz"
        mask_paths[i] = str(filename.relative_to(ROOT))
        ants.image_write(mask, str(filename))
        ants.plot(
            subject,
            overlay=mask,
            overlay_alpha=0.4,
            axis=2,
            nslices=9,
            ncol=3,
            filename=str(OUT_DIR / f"{subject_id}_qc.png"),
        )

        # print progress
        print_bar(i + 1, total)

    # export complete dataset (with mask path)
    df = df.with_columns(pl.Series("mask_path", mask_paths, dtype=pl.String))
    df.write_parquet(ROOT / "data/complete_dataset.parquet")


if __name__ == "__main__":
    compute_mask()
