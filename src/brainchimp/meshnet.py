"""
Source: https://github.com/neuroneural/catalyst_example/blob/629cb45a43edad482551dd7015446c9089ad5e67/meshnet_gn.py#L61-L293
Commit: https://github.com/neuroneural/catalyst_example/blob/629cb45a43edad482551dd7015446c9089ad5e67
LICENSE: https://github.com/neuroneural/catalyst_example/blob/629cb45a43edad482551dd7015446c9089ad5e67/LICENSE
"""

import json
import os
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from .conform import conform, unconform
from .metrics import dice

ROOT = Path.cwd()
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


def set_channel_num(config, in_channels, n_classes, channels):
    """
    Takes a configuration json for a convolutional neural network of MeshNet architecture and changes it to have the specified number of input channels, output classes, and number of channels that each layer except the input and output layers have.

    Args:
        config (dict): The configuration json for the network.
        in_channels (int): The number of input channels.
        n_classes (int): The number of output classes.
        channels (int): The number of channels that each layer except the input and output layers will have.

    Returns:
        dict: The updated configuration json.
    """
    # input layer
    config["layers"][0]["in_channels"] = in_channels
    config["layers"][0]["out_channels"] = channels

    # output layer
    config["layers"][-1]["in_channels"] = channels
    config["layers"][-1]["out_channels"] = n_classes

    # hidden layers
    for layer in config["layers"][1:-1]:
        layer["in_channels"] = layer["out_channels"] = channels

    return config


def construct_layer(dropout_p=0, bnorm=True, gelu=False, *args, **kwargs):
    """Constructs a configurable Convolutional block with Batch Normalization and Dropout.

    Args:
    dropout_p (float): Dropout probability. Default is 0.
    bnorm (bool): Whether to include batch normalization. Default is True.
    gelu (bool): Whether to use GELU activation. Default is False.
    *args: Additional positional arguments to pass to nn.Conv3d.
    **kwargs: Additional keyword arguments to pass to nn.Conv3d.

    Returns:
    nn.Sequential: A sequential container of Convolutional block with optional Batch Normalization and Dropout.
    """
    layers = []
    layers.append(nn.Conv3d(*args, **kwargs))
    if bnorm:
        # track_running_stats=False is needed to run the forward mode AD
        # layers.append(
        #     nn.BatchNorm3d(kwargs["out_channels"], track_running_stats=True)
        # )
        layers.append(
            nn.GroupNorm(
                num_groups=kwargs["out_channels"],
                num_channels=kwargs["out_channels"],
                affine=False,
            )
        )

    layers.append(nn.GELU() if gelu else nn.ReLU(inplace=True))
    if dropout_p > 0:
        layers.append(nn.Dropout3d(dropout_p))
    return nn.Sequential(*layers)


def init_weights(model, relu=True):
    """Set weights to be xavier normal for all Convs"""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            if relu:
                # nn.init.xavier_normal_(
                #    m.weight, gain=nn.init.calculate_gain("relu")
                # )
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            else:
                fan_in = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.in_channels
                nn.init.normal_(m.weight, 0, torch.sqrt(torch.tensor(1.0 / fan_in)))
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)


class MeshNet(nn.Module):
    """Configurable MeshNet from https://arxiv.org/pdf/1612.00940.pdf"""

    def __init__(self, in_channels, n_classes, channels, config_file, fat=None):
        """Init"""
        with open(config_file, "r") as f:
            config = set_channel_num(json.load(f), in_channels, n_classes, channels)

        if fat is not None:
            chn = int(channels * 1.5)
            if fat in {"i", "io"}:
                config["layers"][0]["out_channels"] = chn
                config["layers"][1]["in_channels"] = chn
            if fat == "io":
                config["layers"][-1]["in_channels"] = chn
                config["layers"][-2]["out_channels"] = chn
            if fat == "b":
                config["layers"][3]["out_channels"] = chn
                config["layers"][4]["in_channels"] = chn

        super(MeshNet, self).__init__()

        layers = [
            construct_layer(
                dropout_p=config["dropout_p"],
                bnorm=config["bnorm"],
                gelu=config["gelu"],
                # with layer-norm we need no bias as we z-score channels anyway
                **{**block_kwargs, "bias": False},  # **block_kwargs,
            )
            for block_kwargs in config["layers"]
        ]
        # layers[-1] = SequentialConvLayer(
        #    layers[-1][0].in_channels, layers[-1][0].out_channels
        # )
        layers[-1] = layers[-1][0]
        self.model = nn.Sequential(*layers)
        # Add bias to the last layer
        self.model[-1].bias = nn.Parameter(torch.zeros(self.model[-1].out_channels))
        init_weights(self.model)

    def forward(self, x):
        """Forward pass"""
        x = self.model(x)
        return x


def normalize(img_data, qmin=0.02, qmax=0.98, eps=1e-3):
    qlow = np.quantile(img_data, qmin)
    qhigh = np.quantile(img_data, qmax)
    img_data = (img_data - qlow) / (qhigh - qlow + eps)
    img_data = np.clip(img_data, 0, 1).astype(np.float32)
    return img_data


def predict(net, volume, scale=1, showdevice=False):
    conformed = conform(img=volume, scale=scale, order=1)

    data = normalize(conformed.get_fdata())
    device = (
        torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    )
    X = torch.from_numpy(data).unsqueeze(0).unsqueeze(0).to(device)
    net = net.to(device)

    if showdevice:
        print(f"[INFO](predict): device = {device}")
    net.eval()
    with torch.inference_mode():
        if device in ["mps", "cuda"]:
            with torch.autocast(device_type=device, dtype=torch.float16):
                labels = net(X).argmax(dim=1)[0].cpu().numpy()
        else:
            labels = net(X).argmax(dim=1)[0].cpu().numpy()

    labels = np.asarray((labels == 1), dtype=np.uint8)
    mask = nib.Nifti1Image(labels, conformed.affine)
    return unconform(mask, volume, scale=scale)


if __name__ == "__main__":
    print("[INFO](main): loading mindgrab")
    model = MeshNet(1, 2, 15, "data/mindgrab/model.json")
    state = torch.load(
        "data/mindgrab_finetuned/final_model/final.pth", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=True)

    print("[INFO](main): computing mask")
    hb = nib.load(DATA / "human/brain.nii.gz")
    hb_cmask = nib.load(OUTPUTS / "hb_mask.nii.gz")
    hb_cmask_rebuild = predict(model, hb)

    print("[INFO](main): computing dice")
    res = dice(hb_cmask.get_fdata() > 0, hb_cmask_rebuild.get_fdata() > 0)  # type: ignore
    print(f"dice: {res}")

    if (1 - res) < 0.1:
        print("[INFO](main): exporting new mask")
        nib.save(hb_cmask_rebuild, str(OUTPUTS / "hb_mask_rebuild.nii.gz"))
