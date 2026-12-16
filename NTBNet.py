import os
import argparse
import glob
import random
import math

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tfrecord.torch.dataset import TFRecordDataset
from tqdm import tqdm

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from skimage.metrics import structural_similarity as ssim


# ==========================================
# 1. Configuration
# ==========================================
VARIANT_NAME = "skip_gate_only"
TFRECORD_DIR = os.environ.get("GLEND_TEMPORAL", "./patch/")
OUTPUT_DIR = os.environ.get("GLEND_NTB_OUTPUT", "./outputs/ntbnet/")

BATCH_SIZE = 1
EPOCHS = 50
RESUME_CHECKPOINT = os.environ.get("GLEND_NTB_RESUME") or None
RESUME_OPTIMIZER = True
PATCH_SIZE = 512
LEARNING_RATE = 1e-4
ETA_MIN = 1e-6
COSINE_T_0 = 10
COSINE_T_MULT = 2
BASE_FILTERS = 32
NUM_WORKERS = 0
SEED = 42

VAL_SPLIT = 0.2
EVAL_FREQ = 5
VIS_FREQ = 10

GLOBAL_MAX = 6300.0
ALL_YEARS = [str(year) for year in range(1992, 2013)]
INPUT_YEARS_DESC = list(range(2012, 1999, -1))
TARGET_YEARS_DESC = list(range(1999, 1991, -1))

os.makedirs(os.path.join(OUTPUT_DIR, "metrics"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "visualizations"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "checkpoints"), exist_ok=True)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# ==========================================
# 2. Basic spatiotemporal blocks
# ==========================================
class TimeDistributed(nn.Module):
    """Apply a 2D module to each time step of a 5D tensor: (B, T, C, H, W)."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        b, t, c, h, w = x.shape
        y = self.module(x.reshape(b * t, c, h, w))
        return y.reshape(b, t, y.size(1), y.size(2), y.size(3))


class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state
        combined = torch.cat([input_tensor, h_cur], dim=1)
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)

        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class SeqConvLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        self.cell = ConvLSTMCell(input_dim, hidden_dim, kernel_size)
        self.hidden_dim = hidden_dim

    def forward(self, x):
        b, seq_len, _, h, w = x.shape
        h_state = torch.zeros(b, self.hidden_dim, h, w, device=x.device, dtype=x.dtype)
        c_state = torch.zeros(b, self.hidden_dim, h, w, device=x.device, dtype=x.dtype)

        output_seq = []
        for t in range(seq_len):
            h_state, c_state = self.cell(x[:, t], (h_state, c_state))
            output_seq.append(h_state)

        return torch.stack(output_seq, dim=1)


# ==========================================
# 3. Skip Attention Gate
# ==========================================
class AttentionGate5D(nn.Module):
    """
    Attention U-Net style gate for ConvLSTM skip connections.
    Both skip and gate tensors are shaped as (B, T, C, H, W).
    """

    def __init__(self, skip_channels, gate_channels, inter_channels=None):
        super().__init__()
        inter_channels = inter_channels or max(skip_channels // 2, 8)
        self.theta = nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False)
        self.phi = nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        nn.init.zeros_(self.psi.weight)
        nn.init.constant_(self.psi.bias, 2.0)

    def forward(self, skip, gate):
        b, t, c_skip, h, w = skip.shape
        skip_2d = skip.reshape(b * t, c_skip, h, w)
        gate_2d = gate.reshape(b * t, gate.size(2), gate.size(3), gate.size(4))

        if gate_2d.shape[-2:] != (h, w):
            gate_2d = F.interpolate(gate_2d, size=(h, w), mode="bilinear", align_corners=False)

        attn = self.theta(skip_2d) + self.phi(gate_2d)
        attn = self.sigmoid(self.psi(self.relu(attn)))
        gated_skip = skip_2d * attn
        return gated_skip.reshape(b, t, c_skip, h, w)


# ==========================================
# 4. Model: original U-ConvLSTM + skip gates
# ==========================================
class UConvLSTM_SkipGate(nn.Module):
    def __init__(self, in_channels, out_channels=1, base_filters=32):
        super().__init__()

        self.enc1 = SeqConvLSTM(in_channels, base_filters)
        self.pool1 = TimeDistributed(nn.MaxPool2d(kernel_size=2, stride=2))

        self.enc2 = SeqConvLSTM(base_filters, base_filters * 2)
        self.pool2 = TimeDistributed(nn.MaxPool2d(kernel_size=2, stride=2))

        self.bottleneck = SeqConvLSTM(base_filters * 2, base_filters * 4)

        self.up2 = TimeDistributed(
            nn.ConvTranspose2d(base_filters * 4, base_filters * 2, kernel_size=2, stride=2)
        )
        self.skip_gate2 = AttentionGate5D(
            skip_channels=base_filters * 2,
            gate_channels=base_filters * 2,
            inter_channels=base_filters,
        )
        self.dec2 = SeqConvLSTM(base_filters * 4, base_filters * 2)

        self.up1 = TimeDistributed(
            nn.ConvTranspose2d(base_filters * 2, base_filters, kernel_size=2, stride=2)
        )
        self.skip_gate1 = AttentionGate5D(
            skip_channels=base_filters,
            gate_channels=base_filters,
            inter_channels=max(base_filters // 2, 8),
        )
        self.dec1 = SeqConvLSTM(base_filters * 2, base_filters)

        self.final_conv = TimeDistributed(nn.Conv2d(base_filters, out_channels, kernel_size=1))

    @staticmethod
    def _match_spatial(x, ref):
        if x.shape[-2:] == ref.shape[-2:]:
            return x
        b, t, c, _, _ = x.shape
        x_2d = x.reshape(b * t, c, x.size(-2), x.size(-1))
        x_2d = F.interpolate(x_2d, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        return x_2d.reshape(b, t, c, ref.size(-2), ref.size(-1))

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        bot = self.bottleneck(p2)

        u2 = self._match_spatial(self.up2(bot), e2)
        e2_gated = self.skip_gate2(e2, u2)
        d2 = self.dec2(torch.cat([u2, e2_gated], dim=2))

        u1 = self._match_spatial(self.up1(d2), e1)
        e1_gated = self.skip_gate1(e1, u1)
        d1 = self.dec1(torch.cat([u1, e1_gated], dim=2))

        return self.final_conv(d1)


class DMSP_UConv_Backcaster_SkipGate(nn.Module):
    def __init__(self, in_channels=1, out_steps=8, base_filters=32):
        super().__init__()
        self.u_convlstm = UConvLSTM_SkipGate(
            in_channels=in_channels,
            out_channels=out_steps,
            base_filters=base_filters,
        )
        self.activation = nn.Sigmoid()

    def forward(self, x):
        out_seq = self.u_convlstm(x)
        last_out = out_seq[:, -1]
        return self.activation(last_out.unsqueeze(2))


# ==========================================
# 5. MS-SSIM + spatiotemporal gradient loss
# ==========================================
def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [math.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2)) for x in range(window_size)]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    window_1d = gaussian(window_size, 1.5).unsqueeze(1)
    window_2d = window_1d.mm(window_1d.t()).float().unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channel, 1, window_size, window_size).contiguous()


def ssim_core(img1, img2, window, window_size, channel):
    padding = window_size // 2
    mu1 = F.conv2d(img1, window, padding=padding, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padding, groups=channel)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=padding, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padding, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padding, groups=channel) - mu1_mu2

    c1, c2 = 0.01**2, 0.03**2
    cs_map = (2 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    ssim_map = ((2 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)) * cs_map
    return ssim_map.mean(), cs_map.mean()


class MS_SSIM_Loss(nn.Module):
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size
        self.channel = 1
        self.register_buffer("window", create_window(window_size, self.channel))
        self.register_buffer(
            "weights",
            torch.FloatTensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333]),
        )

    def forward(self, img1, img2):
        b, t, c, h, w = img1.size()
        img1 = torch.clamp(img1.reshape(b * t, c, h, w), 0.0, 1.0)
        img2 = torch.clamp(img2.reshape(b * t, c, h, w), 0.0, 1.0)

        if c != self.channel or self.window.device != img1.device or self.window.dtype != img1.dtype:
            self.window = create_window(self.window_size, c).to(device=img1.device, dtype=img1.dtype)
            self.channel = c

        mcs = []
        for i in range(self.weights.size(0)):
            ssim_val, cs_val = ssim_core(img1, img2, self.window, self.window_size, self.channel)
            if i < self.weights.size(0) - 1:
                mcs.append(cs_val)
                img1 = F.avg_pool2d(img1, kernel_size=2, stride=2)
                img2 = F.avg_pool2d(img2, kernel_size=2, stride=2)
            else:
                mcs.append(ssim_val)

        mcs = torch.clamp(torch.stack(mcs), min=1e-6, max=1.0)
        weights = self.weights.to(device=img1.device, dtype=img1.dtype)
        return 1.0 - torch.prod(mcs**weights)


class SpatiotemporalGradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.L1Loss()

    def forward(self, pred, target):
        pred_dx = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
        target_dx = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
        loss_dx = self.criterion(pred_dx, target_dx)

        pred_dy = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
        target_dy = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
        loss_dy = self.criterion(pred_dy, target_dy)

        pred_dt = pred[:, 1:, :, :, :] - pred[:, :-1, :, :, :]
        target_dt = target[:, 1:, :, :, :] - target[:, :-1, :, :, :]
        loss_dt = self.criterion(pred_dt, target_dt)

        return loss_dx + loss_dy + loss_dt


class MS_SSIM_L1_Loss(nn.Module):
    def __init__(self, alpha=0.84, weight_grad=0.5):
        super().__init__()
        self.ms_ssim = MS_SSIM_Loss()
        self.l1 = nn.L1Loss()
        self.grad_loss = SpatiotemporalGradientLoss()
        self.alpha = alpha
        self.weight_grad = weight_grad

    def forward(self, pred, target):
        loss_l1 = self.l1(pred, target)
        loss_ms_ssim = self.ms_ssim(pred, target)
        loss_grad = self.grad_loss(pred, target)
        total_loss = (self.alpha * loss_ms_ssim) + ((1.0 - self.alpha) * loss_l1) + (
            self.weight_grad * loss_grad
        )
        return total_loss, loss_l1, loss_ms_ssim, loss_grad


# ==========================================
# 6. Dataset and helper functions
# ==========================================
class DMSPDataset(IterableDataset):
    def __init__(self, tfrecord_files):
        super().__init__()
        self.tfrecord_files = list(tfrecord_files)
        self.description = {year: "int" for year in ALL_YEARS}

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            files = self.tfrecord_files
        else:
            files = self.tfrecord_files[worker_info.id :: worker_info.num_workers]

        for tfrecord_path in files:
            dataset = TFRecordDataset(tfrecord_path, None, self.description, compression_type="gzip")
            for features in dataset:
                all_bands = [
                    np.array(features[year]).reshape(PATCH_SIZE, PATCH_SIZE) for year in ALL_YEARS
                ]
                all_data = np.stack(all_bands, axis=0)

                target = all_data[0:8]
                inputs = all_data[8:21]

                inputs = inputs[::-1].copy()
                target = target[::-1].copy()

                x_tensor = torch.tensor(inputs, dtype=torch.float32) / GLOBAL_MAX
                y_tensor = torch.tensor(target, dtype=torch.float32) / GLOBAL_MAX

                yield x_tensor.unsqueeze(1), y_tensor.unsqueeze(1)


def inverse_transform(tensor):
    return np.clip(tensor.detach().cpu().numpy() * GLOBAL_MAX, 0.0, GLOBAL_MAX)


def safe_r2_score(y_true, y_pred):
    try:
        value = r2_score(y_true, y_pred)
        return float(value) if np.isfinite(value) else 0.0
    except ValueError:
        return 0.0


def parse_args():
    parser = argparse.ArgumentParser(description=f"Train or resume {VARIANT_NAME}.")
    parser.add_argument(
        "--resume",
        default=RESUME_CHECKPOINT,
        help="Path to a pretrained state_dict or a full training checkpoint.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Final epoch number to train to. If resuming from epoch 50 and --epochs 100, trains 51-100.",
    )
    parser.add_argument(
        "--no-resume-optimizer",
        action="store_true",
        help="Load model weights only and reinitialize the optimizer.",
    )
    return parser.parse_args()


def load_training_state(model, optimizer, scheduler, checkpoint_path, device, resume_optimizer=True):
    if not checkpoint_path:
        return 1, float("inf"), None, False, False

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    start_epoch = 1
    best_loss = float("inf")
    history = None
    loaded_optimizer = False
    loaded_scheduler = False

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        if resume_optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            loaded_optimizer = True
            if scheduler is not None and "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                loaded_scheduler = True
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_loss = float(checkpoint.get("best_loss", best_loss))
        history = checkpoint.get("history")
    else:
        model.load_state_dict(checkpoint)

    return start_epoch, best_loss, history, loaded_optimizer, loaded_scheduler


def write_metrics_log(metrics_log_path, history, append):
    mode = "a" if append else "w"
    with open(metrics_log_path, mode, encoding="utf-8") as f:
        if not append:
            f.write("epoch,train_loss,val_loss,val_mae,val_rmse,val_r2,val_ssim,lr,is_best\n")
        lr_history = history.get("lr", [float("nan")] * len(history["epoch"]))
        for i, epoch in enumerate(history["epoch"]):
            f.write(
                f"{epoch},{history['train_loss'][i]:.6f},{history['val_loss'][i]:.6f},"
                f"{history['val_mae'][i]:.6f},{history['val_rmse'][i]:.6f},"
                f"{history['val_r2'][i]:.6f},{history['val_ssim'][i]:.6f},"
                f"{lr_history[i]:.8f},0\n"
            )


def plot_metrics_history(history):
    epochs = history["epoch"]
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))

    axs[0, 0].plot(epochs, history["train_loss"], label="Train Total Loss", marker="o")
    axs[0, 0].plot(epochs, history["val_loss"], label="Val Total Loss", marker="s")
    axs[0, 0].set_title(f"Training & Validation Loss ({VARIANT_NAME})")
    axs[0, 0].legend()
    axs[0, 0].grid()

    axs[0, 1].plot(epochs, history["val_mae"], label="Val MAE (DN)", marker="o")
    axs[0, 1].plot(epochs, history["val_rmse"], label="Val RMSE (DN)", marker="s")
    axs[0, 1].set_title("Absolute & Squared Errors")
    axs[0, 1].legend()
    axs[0, 1].grid()

    axs[1, 0].plot(epochs, history["val_r2"], label="Val R2", color="green", marker="^")
    axs[1, 0].set_title("R-squared")
    axs[1, 0].legend()
    axs[1, 0].grid()

    axs[1, 1].plot(epochs, history["val_ssim"], label="Val SSIM", color="purple", marker="v")
    axs[1, 1].set_title("Structural Similarity Index")
    axs[1, 1].legend()
    axs[1, 1].grid()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "metrics", "metrics_history.png"), dpi=150)
    plt.close()


def save_visualizations(x_inv, y_true_inv, y_pred_inv, epoch, current_saved):
    batch_size = x_inv.shape[0]
    for i in range(batch_size):
        if current_saved >= 10:
            break

        fig, axs = plt.subplots(3, 13, figsize=(26, 7))
        fig.suptitle(f"U-ConvLSTM Backcasting - {VARIANT_NAME} - Epoch {epoch}", fontsize=18)

        im = None
        for j in range(13):
            im = axs[0, j].imshow(x_inv[i, j, 0], cmap="magma", vmin=0, vmax=GLOBAL_MAX)
            axs[0, j].set_title(f"In: {INPUT_YEARS_DESC[j]}", fontsize=10)
            axs[0, j].axis("off")

        for j in range(13):
            if j < 8:
                axs[1, j].imshow(y_true_inv[i, j, 0], cmap="magma", vmin=0, vmax=GLOBAL_MAX)
                axs[1, j].set_title(f"True: {TARGET_YEARS_DESC[j]}", fontsize=10)
            axs[1, j].axis("off")

            if j < 8:
                axs[2, j].imshow(y_pred_inv[i, j, 0], cmap="magma", vmin=0, vmax=GLOBAL_MAX)
                axs[2, j].set_title(f"Pred: {TARGET_YEARS_DESC[j]}", fontsize=10)
            axs[2, j].axis("off")

        plt.tight_layout()
        fig.subplots_adjust(right=0.95, top=0.9)
        cbar_ax = fig.add_axes([0.96, 0.15, 0.01, 0.7])
        fig.colorbar(im, cax=cbar_ax, label="DMSP DN / Radiance")
        plt.savefig(
            os.path.join(OUTPUT_DIR, "visualizations", f"epoch_{epoch}_sample_{current_saved + 1}.png"),
            dpi=150,
        )
        plt.close(fig)
        current_saved += 1

    return current_saved


# ==========================================
# 7. Training
# ==========================================
def train():
    args = parse_args()
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Variant: {VARIANT_NAME} | Device: {device} | "
        f"Input: {INPUT_YEARS_DESC[0]}-{INPUT_YEARS_DESC[-1]} | "
        f"Target: {TARGET_YEARS_DESC[0]}-{TARGET_YEARS_DESC[-1]}"
    )

    tfrecord_files = glob.glob(os.path.join(TFRECORD_DIR, "*.tfrecord.gz"))
    if not tfrecord_files:
        print(f"No TFRecord files found in: {TFRECORD_DIR}")
        return

    random.seed(SEED)
    random.shuffle(tfrecord_files)
    split_idx = int(len(tfrecord_files) * (1 - VAL_SPLIT))
    train_files = tfrecord_files[:split_idx]
    val_files = tfrecord_files[split_idx:] or train_files

    print(f"Train TFRecords: {len(train_files)} | Val TFRecords: {len(val_files)}")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        DMSPDataset(train_files),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        DMSPDataset(val_files),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    model = DMSP_UConv_Backcaster_SkipGate(
        in_channels=1,
        out_steps=8,
        base_filters=BASE_FILTERS,
    ).to(device)
    criterion = MS_SSIM_L1_Loss(alpha=0.84, weight_grad=0.5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=COSINE_T_0,
        T_mult=COSINE_T_MULT,
        eta_min=ETA_MIN,
    )

    best_loss = float("inf")
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_mae": [],
        "val_rmse": [],
        "val_r2": [],
        "val_ssim": [],
        "lr": [],
    }
    start_epoch, loaded_best_loss, loaded_history, loaded_optimizer, loaded_scheduler = load_training_state(
        model,
        optimizer,
        scheduler,
        args.resume,
        device,
        resume_optimizer=(RESUME_OPTIMIZER and not args.no_resume_optimizer),
    )
    if args.resume:
        best_loss = loaded_best_loss
        if isinstance(loaded_history, dict):
            history = loaded_history
            history.setdefault("lr", [float("nan")] * len(history.get("epoch", [])))
        if not loaded_scheduler:
            scheduler.step(start_epoch - 1)
        tqdm.write(
            f"Resumed from {args.resume} | start epoch {start_epoch} | "
            f"optimizer {'loaded' if loaded_optimizer else 'new'} | "
            f"scheduler {'loaded' if loaded_scheduler else 'reset'}"
        )

    metrics_log_path = os.path.join(OUTPUT_DIR, "metrics", "metrics_log.txt")
    write_metrics_log(metrics_log_path, history, append=False)

    if start_epoch > args.epochs:
        tqdm.write(f"Checkpoint already reached epoch {start_epoch - 1}; target epochs={args.epochs}.")
        return

    for epoch in range(start_epoch, args.epochs + 1):
        scheduler.step(epoch - 1)
        current_lr = optimizer.param_groups[0]["lr"]
        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        train_bar = tqdm(
            train_loader,
            desc=f"Train {epoch}/{args.epochs}",
            leave=False,
            dynamic_ncols=True,
        )

        for batch_x, batch_y in train_bar:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss, loss_l1, loss_ms_ssim, loss_grad = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1
            train_bar.set_postfix(
                {
                    "Tot": f"{loss.item():.4f}",
                    "L1": f"{loss_l1.item():.4f}",
                    "SSIM": f"{loss_ms_ssim.item():.4f}",
                    "Grad": f"{loss_grad.item():.4f}",
                    "LR": f"{current_lr:.2e}",
                }
            )

        avg_train_loss = train_loss_sum / train_batches if train_batches > 0 else 0.0
        epoch_lr = current_lr
        scheduler.step(epoch)
        current_lr = optimizer.param_groups[0]["lr"]

        if epoch % EVAL_FREQ == 0 or epoch == 1:
            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            total_mae = 0.0
            total_mse = 0.0
            total_r2 = 0.0
            ssim_list = []
            saved_vis_count = 0

            val_bar = tqdm(
                val_loader,
                desc=f"Valid {epoch}/{args.epochs}",
                leave=False,
                dynamic_ncols=True,
            )
            with torch.no_grad():
                for batch_x, batch_y in val_bar:
                    batch_x = batch_x.to(device, non_blocking=True)
                    batch_y = batch_y.to(device, non_blocking=True)

                    outputs = model(batch_x)
                    loss, _, _, _ = criterion(outputs, batch_y)
                    val_loss_sum += loss.item()
                    val_batches += 1

                    y_true_inv = inverse_transform(batch_y)
                    y_pred_inv = inverse_transform(outputs)

                    y_t_flat = y_true_inv.flatten()
                    y_p_flat = y_pred_inv.flatten()
                    total_mae += mean_absolute_error(y_t_flat, y_p_flat)
                    total_mse += mean_squared_error(y_t_flat, y_p_flat)
                    total_r2 += safe_r2_score(y_t_flat, y_p_flat)

                    for b in range(y_true_inv.shape[0]):
                        for t in range(y_true_inv.shape[1]):
                            ssim_list.append(
                                ssim(
                                    y_true_inv[b, t, 0],
                                    y_pred_inv[b, t, 0],
                                    data_range=GLOBAL_MAX,
                                )
                            )

                    if (epoch % VIS_FREQ == 0) and saved_vis_count < 10:
                        x_inv = inverse_transform(batch_x)
                        saved_vis_count = save_visualizations(
                            x_inv,
                            y_true_inv,
                            y_pred_inv,
                            epoch,
                            saved_vis_count,
                        )

            if val_batches > 0:
                avg_val_loss = val_loss_sum / val_batches
                val_mae = total_mae / val_batches
                val_rmse = np.sqrt(total_mse / val_batches)
                val_r2 = total_r2 / val_batches
                val_ssim = float(np.mean(ssim_list)) if ssim_list else 0.0
            else:
                avg_val_loss = val_mae = val_rmse = val_r2 = val_ssim = 0.0

            history["epoch"].append(epoch)
            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_mae"].append(val_mae)
            history["val_rmse"].append(val_rmse)
            history["val_r2"].append(val_r2)
            history["val_ssim"].append(val_ssim)
            history.setdefault("lr", []).append(epoch_lr)
            plot_metrics_history(history)

            is_best = avg_val_loss < best_loss
            if is_best:
                best_loss = avg_val_loss
                checkpoint_path = os.path.join(
                    OUTPUT_DIR,
                    "checkpoints",
                    "best_skip_gate_only_model.pth",
                )
                torch.save(model.state_dict(), checkpoint_path)

            last_checkpoint_path = os.path.join(
                OUTPUT_DIR,
                "checkpoints",
                "last_skip_gate_only_checkpoint.pth",
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_loss": best_loss,
                    "history": history,
                    "variant_name": VARIANT_NAME,
                    "base_filters": BASE_FILTERS,
                    "learning_rate": LEARNING_RATE,
                    "epoch_lr": epoch_lr,
                    "next_epoch_lr": current_lr,
                    "eta_min": ETA_MIN,
                    "cosine_t_0": COSINE_T_0,
                    "cosine_t_mult": COSINE_T_MULT,
                },
                last_checkpoint_path,
            )

            tqdm.write(
                f"Eval {epoch}/{args.epochs} | train {avg_train_loss:.4f} | "
                f"val {avg_val_loss:.4f} | MAE {val_mae:.2f} | "
                f"RMSE {val_rmse:.2f} | R2 {val_r2:.4f} | "
                f"SSIM {val_ssim:.4f} | lr {epoch_lr:.2e}"
                + (" | best saved" if is_best else "")
            )
            with open(metrics_log_path, "a", encoding="utf-8") as f:
                f.write(
                    f"{epoch},{avg_train_loss:.6f},{avg_val_loss:.6f},"
                    f"{val_mae:.6f},{val_rmse:.6f},{val_r2:.6f},"
                    f"{val_ssim:.6f},{epoch_lr:.8f},{int(is_best)}\n"
                )


if __name__ == "__main__":
    train()
