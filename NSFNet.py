import os
import numpy as np
import glob
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.cuda.amp import autocast, GradScaler
try:
    from pytorch_msssim import MS_SSIM as PyTorchMSSSIM
except ImportError as exc:
    raise ImportError(
        "Missing dependency 'pytorch-msssim'. Install it with: pip install pytorch-msssim"
    ) from exc
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')
import pandas as pd
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
import json
import gc
import pickle



class TrainingConfig:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.random_seed = 44
        self.offline_dir = os.environ.get("GLEND_TENSORS", "./offline_tensors2013/")
        self.input_shape = (512, 512)
        self.target_shape = (256, 256)

        self.epochs = 100
        self.batch_size = 4
        self.learning_rate = 0.0001
        self.min_lr = 1e-6
        self.weight_decay = 1e-4
        self.train_split = 0.8
        self.val_split = 0.2
        self.use_amp = False

        self.clip_value = 63.0
        self.log_transform = False
        self.zero_ratio = 0.3


        # The default directional penalty gives equal weight to both signs.
        self.zero_weight = 0.01
        self.nonzero_weight = 0.99
        self.underestimation_penalty = 1

        self.threshold = 1 / 63.0

        # Keep continuous intensity regression dominant.  At initialization the
        # raw BCE and SSIM terms are much larger than the regression term, so
        # they are retained only as auxiliary constraints.
        self.binary_loss_weight = 0.2
        # SSIM is introduced only after the pixelwise regressor has stabilized.
        self.ssim_weight = 0.02
        self.ssim_warmup_epochs = 10
        # Keep full 256 x 256 resolution for five-scale MS-SSIM.
        self.ssim_downsample_factor = 1
        self.max_grad_norm = 1.0

        self.result_dir = os.environ.get("GLEND_NSF_OUTPUT", "./outputs/nsfnet")
        self.log_interval = 5
        self.save_interval = 10

        self.resume_checkpoint = os.environ.get("GLEND_NSF_RESUME") or False

        self.stratified_bins = {
            '0-10': (0, 10), '10-20': (10, 20), '20-30': (20, 30),
            '30-40': (30, 40), '40-50': (40, 50), '50-60': (50, 60), '60-63': (60, 63.1)
        }

        self.input_features = [
            'VIIRS_mean', 'VIIRS_min', 'VIIRS_max', 'VIIRS_median', 'VIIRS_transformed',
            'VIIRS_mean_contrast', 'VIIRS_mean_asm', 'VIIRS_mean_corr', 'VIIRS_gradient',
            'NDVI_mean', 'NDVI_min', 'NDVI_max', 'NDVI_std', 'slope', 'aspect', 'elevation',
            'LST_mean', 'LST_std',
            'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7'
        ]
        self.create_output_dirs()

    def create_output_dirs(self):
        for d in ['metrics', 'models', 'visualizations', 'logs']:
            os.makedirs(os.path.join(self.result_dir, d), exist_ok=True)

    def save_config(self):
        config_dict = {k: str(v) if isinstance(v, torch.device) else v for k, v in self.__dict__.items() if
                       not k.startswith('_') and not callable(v)}
        with open(os.path.join(self.result_dir, 'config.json'), 'w') as f:
            json.dump(config_dict, f, indent=4)



class NightlightDataTransform:
    STATS_VERSION = 2

    def __init__(self, clip_value=None, log_transform=True):
        self.stats_version = self.STATS_VERSION
        self.clip_value = clip_value
        self.log_transform = log_transform
        self.dmsp_min = None
        self.dmsp_max = None
        self.feature_stats = {}

    def fit(self, dataset, feature_names=None, device='cpu'):
        feature_mins = {name: float('inf') for name in feature_names}
        feature_maxs = {name: float('-inf') for name in feature_names}
        dmsp_min, dmsp_max = float('inf'), float('-inf')

        loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=8)
        for x, y in tqdm(loader, desc="Calculating norm stats"):
            y_data = y.flatten()
            if self.clip_value is not None: y_data = torch.clamp(y_data, 0, self.clip_value)
            if self.log_transform: y_data = torch.log1p(y_data)
            dmsp_min, dmsp_max = min(dmsp_min, y_data.min().item()), max(dmsp_max, y_data.max().item())

            for i, name in enumerate(feature_names):
                feature_data = x[:, i, :, :].flatten()
                # clip_value belongs to the DMSP/nightlight target, not to
                # auxiliary inputs such as elevation, aspect, or LST.
                if self.log_transform: feature_data = torch.log1p(feature_data)
                feature_mins[name] = min(feature_mins[name], feature_data.min().item())
                feature_maxs[name] = max(feature_maxs[name], feature_data.max().item())

        self.dmsp_min, self.dmsp_max = dmsp_min, dmsp_max
        self.feature_stats = {name: {'min': feature_mins[name], 'max': feature_maxs[name]} for name in feature_names}
        return self

    def save_normalizer(self, save_path):
        with open(save_path, 'wb') as f: pickle.dump(self.__dict__, f)

    def transform_feature(self, data, feature_name=None):
        if isinstance(data, torch.Tensor): data = data.cpu().numpy()
        if self.log_transform: data = np.log1p(data)
        if feature_name and feature_name in self.feature_stats:
            f_min, f_max = self.feature_stats[feature_name]['min'], self.feature_stats[feature_name]['max']
            if f_min != f_max: return (data - f_min) / (f_max - f_min)
        return data * 0

    def transform_features(self, features_data, feature_names):
        transformed = [self.transform_feature(features_data[i], name) for i, name in enumerate(feature_names)]
        return torch.tensor(np.array(transformed)) if isinstance(features_data, torch.Tensor) else np.array(transformed)

    def transform_dmsp(self, dmsp_data):
        if isinstance(dmsp_data, torch.Tensor): dmsp_data = dmsp_data.cpu().numpy()
        if self.clip_value is not None: dmsp_data = np.clip(dmsp_data, 0, self.clip_value)
        if self.log_transform: dmsp_data = np.log1p(dmsp_data)
        if self.dmsp_min != self.dmsp_max: return (dmsp_data - self.dmsp_min) / (self.dmsp_max - self.dmsp_min)
        return dmsp_data * 0

    def inverse_transform_dmsp(self, normalized_dmsp):
        if isinstance(normalized_dmsp, torch.Tensor): normalized_dmsp = normalized_dmsp.cpu().numpy()
        denormalized = normalized_dmsp * (self.dmsp_max - self.dmsp_min) + self.dmsp_min
        if self.log_transform: denormalized = np.expm1(denormalized)
        return denormalized



class DataTransformer:
    def __init__(self, normalizer, input_features):
        self.normalizer = normalizer
        self.input_features = input_features

    def __call__(self, x, y):
        x_transformed = self.normalizer.transform_features(x, self.input_features)
        y_transformed = self.normalizer.transform_dmsp(y)
        return x_transformed, y_transformed



class OfflineTensorDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        super().__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.file_list = sorted(glob.glob(os.path.join(data_dir, "*.pt")))
        if not self.file_list:
            raise ValueError(f"No .pt files found in {data_dir}. Please run offline preprocessing first.")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        try:
            data = torch.load(self.file_list[idx], weights_only=True)
        except TypeError:
            data = torch.load(self.file_list[idx])

        x, y = data['x'], data['y']
        if self.transform is not None:
            x, y = self.transform(x, y)
        return x, y


class BalancedSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, zero_ratio=0.3):
        super().__init__()
        self.zero_ratio = zero_ratio
        self.zero_indices, self.nonzero_indices = [], []

        for idx in tqdm(range(len(dataset)), desc="Sampler Init: Identifying targets"):
            _, y = dataset[idx]
            if torch.mean(torch.tensor(y)).item() < 0.01:
                self.zero_indices.append(idx)
            else:
                self.nonzero_indices.append(idx)

    def __iter__(self):
        total = len(self.nonzero_indices) + len(self.zero_indices)
        n_zero = min(int(total * self.zero_ratio), len(self.zero_indices))
        n_nonzero = min(total - n_zero, len(self.nonzero_indices))

        c_zero = np.random.choice(self.zero_indices, size=n_zero, replace=(n_zero > len(self.zero_indices)))
        c_nonzero = np.random.choice(self.nonzero_indices, size=n_nonzero,
                                     replace=(n_nonzero > len(self.nonzero_indices)))
        combined = np.concatenate([c_zero, c_nonzero]).astype(int)
        np.random.shuffle(combined)
        return iter(combined.tolist())

    def __len__(self):
        return len(self.nonzero_indices) + len(self.zero_indices)



class MetricsCalculator:
    @staticmethod
    def calculate_all_metrics(y_true, y_pred):
        y_true_f, y_pred_f = y_true.flatten(), y_pred.flatten()
        ssim_val = np.mean(
            [ssim(np.clip(y_true[i].squeeze(), 0, 63), np.clip(y_pred[i].squeeze(), 0, 63), data_range=63.0) for i in
             range(len(y_true))])
        return {
            'R2': r2_score(y_true_f, y_pred_f),
            'RMSE': np.sqrt(mean_squared_error(y_true_f, y_pred_f)),
            'MAE': mean_absolute_error(y_true_f, y_pred_f),
            'SSIM': ssim_val
        }

    @staticmethod
    def calculate_stratified_metrics(y_true, y_pred, bins):
        results = {}
        y_t, y_p = y_true.flatten(), y_pred.flatten()
        for name, (low, high) in bins.items():
            mask = (y_t >= low) & (y_t < high)
            tm, pm = y_t[mask], y_p[mask]
            count = len(tm)
            rmse = np.sqrt(mean_squared_error(tm, pm)) if count > 0 else np.nan
            mae = mean_absolute_error(tm, pm) if count > 0 else np.nan
            r2 = r2_score(tm, pm) if count > 1 and np.var(tm) > 1e-8 else np.nan
            results[name] = {'Count': count, 'RMSE': rmse, 'MAE': mae, 'R2': r2}
        return results


class TrainingMonitor:
    def __init__(self, config):
        self.config = config
        self.train_metrics = {'R2': [], 'RMSE': [], 'MAE': [], 'SSIM': [], 'Loss': []}
        self.val_metrics = {'R2': [], 'RMSE': [], 'MAE': [], 'SSIM': [], 'Loss': []}
        self.epochs = []
        self.val_stratified_history = []

    def update_metrics(self, epoch, train_loss, val_loss, train_pred, train_true, val_pred, val_true):
        self.epochs.append(epoch)
        t_m = MetricsCalculator.calculate_all_metrics(train_true, train_pred)
        v_m = MetricsCalculator.calculate_all_metrics(val_true, val_pred)
        t_m['Loss'], v_m['Loss'] = train_loss, val_loss
        for k in self.train_metrics:
            self.train_metrics[k].append(t_m[k])
            self.val_metrics[k].append(v_m[k])

        val_strat = MetricsCalculator.calculate_stratified_metrics(val_true, val_pred, self.config.stratified_bins)
        record = {'Epoch': epoch}
        for k, v in val_strat.items():
            record.update({f'{k}_Count': v['Count'], f'{k}_RMSE': v['RMSE'], f'{k}_MAE': v['MAE'], f'{k}_R2': v['R2']})
        self.val_stratified_history.append(record)
        self.current_val_stratified = val_strat

    def save_metrics_csv(self):
        df_combined = pd.concat([
            pd.DataFrame(self.train_metrics).assign(Epoch=self.epochs, Type='Train'),
            pd.DataFrame(self.val_metrics).assign(Epoch=self.epochs, Type='Validation')
        ], ignore_index=True)
        df_combined.to_csv(os.path.join(self.config.result_dir, 'metrics', 'training_metrics.csv'), index=False)
        pd.DataFrame(self.val_stratified_history).to_csv(
            os.path.join(self.config.result_dir, 'metrics', 'stratified_metrics.csv'), index=False)

    def print_metrics(self, epoch):
        print(
            f"\n=== Epoch {epoch} ===\nTrain Loss: {self.train_metrics['Loss'][-1]:.4f} | Val Loss: {self.val_metrics['Loss'][-1]:.4f}")


def visualize_final_results(predictions, targets, config):
    print("Generating visualizations...")
    os.makedirs(os.path.join(config.result_dir, 'visualizations'), exist_ok=True)
    num_samples = min(5, len(predictions))
    if num_samples == 0: return

    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
    if num_samples == 1: axes = np.expand_dims(axes, 0)

    for i in range(num_samples):
        pred, target = predictions[i].squeeze(), targets[i].squeeze()
        error = np.abs(pred - target)
        axes[i, 0].imshow(target, cmap='viridis')
        axes[i, 0].set_title(f'Sample {i} - Target')
        axes[i, 1].imshow(pred, cmap='viridis')
        axes[i, 1].set_title(f'Sample {i} - Prediction')
        axes[i, 2].imshow(error, cmap='hot')
        axes[i, 2].set_title(f'Sample {i} - Absolute Error')

    plt.tight_layout()
    plt.savefig(os.path.join(config.result_dir, 'visualizations', 'final_predictions.png'))
    plt.close()



class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=8, value_downsample_rate=4):
        super(SpatialSelfAttention, self).__init__()
        self.in_channels = in_channels
        self.inter_channels = max(1, in_channels // reduction_ratio)

        self.query_conv = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        self.downsample = nn.MaxPool2d(
            kernel_size=value_downsample_rate) if value_downsample_rate > 1 else nn.Identity()
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch, channels, height, width = x.size()
        proj_query = self.query_conv(x).view(batch, self.inter_channels, -1).permute(0, 2, 1)
        x_down = self.downsample(x)
        proj_key = self.key_conv(x_down).view(batch, self.inter_channels, -1)
        proj_value = self.value_conv(x_down).view(batch, channels, -1)

        energy = torch.bmm(proj_query, proj_key) / math.sqrt(self.inter_channels)
        attention = F.softmax(energy, dim=-1)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch, channels, height, width)
        return x + self.gamma * out


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class UNetConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UNetConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x): return self.conv(x)


class SmoothUpSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SmoothUpSample, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode='replicate')

    def forward(self, x):
        return self.conv(self.up(x))


class UNetNightlightNet(nn.Module):
    def __init__(self, config):
        super(UNetNightlightNet, self).__init__()
        in_channels = len(config.input_features)

        self.enc1 = UNetConvBlock(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = UNetConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = UNetConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = UNetConvBlock(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = UNetConvBlock(512, 1024)

        self.skip_attn4 = SpatialSelfAttention(512, reduction_ratio=8, value_downsample_rate=2)
        self.skip_attn3 = SpatialSelfAttention(256, reduction_ratio=8, value_downsample_rate=2)

        self.ag2 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.ag1 = AttentionGate(F_g=64, F_l=64, F_int=32)

        self.up4 = SmoothUpSample(1024, 512)
        self.dec4 = UNetConvBlock(1024, 512)

        self.up3 = SmoothUpSample(512, 256)
        self.dec3 = UNetConvBlock(512, 256)

        self.up2 = SmoothUpSample(256, 128)
        self.dec2 = UNetConvBlock(256, 128)

        self.up1 = SmoothUpSample(128, 64)
        self.dec1 = UNetConvBlock(128, 64)

        self.binary_path = nn.Sequential(
            nn.Conv2d(64, 32, 3, stride=2, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1)
        )
        self.regression_path = nn.Sequential(
            nn.Conv2d(64, 64, 3, stride=2, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 3, padding=1, padding_mode='replicate'),
            nn.Sigmoid()
        )
        self.edge_attention = nn.Sequential(
            nn.Conv2d(64, 32, 3, stride=2, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        e4 = self.enc4(p3)
        p4 = self.pool4(e4)
        b = self.bottleneck(p4)

        up4_feat = self.up4(b)
        d4 = self.dec4(torch.cat((up4_feat, self.skip_attn4(e4)), dim=1))

        up3_feat = self.up3(d4)
        d3 = self.dec3(torch.cat((up3_feat, self.skip_attn3(e3)), dim=1))

        up2_feat = self.up2(d3)
        e2_gated = self.ag2(g=up2_feat, x=e2)
        d2 = self.dec2(torch.cat((up2_feat, e2_gated), dim=1))

        up1_feat = self.up1(d2)
        e1_gated = self.ag1(g=up1_feat, x=e1)
        d1 = self.dec1(torch.cat((up1_feat, e1_gated), dim=1))

        binary_logits = self.binary_path(d1)
        binary_mask = torch.sigmoid(binary_logits)

        intensity = self.regression_path(d1) * (1.0 + 0.5 * self.edge_attention(d1))
        output = torch.clamp(binary_mask * intensity, 0.0, 1.0)

        return output, binary_logits



class ZeroAwareLoss(nn.Module):
    def __init__(self, config):
        super(ZeroAwareLoss, self).__init__()
        self.z_w, self.nz_w, self.pen, self.th = config.zero_weight, config.nonzero_weight, config.underestimation_penalty, config.threshold

    def forward(self, pred, target):
        z_mask, nz_mask = (target <= self.th), (target > self.th)
        z_loss = torch.pow(pred[z_mask] + 1e-8, 1.5).mean() if torch.any(z_mask) else torch.tensor(0.0,device=pred.device)
        if torch.any(nz_mask):
            err = target[nz_mask] - pred[nz_mask]
            asym = (self.pen * F.relu(err) + F.relu(-err)).mean()
            w = torch.pow(target[nz_mask], 0.5)
            w_loss = ((w / (w.mean() + 1e-8)) * torch.pow(err, 2)).mean()
            nz_loss = 0.2 * asym + 0.8 * w_loss
        else:
            nz_loss = torch.tensor(0.0, device=pred.device)
        return self.z_w * z_loss + self.nz_w * nz_loss


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, channel=1, downsample_factor=1):
        super(SSIMLoss, self).__init__()
        if downsample_factor < 1:
            raise ValueError("downsample_factor must be at least 1")
        self.downsample_factor = downsample_factor
        self.metric = PyTorchMSSSIM(
            data_range=1.0,
            size_average=True,
            channel=channel,
            win_size=window_size,
            # Standard five-scale MS-SSIM weights for the 256 x 256 input.
            weights=[0.0448, 0.2856, 0.3001, 0.2363, 0.1333],
        )

    def forward(self, img1, img2):
        # pytorch-msssim expects a common [0, 1] data range.
        img1 = torch.clamp(img1, 0.0, 1.0)
        img2 = torch.clamp(img2, 0.0, 1.0)
        if self.downsample_factor > 1:
            img1 = F.avg_pool2d(img1, self.downsample_factor, self.downsample_factor)
            img2 = F.avg_pool2d(img2, self.downsample_factor, self.downsample_factor)
        similarity = self.metric(img1, img2)
        return 1.0 - similarity


def calculate_loss_components(outs, bin_logits, targets, ssim_weight, config, criterion, binary_criterion, ssim_criterion):
    """Evaluate all losses in FP32, independently of the model AMP setting."""
    outputs_fp32 = outs.float()
    logits_fp32 = bin_logits.float()
    targets_fp32 = targets.float()
    binary_targets = (targets_fp32 > config.threshold).float()

    regression_loss = criterion(outputs_fp32, targets_fp32)
    binary_loss = binary_criterion(logits_fp32, binary_targets)
    ssim_loss = ssim_criterion(outputs_fp32, targets_fp32) if ssim_weight > 0 else None
    total_loss = regression_loss + config.binary_loss_weight * binary_loss
    if ssim_loss is not None:
        total_loss = total_loss + ssim_weight * ssim_loss
    return total_loss, regression_loss, binary_loss, ssim_loss



def train_dual_path_model_robust(config):
    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)
    config.save_config()

    raw_dataset = OfflineTensorDataset(config.offline_dir, transform=None)

    normalizer_path = os.path.join(config.result_dir, 'normalizer.pkl')
    normalizer = None
    if config.resume_checkpoint and os.path.exists(normalizer_path):
        print("Loading existing normalizer for resumed training...")
        with open(normalizer_path, 'rb') as f:
            norm_data = pickle.load(f)
        normalizer = NightlightDataTransform(clip_value=config.clip_value, log_transform=config.log_transform)
        normalizer.__dict__.update(norm_data)
        if getattr(normalizer, "stats_version", 0) != NightlightDataTransform.STATS_VERSION:
            print("Existing normalizer uses obsolete feature statistics; recalculating it...")
            normalizer = None
    if normalizer is None:
        print("Fitting normalizer stats from dataset...")
        normalizer = NightlightDataTransform(clip_value=config.clip_value, log_transform=config.log_transform)
        normalizer.fit(raw_dataset, feature_names=config.input_features, device=config.device)
        normalizer.save_normalizer(normalizer_path)

    transformer = DataTransformer(normalizer, config.input_features)
    dataset_transformed = OfflineTensorDataset(config.offline_dir, transform=transformer)

    train_size = int(config.train_split * len(dataset_transformed))
    train_ds, val_ds = random_split(dataset_transformed, [train_size, len(dataset_transformed) - train_size])

    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              sampler=BalancedSampler(train_ds, config.zero_ratio), num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=8, pin_memory=True)

    model = UNetNightlightNet(config).to(config.device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.min_lr)
    scaler = GradScaler(enabled=config.use_amp)

    criterion = ZeroAwareLoss(config)
    binary_criterion = nn.BCEWithLogitsLoss()
    ssim_criterion = SSIMLoss(
        channel=1,
        downsample_factor=config.ssim_downsample_factor,
    ).to(config.device)

    monitor = TrainingMonitor(config)

    start_epoch = 1
    best_val_loss = float('inf')

    if config.resume_checkpoint and os.path.isfile(config.resume_checkpoint):
        print(f"Loading checkpoint from: {config.resume_checkpoint}")
        checkpoint = torch.load(config.resume_checkpoint, map_location=config.device)

        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print(f"Resumed training from epoch {checkpoint['epoch']}")


    for epoch in range(start_epoch, config.epochs + 1):
        active_ssim_weight = config.ssim_weight if epoch > config.ssim_warmup_epochs else 0.0
        if epoch == start_epoch or epoch == config.ssim_warmup_epochs + 1:
            print(
                f"Epoch {epoch}: SSIM weight={active_ssim_weight} "
                f"(warm-up epochs={config.ssim_warmup_epochs})"
            )
        model.train()
        train_loss, train_preds, train_targs = 0, [], []

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{config.epochs} [Train]')
        for batch_index, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(config.device, non_blocking=True), targets.to(config.device, non_blocking=True)
            optimizer.zero_grad()
            with autocast(enabled=config.use_amp):
                outs, bin_logits = model(inputs)

            loss, regression_loss, binary_loss, ssim_loss = calculate_loss_components(
                outs, bin_logits, targets, active_ssim_weight, config, criterion, binary_criterion, ssim_criterion
            )
            if (
                batch_index == 0
                and (epoch == start_epoch or epoch == config.ssim_warmup_epochs + 1)
            ):
                weighted_binary_loss = config.binary_loss_weight * binary_loss
                weighted_ssim_loss = (
                    active_ssim_weight * ssim_loss if ssim_loss is not None else None
                )
                ssim_raw_text = f"{ssim_loss.item():.6g}" if ssim_loss is not None else "disabled"
                ssim_weighted_text = (
                    f"{weighted_ssim_loss.item():.6g}"
                    if weighted_ssim_loss is not None
                    else "disabled"
                )
                print(
                    "Initial loss components: "
                    f"regression={regression_loss.item():.6g}, "
                    f"binary_raw={binary_loss.item():.6g}, "
                    f"binary_weighted={weighted_binary_loss.item():.6g}, "
                    f"ssim_raw={ssim_raw_text}, "
                    f"ssim_weighted={ssim_weighted_text}, "
                    f"total={loss.item():.6g}"
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if config.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(trainable_parameters, config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'LR': f'{current_lr:.2e}'})

            if epoch % config.log_interval == 0:
                train_preds.append(normalizer.inverse_transform_dmsp(outs.detach().cpu().float()))
                train_targs.append(normalizer.inverse_transform_dmsp(targets.detach().cpu().float()))

        model.eval()
        val_loss, val_preds, val_targs = 0, [], []
        with torch.no_grad():
            for batch_index, (inputs, targets) in enumerate(tqdm(val_loader, desc=f'Epoch {epoch} [Val]')):
                inputs, targets = inputs.to(config.device, non_blocking=True), targets.to(config.device,
                                                                                          non_blocking=True)

                with autocast(enabled=config.use_amp):
                    outs, bin_logits = model(inputs)

                loss, _, _, _ = calculate_loss_components(
                    outs, bin_logits, targets, active_ssim_weight, config, criterion, binary_criterion, ssim_criterion
                )

                val_loss += loss.item()
                val_preds.append(normalizer.inverse_transform_dmsp(outs.cpu().float()))
                val_targs.append(normalizer.inverse_transform_dmsp(targets.cpu().float()))

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step()

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(config.result_dir, 'models', 'best_model.pth'))

        if epoch % config.save_interval == 0 or is_best:
            checkpoint_state = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
            }
            torch.save(checkpoint_state, os.path.join(config.result_dir, 'models', 'latest_checkpoint.pth'))
            if epoch % config.save_interval == 0:
                torch.save(checkpoint_state, os.path.join(config.result_dir, 'models', f'checkpoint_epoch_{epoch}.pth'))

        if epoch % config.log_interval == 0:
            monitor.update_metrics(epoch, train_loss / len(train_loader), avg_val_loss,
                                   np.vstack(train_preds) if train_preds else np.vstack(val_preds),
                                   np.vstack(train_targs) if train_targs else np.vstack(val_targs),
                                   np.vstack(val_preds), np.vstack(val_targs))
            monitor.print_metrics(epoch)
            monitor.save_metrics_csv()

    print("Performing final evaluation...")
    model.eval()
    final_predictions, final_targets = [], []
    with torch.no_grad():
        for inputs, targets in tqdm(val_loader, desc='Final evaluation'):
            inputs, targets = inputs.to(config.device), targets.to(config.device)
            with autocast(enabled=config.use_amp):
                outputs, _ = model(inputs)
            final_predictions.append(normalizer.inverse_transform_dmsp(outputs.cpu().float()))
            final_targets.append(normalizer.inverse_transform_dmsp(targets.cpu().float()))

    final_pred_combined, final_true_combined = np.vstack(final_predictions), np.vstack(final_targets)
    final_metrics = MetricsCalculator.calculate_all_metrics(final_true_combined, final_pred_combined)
    final_stratified = MetricsCalculator.calculate_stratified_metrics(final_true_combined, final_pred_combined,
                                                                      config.stratified_bins)

    print("\n=== Final Overall Metrics ===")
    for metric, value in final_metrics.items(): print(f"{metric}: {value:.4f}")

    with open(os.path.join(config.result_dir, 'final_metrics.json'), 'w') as f:
        json.dump({'Overall': final_metrics, 'Stratified': final_stratified}, f, indent=4)

    visualize_final_results(final_pred_combined, final_true_combined, config)
    return model, normalizer, final_metrics


if __name__ == "__main__":
    train_dual_path_model_robust(TrainingConfig())
