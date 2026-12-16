import argparse
import os
import numpy as np
import glob
import torch
import torch.nn.functional as F
from tfrecord.torch.dataset import TFRecordDataset
from tqdm import tqdm



class TrainingConfig:
    def __init__(self):
        self.data_dir = os.environ.get("GLEND_SPATIAL", "./data/spatial/")
        self.input_shape = (512, 512)
        self.target_shape = (256, 256)


        self.offline_dir = os.environ.get("GLEND_TENSORS", "./offline_tensors2013/")

        self.feature_scales = {
            'VIIRS_mean': (1, 'bilinear'), 'VIIRS_min': (1, 'bilinear'),
            'VIIRS_max': (1, 'bilinear'), 'VIIRS_median': (1, 'bilinear'),
            'VIIRS_transformed': (1, 'bilinear'), 'VIIRS_mean_contrast': (1, 'bilinear'),
            'VIIRS_mean_asm': (1, 'bilinear'), 'VIIRS_mean_corr': (1, 'bilinear'),
            'VIIRS_gradient': (1, 'bilinear'), 'NDVI_mean': (1, 'bilinear'),
            'NDVI_min': (1, 'bilinear'), 'NDVI_max': (1, 'bilinear'),
            'NDVI_std': (1, 'bilinear'), 'slope': (1, 'bilinear'),
            'aspect': (1, 'bilinear'), 'elevation': (1, 'bilinear'),
            'LST_mean': (1, 'bilinear'), 'LST_std': (1, 'bilinear'),
            'b1': (1, 'bilinear'), 'b2': (1, 'bilinear'), 'b3': (1, 'bilinear'),
            'b4': (1, 'bilinear'), 'b5': (1, 'bilinear'), 'b6': (1, 'bilinear'),
            'b7': (1, 'bilinear')
        }
        self.input_features = list(self.feature_scales.keys())
        self.int_features = ['NDVI_min', 'NDVI_max', 'elevation']
        self.byte_features = ['GAIA']



class SpatialRecords:
    def __init__(self, tfrecord_files, config):
        super().__init__()
        self.tfrecord_files = tfrecord_files
        self.config = config
        self.input_height, self.input_width = config.input_shape
        self.target_height, self.target_width = config.target_shape
        self.feature_names = config.input_features
        self.target_name = 'DMSP'
        self.int_features = config.int_features
        self.byte_features = config.byte_features

    def _records(self, path):
        schema = {key: "int" if key in self.int_features else
                  "byte" if key in self.byte_features else "float"
                  for key in self.feature_names}
        schema[self.target_name] = "byte"
        return TFRecordDataset(data_path=path, index_path=None, description=schema, transform=None)

    def __iter__(self):
        for path in self.tfrecord_files:
            for record in self._records(path):
                yield self._convert(record)

    def _convert(self, record):
        x_tensors = []
        for feature_name in self.feature_names:
            if feature_name in record:
                feature_data = record[feature_name]
                if isinstance(feature_data, bytes):
                    try:
                        feature_data = np.frombuffer(feature_data, dtype=np.float32)
                    except:
                        feature_data = np.zeros((self.input_height * self.input_width), dtype=np.float32)
                feature_data = feature_data.flatten()
                scale_factor, interp_mode = self.config.feature_scales.get(feature_name, (1, 'bilinear'))
                feature_height = self.input_height // scale_factor
                feature_width = self.input_width // scale_factor
                feature_size = feature_height * feature_width

                if len(feature_data) != feature_size:
                    feature_data = np.pad(feature_data, (0, max(0, feature_size - len(feature_data))), 'reflect')[
                                   :feature_size]

                feature_data = feature_data.reshape(feature_height, feature_width)
                feature_tensor = torch.from_numpy(feature_data).float()

                if scale_factor != 1:
                    feature_tensor = feature_tensor.unsqueeze(0).unsqueeze(0)
                    feature_tensor = F.interpolate(feature_tensor, size=(self.input_height, self.input_width),
                                                   mode=interp_mode,
                                                   align_corners=False if interp_mode != 'nearest' else None).squeeze(
                        0).squeeze(0)
                x_tensors.append(feature_tensor)
            else:
                x_tensors.append(torch.zeros((self.input_height, self.input_width), dtype=torch.float32))

        x = torch.stack(x_tensors)

        if self.target_name in record:
            y_data = record[self.target_name]
            if isinstance(y_data, bytes):
                try:
                    y_data = np.frombuffer(y_data, dtype=np.uint8).astype(np.float32)
                except:
                    y_data = np.zeros((self.input_height * self.input_width), dtype=np.float32)
            y_data = y_data.flatten()
            if len(y_data) == self.input_height * self.input_width:
                y_data = y_data.reshape(self.input_height, self.input_width)
                y_data = torch.from_numpy(y_data).float().unsqueeze(0).unsqueeze(0)
                y_data = F.interpolate(y_data, size=(self.target_height, self.target_width), mode='bilinear',
                                       align_corners=False).squeeze(0).squeeze(0).numpy()
            else:
                y_data = y_data.reshape(self.target_height, self.target_width)
            y = torch.from_numpy(y_data).float().unsqueeze(0)
        else:
            y = torch.zeros((1, self.target_height, self.target_width), dtype=torch.float32)

        return x, y

def check_records(records, allow_multi=False):
    """Check each source before writing any output."""
    total = 0
    for path in tqdm(records.tfrecord_files, desc="Checking TFRecords"):
        n = 0
        for record in records._records(path):
            n += 1
            if n > 1 and not allow_multi:
                raise ValueError(f"{path} has multiple records. Check historical sampling before using --allow-multi.")
            for key in records.feature_names + [records.target_name]:
                if key not in record:
                    raise ValueError(f"{path}, record {n}: missing {key}")
                value = record[key]
                target = key == records.target_name
                if isinstance(value, bytes):
                    value = np.frombuffer(value, dtype=np.uint8 if target else np.float32)
                sizes = [records.input_height * records.input_width]
                if target:
                    sizes.append(records.target_height * records.target_width)
                if np.size(value) not in sizes:
                    raise ValueError(f"{path}, record {n}: unexpected size for {key}")
        if not n:
            raise ValueError(f"Empty TFRecord: {path}")
        total += n
    return total


def generate_offline_tensors():
    config = TrainingConfig()
    parser = argparse.ArgumentParser(description="Prepare 2013 spatial patch tensors for NSFNet.")
    parser.add_argument("--input", default=config.data_dir)
    parser.add_argument("--output", default=config.offline_dir)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--allow-multi", action="store_true", help="Decode each record once in multi-record files.")
    args = parser.parse_args()
    paths = glob.glob(os.path.join(args.input, "*.tfrecord"))
    if not paths:
        parser.error(f"No .tfrecord files under {args.input}")
    records = SpatialRecords(paths, config)
    count = check_records(records, args.allow_multi)
    print(f"Validated {count} records in {len(paths)} files")
    if args.check_only:
        return
    if glob.glob(os.path.join(args.output, "*.pt")):
        parser.error("Output already contains .pt files. Use a separate directory.")
    os.makedirs(args.output, exist_ok=True)
    written = 0
    for i, (x, y) in enumerate(tqdm(records, total=count, desc="Writing tensors")):
        path = os.path.join(args.output, f"sample_{i:06d}.pt")
        torch.save({"x": x.clone().contiguous(), "y": y.clone().contiguous()}, path)
        written += 1
    if written != count:
        raise RuntimeError("Record count changed during conversion. Check source files.")
    print(f"Wrote {written} patches to {args.output}")


if __name__ == "__main__":
    generate_offline_tensors()
