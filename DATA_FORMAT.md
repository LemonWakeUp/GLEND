# Input formats

## NSFNet

Input files use the uncompressed *.tfrecord pattern. Each predictor is a flattened 512 × 512 image. The TFRecord descriptions below follow the loader. The channel index is zero-based. Keep this order at inference.

| Index | Key | TFRecord loader type |
|---:|---|---|
| 0 | VIIRS_mean | float |
| 1 | VIIRS_min | float |
| 2 | VIIRS_max | float |
| 3 | VIIRS_median | float |
| 4 | VIIRS_transformed | float |
| 5 | VIIRS_mean_contrast | float |
| 6 | VIIRS_mean_asm | float |
| 7 | VIIRS_mean_corr | float |
| 8 | VIIRS_gradient | float |
| 9 | NDVI_mean | float |
| 10 | NDVI_min | int |
| 11 | NDVI_max | int |
| 12 | NDVI_std | float |
| 13 | slope | float |
| 14 | aspect | float |
| 15 | elevation | int |
| 16 | LST_mean | float |
| 17 | LST_std | float |
| 18 | b1 | float |
| 19 | b2 | float |
| 20 | b3 | float |
| 21 | b4 | float |
| 22 | b5 | float |
| 23 | b6 | float |
| 24 | b7 | float |

The separate DMSP target uses the byte field, decoded as unsigned 8-bit values. A 512 × 512 target is bilinearly resized to 256 × 256. A 256 × 256 target is reshaped directly. Each sample_XXXXXX.pt contains float tensors x [25, 512, 512] and y [1, 256, 256]. GAIA is absent from the active predictor list. The spatial trainer clips the target at 0 and 63 before min–max normalization. It uses separate feature statistics for each predictor.

## NTBNet

Files match patch/*.tfrecord.gz. Each record contains 21 integer fields with string keys 1992 through 2012. Each field contains 512 × 512 flattened values. Records within a file share a split. The loader divides all values by 6300.

| Tensor | Years in order | Shape before batching |
|---|---|---|
| Input | 2012 down to 2000 | [13, 1, 512, 512] |
| Target | 1999 down to 1992 | [8, 1, 512, 512] |

The validation inverse transform multiplies by 6300 and clips to [0, 6300]. Check the original storage multiplier before interpreting logged errors in product DN units. The public GLEND range is 0–63 DN.
