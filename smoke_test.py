"""Exercise model forwards on synthetic CPU tensors without training or real data."""
import os
import tempfile
from pathlib import Path


def main():
    import torch
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["GLEND_NSF_OUTPUT"] = str(Path(tmp) / "spatial")
        os.environ["GLEND_NTB_OUTPUT"] = str(Path(tmp) / "temporal")
        import NSFNet
        import NTBNet
        import preprocess_offline as prep
        cfg = NSFNet.TrainingConfig()
        assert cfg.input_features == prep.TrainingConfig().input_features
        assert len(cfg.input_features) == 25
        with torch.no_grad():
            spatial = NSFNet.UNetNightlightNet(cfg).cpu().eval()
            y, logits = spatial(torch.zeros(1, 25, 64, 64))
            assert y.shape == logits.shape == (1, 1, 32, 32)
            assert torch.isfinite(logits).all() and ((y >= 0) & (y <= 1)).all()
            temporal = NTBNet.DMSP_UConv_Backcaster_SkipGate().cpu().eval()
            z = temporal(torch.zeros(1, 13, 1, 16, 16))
            assert z.shape == (1, 8, 1, 16, 16)
            assert ((z >= 0) & (z <= 1)).all()
        print("Passed: channel order, shapes, output ranges")


if __name__ == "__main__":
    main()
