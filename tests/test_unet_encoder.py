import pytest
import torch

from src.unet.model import build_model
from src.unet.predict import load_model


def test_small_encoder_unet_preserves_resolution_and_checkpoint_predictions(tmp_path):
    torch.set_num_threads(2)
    model = build_model("mobilenet_unet").eval()
    assert sum(p.numel() for p in model.parameters()) < 3_390_771
    images = torch.rand(2, 3, 64, 64)
    prediction = model(images)
    assert prediction.shape == (2, 1, 64, 64)
    prediction.mean().backward()
    assert model.output.weight.grad is not None
    assert torch.isfinite(model.output.weight.grad).all()
    path = tmp_path / "best.pt"
    torch.save({"model_state_dict": model.state_dict(), "architecture": "mobilenet_unet",
                "base_channels": 20, "image_size": 64, "pretrained_encoder": True}, path)
    loaded, checkpoint = load_model(path)
    with torch.no_grad():
        torch.testing.assert_close(loaded(images), prediction.detach())
    assert checkpoint["pretrained_encoder"] is True


def test_classic_encoder_cannot_claim_pretraining():
    with pytest.raises(ValueError, match="require mobilenet_unet"):
        build_model("classic", pretrained_encoder=True)
