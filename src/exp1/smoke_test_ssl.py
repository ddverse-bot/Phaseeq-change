import torch
import torch.nn.functional as F

from model import Detector
from ssl_training import (
    strong_augment,
    weak_augment,
    masked_fixmatch_loss,
    ResCTDetector,
)

torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

BATCH = 2
SAMPLES = 60000
FRAMES = 938
CHANNELS = 3

x = torch.randn(BATCH, SAMPLES, device=device)
y = torch.randint(
    0, 2, (BATCH, FRAMES, CHANNELS),
    device=device
).float()

def test_fixmatch():
    model = Detector().to(device)
    teacher = Detector().to(device)
    teacher.load_state_dict(model.state_dict())

    weak = weak_augment(x)
    strong = strong_augment(x)

    with torch.no_grad():
        probs = torch.sigmoid(teacher(weak))[..., :2]

    logits = model(strong)[..., :2]
    loss, coverage = masked_fixmatch_loss(
        logits, probs, threshold=0.50
    )

    loss.backward()

    print(
        "FixMatch PASS:",
        "loss =", round(loss.item(), 4),
        "mask coverage =", round(coverage, 4)
    )


def test_ict():
    model = Detector().to(device)
    teacher = Detector().to(device)
    teacher.load_state_dict(model.state_dict())

    lam = torch.rand(BATCH, 1, 1, device=device)

    mixed = lam[:, 0, :] * x + (1 - lam[:, 0, :]) * x.flip(0)

    with torch.no_grad():
        p1 = torch.sigmoid(teacher(x))[..., :2]
        p2 = torch.sigmoid(teacher(x.flip(0)))[..., :2]
        target = lam * p1 + (1 - lam) * p2

    pred = torch.sigmoid(model(mixed))[..., :2]
    loss = F.mse_loss(pred, target)

    loss.backward()

    print("ICT PASS: loss =", round(loss.item(), 4))


def test_resct():
    model = ResCTDetector().to(device)

    logits = model.forward_resolution(
        x, sr_scale=1.1, win_scale=0.9
    )

    assert logits.shape == (BATCH, FRAMES, CHANNELS), logits.shape

    loss = F.binary_cross_entropy_with_logits(logits, y)
    loss.backward()

    print(
        "ResCT PASS:",
        "shape =", tuple(logits.shape),
        "loss =", round(loss.item(), 4)
    )


if __name__ == "__main__":
    test_fixmatch()
    test_ict()
    test_resct()
    print("\nAll smoke tests completed.")