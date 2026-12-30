"""Удаление шума с изображений цифр MNIST."""

import argparse
import gzip
import math
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parent
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
BATCH = 128


def mnist(split):
    name = f"{split}-images-idx3-ubyte.gz"
    path = ROOT / "data" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            urlretrieve(BASE_URL + name, temp_path)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
    with gzip.open(path, "rb") as stream:
        magic, count, height, width = struct.unpack(">4I", stream.read(16))
        pixels = np.frombuffer(stream.read(), dtype=np.uint8)
    if (magic, height, width) != (2051, 28, 28) or pixels.size != count * 784:
        raise ValueError(f"Некорректный архив MNIST: {path}")
    return torch.from_numpy(pixels.copy()).view(count, 1, height, width)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU())
        self.encoder2 = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.ReLU())
        self.pool = nn.MaxPool2d(2)
        self.latent = nn.Sequential(nn.Conv2d(16, 12, 3, padding=1), nn.ReLU())
        self.up2 = nn.ConvTranspose2d(12, 16, 2, stride=2)
        self.decoder2 = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU())
        self.up1 = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.decoder1 = nn.Sequential(nn.Conv2d(16, 8, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(8, 1, 3, padding=1))
        nn.init.zeros_(self.decoder1[-1].weight)
        nn.init.zeros_(self.decoder1[-1].bias)

    def forward(self, noisy):
        level1 = self.encoder1(noisy)
        level2 = self.encoder2(self.pool(level1))
        code = self.latent(self.pool(level2))
        decoded = self.decoder2(torch.cat((self.up2(code), level2), dim=1))
        correction = self.decoder1(torch.cat((self.up1(decoded), level1), dim=1))
        return (noisy + correction).clamp(0, 1)


def add_noise(clean, sigma, generator=None):
    noise = torch.randn(clean.shape, generator=generator)
    return (clean + sigma * noise).clamp(0, 1)


@torch.inference_mode()
def evaluate(model, images, sigma):
    generator = torch.Generator().manual_seed(2026)
    totals = torch.zeros(2, dtype=torch.float64)
    for batch in DataLoader(images, batch_size=BATCH):
        clean = batch.float() / 255
        noisy = add_noise(clean, sigma, generator)
        for i, estimate in enumerate((noisy, model(noisy))):
            totals[i] += (estimate - clean).square().sum()
    for label, mse in zip(("До очистки", "После очистки"), (totals / images.numel()).tolist()):
        psnr = -10 * math.log10(mse) if mse else math.inf
        print(f"{label}: MSE {mse:.5f}, PSNR {psnr:.2f} дБ")


def train(args):
    torch.manual_seed(args.seed)
    images = mnist("train")
    model = Autoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for batch in DataLoader(images, batch_size=BATCH, shuffle=True):
            clean = batch.float() / 255
            optimizer.zero_grad()
            restored = model(add_noise(clean, args.sigma))
            loss = nn.functional.mse_loss(restored, clean)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"Эпоха {epoch}/{args.epochs}, MSE {total / len(images):.5f}", flush=True)
    torch.save(model.state_dict(), args.model)
    model.eval()
    evaluate(model, mnist("t10k"), args.sigma)


def to_image(tensor):
    return Image.fromarray((tensor.squeeze().clamp(0, 1) * 255).round().byte().numpy())


@torch.inference_mode()
def demo(model, args):
    data = mnist("t10k")
    generator = torch.Generator().manual_seed(args.seed)
    clean = data[torch.randperm(len(data), generator=generator)[:10]].float() / 255
    noisy = add_noise(clean, args.sigma, generator)
    sheet = Image.new("RGB", (880, 264), "#19212b")
    draw = ImageDraw.Draw(sheet)
    for row, (label, images) in enumerate(zip(("Original", "Noisy", "Restored"),
                                               (clean, noisy, model(noisy)))):
        y = 8 + row * 86
        draw.text((10, y + 29), label, fill="white")
        for col, digit in enumerate(images):
            tile = to_image(digit).resize((72, 72), Image.Resampling.NEAREST)
            sheet.paste(tile, (80 + col * 80, y))
    sheet.save(args.output)
    print(f"Сравнение сохранено: {args.output}")


@torch.inference_mode()
def restore(model, args):
    with Image.open(args.image) as source:
        gray = source.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
    restore_image(model, gray).save(args.output)
    print(f"Очищенная цифра сохранена: {args.output}")


def load_model(path=ROOT / "denoiser.pt"):
    model = Autoencoder()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def restore_image(model, image):
    """Восстановить изображение Pillow размером 28 × 28."""
    pixels = torch.from_numpy(np.array(image.convert("L"))).float().view(1, 1, 28, 28) / 255
    return to_image(model(pixels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    training = commands.add_parser("train", help="Обучить и проверить модель")
    training.add_argument("--epochs", type=int, default=3)
    preview = commands.add_parser("demo", help="Создать сравнение на тестовых цифрах")
    preview.add_argument("--output", type=Path, default=ROOT / "comparison.png")
    single = commands.add_parser("restore", help="Очистить своё изображение")
    single.add_argument("image", type=Path)
    single.add_argument("--output", type=Path, default=ROOT / "restored.png")
    for command in (training, preview):
        command.add_argument("--sigma", type=float, default=0.4)
        command.add_argument("--seed", type=int, default=42)
    for command in (training, preview, single):
        command.add_argument("--model", type=Path, default=ROOT / "denoiser.pt")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command is None:
        from gui import launch
        launch()
        return
    try:
        run(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


def run(args):
    if hasattr(args, "sigma") and not (0 <= args.sigma < math.inf):
        raise ValueError("--sigma должен быть конечным неотрицательным числом")
    if args.command == "train":
        if args.epochs < 1:
            raise ValueError("--epochs должен быть положительным")
        train(args)
    else:
        if not args.model.is_file():
            raise FileNotFoundError("Сначала обучите модель в приложении или командой train")
        model = load_model(args.model)
        if args.command == "demo":
            demo(model, args)
        else:
            restore(model, args)


if __name__ == "__main__":
    main()
