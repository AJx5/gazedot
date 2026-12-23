"""Save a contact sheet of rendered training eyes to results/eyes.png."""
from pathlib import Path
import torch
from PIL import Image
from gazedot.world import batch
g = torch.Generator().manual_seed(3)
b = batch(40, g)["eyes"].reshape(-1, 36, 60)
im = ((b + 2.2) / 4.4).clamp(0, 1).reshape(8, 10, 36, 60).permute(0, 2, 1, 3).reshape(8 * 36, 600)
Image.fromarray((im * 255).byte().numpy()).resize((1200, 576)).save(Path(__file__).parent / "results" / "eyes.png")
