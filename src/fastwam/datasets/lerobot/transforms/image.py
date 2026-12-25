import torch
import torch.nn as nn
import torchvision.transforms as TF


class ToTensor(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor):
        assert x.dtype == torch.uint8
        x = x.to(torch.float32) / 255.0
        return x

class Pad(nn.Module):
    def __init__(self, padding, fill=0, padding_mode='constant'):
        super().__init__()
        self.padding = padding
        self.fill = fill
        self.padding_mode = padding_mode
        self.pad = TF.Pad(padding=tuple(padding), fill=fill, padding_mode=padding_mode)
    
    def forward(self, x: torch.Tensor):
        assert x.ndim == 4, "Can only pad tensor of 4 dims."
        return self.pad(x)


class Crop(nn.Module):
    """Crop a camera tensor with image_crop.json coordinates.

    Args:
        crop: ``[[y_start, y_end], [x_start, x_end]]`` from image_crop.json.
        top: y_start, inclusive. Ignored when ``crop`` is set.
        left: x_start, inclusive. Ignored when ``crop`` is set.
        height: y_end - y_start. Ignored when ``crop`` is set.
        width: x_end - x_start. Ignored when ``crop`` is set.
    """

    def __init__(
        self,
        crop=None,
        top: int | None = None,
        left: int | None = None,
        height: int | None = None,
        width: int | None = None,
    ):
        super().__init__()
        if crop is not None:
            (y0, y1), (x0, x1) = crop
            top, left, height, width = y0, x0, y1 - y0, x1 - x0
        if top is None or left is None or height is None or width is None:
            raise ValueError("Crop needs either crop=[[y0,y1],[x0,x1]] or top/left/height/width")
        self.top = int(top)
        self.left = int(left)
        self.height = int(height)
        self.width = int(width)
        if self.top < 0 or self.left < 0 or self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"Invalid crop top={self.top} left={self.left} "
                f"height={self.height} width={self.width}"
            )

    def forward(self, x: torch.Tensor):
        if x.ndim not in (3, 4):
            raise ValueError(f"Crop expects [C,H,W] or [T,C,H,W], got shape {tuple(x.shape)}")
        img_h, img_w = x.shape[-2:]
        bottom = self.top + self.height
        right = self.left + self.width
        if bottom > img_h or right > img_w:
            raise ValueError(
                f"Crop [{self.top}:{bottom}, {self.left}:{right}] exceeds image {(img_h, img_w)}"
            )
        return x[..., self.top:bottom, self.left:right]
