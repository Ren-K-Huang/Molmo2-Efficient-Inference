"""Projector token geometry in the original Global/Local grid order."""

import torch
from torch.nn import functional as F

from ._integrity import check


def map_tokens(ip, batch):
    gh, gw, lh, lw = batch["image_grids"][0].tolist()
    p = ip.patch_size
    a, b = ip.overlap_margins
    m = ip.size["height"] // p
    sy, sx = ip.pooling_size
    stride = m - a - b
    n = int(batch["image_num_crops"][0]) - 1
    ceil = lambda x, y: (x + y - 1) // y
    tilings = [
        (r, n // r)
        for r in range(1, n + 1)
        if n % r == 0
        and (ceil(r * stride + a + b, sy), ceil((n // r) * stride + a + b, sx))
        == (lh, lw)
    ]
    check(
        len(tilings) == 1
        and (gh, gw) == (ceil(m, sy), ceil(m, sx))
        and ip.size["width"] == m * p == ip.size["height"],
        "ambiguous crop layout",
    )
    nr, nc = tilings[0]
    pool = batch["image_token_pooling"].long().cpu().numpy()
    check(pool.shape == (gh * gw + lh * lw, sy * sx), "wrong pooling shape")
    rows = []
    for local, h, w, ny, nx, offset in [
        (0, m, m, gh, gw, 0),
        (1, nr * stride + a + b, nc * stride + a + b, lh, lw, gh * gw),
    ]:
        seen = set()
        for j in range(ny * nx):
            r, c = divmod(j, nx)
            top = r * sy - (ny * sy - h) // 2
            left = c * sx - (nx * sx - w) // 2
            points = []
            crops = []
            for slot, idx in enumerate(pool[offset + j]):
                y = top + slot // sx
                x = left + slot % sx
                if not (0 <= y < h and 0 <= x < w):
                    check(idx == -1, "padding is not -1")
                    crops.append(-1)
                    continue
                check(0 <= idx < (n + 1) * m * m, "invalid patch")
                crop, patch = divmod(int(idx), m * m)
                cy, cx = divmod(crop - 1, nc) if local else (0, 0)
                py, px = divmod(patch, m)
                check(
                    (crop > 0) == bool(local)
                    and (cy * stride + py, cx * stride + px) == (y, x),
                    "crop/patch/pooling permutation",
                )
                if local:
                    check(
                        (cy == 0 or py >= a)
                        and (cx == 0 or px >= a)
                        and (cy == nr - 1 or py < m - b)
                        and (cx == nc - 1 or px < m - b),
                        "overlap ownership",
                    )
                check((y, x) not in seen, "duplicate patch")
                seen.add((y, x))
                points.append((x, y))
                crops.append(crop)
            check(points, "empty pooled token")
            xx, yy = zip(*points)
            box = [min(xx) / w, min(yy) / h, (max(xx) + 1) / w, (max(yy) + 1) / h]
            rows.append(
                (local, [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], box, crops)
            )
        check(len(seen) == w * h, "incomplete view")
    view, xy, boxes, crops = zip(*rows)
    return dict(
        view=torch.tensor(view, dtype=torch.uint8),
        xy=torch.tensor(xy, dtype=torch.float32),
        boxes=torch.tensor(boxes, dtype=torch.float32),
        crop_ids=torch.tensor(crops, dtype=torch.int16),
        grid=batch["image_grids"][0].cpu().clone(),
        tiling=torch.tensor([nr, nc]),
        pool=torch.from_numpy(pool.copy()).int(),
    )


def fourier64(xy):
    # The Stage1 coordinate order is x,y. Paper encoding uses t,y,x.
    t_y_x = torch.cat([torch.zeros_like(xy[..., :1]), xy.flip(-1)], -1).float()
    f = torch.pi * 2.0 ** torch.arange(10, device=xy.device, dtype=torch.float32)
    angle = t_y_x.unsqueeze(-1) * f
    return F.pad(torch.stack([angle.sin(), angle.cos()], -1).flatten(-3), (0, 4))


class GeometryCache:
    """Only static geometry. No images, visual features, questions or scores cached."""

    def __init__(self):
        self.cache = {}

    def get(self, ip, cpu, device):
        key = (
            torch.device(device),
            tuple(cpu["image_grids"][0].tolist()),
            int(cpu["image_num_crops"][0]),
            cpu["image_token_pooling"].contiguous().numpy().tobytes(),
            str(cpu["image_token_pooling"].dtype),
            tuple(cpu["image_token_pooling"].shape),
        )
        if key not in self.cache:
            xy = map_tokens(ip, cpu)["xy"].to(device)
            self.cache[key] = (xy, fourier64(xy[None]))
        return self.cache[key]
