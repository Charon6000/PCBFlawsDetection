import base64, io
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torchvision.io import ImageReadMode, decode_image

@torch.no_grad()
def gradcam_overlay(model, img_path, target_class, patch_size=128, stride=32):
    image = decode_image(img_path, mode=ImageReadMode.RGB)
    _,H,W = image.shape
    device = next(model.parameters()).device

    # [rows, columns, 3, 128, 128]  like in check_prediction
    patches = image.float().div(255.0).unfold(1, patch_size, stride).unfold(2, patch_size, stride).permute(1, 2, 0, 3, 4)
    n_rows, n_cols = patches.shape[:2]

    resnet = model[1].resnet
    features, head = resnet[:20], resnet[20:]
    class_weights = resnet[-1].weight[target_class] #[512]

    cams = [] #gettings patches to one photo
    for row in patches:
        maps = features(model[0](row.to(device)))
        prob = head(maps).softmax(dim=1)[:, target_class]
        cam = F.relu(torch.einsum("nkhw,k->nhw", maps, class_weights))
        cams.append((cam * prob.view(-1,1,1)).cpu())

    cams = torch.cat(cams) # [N, 4, 4]

    # Put the patch maps back in their places, overlapping cells are averaged
    cells = cams.shape[-1]
    cell_px = patch_size // cells
    step = stride // cell_px
    size = ((n_rows -1) * step + cells, (n_cols - 1) * step + cells)
    columns = cams.flatten(1).T[None] #[1, cells*cells, N]
    heat = F.fold(columns, size, cells, stride=step) / F.fold(torch.ones_like(columns), size, cells, stride=step)
    heat = F.interpolate(heat, scale_factor=cell_px, mode="bilinear")[0,0]
    heat = heat/heat.max().clamp_min(1e-8) #hottest place in the whole photo

    full = torch.zeros(H, W)
    full[:heat.shape[0], :heat.shape[1]] = heat

    # cold places show the plain photo
    color = colormaps["jet"](full.numpy())[..., :3] * 255
    alpha = full.numpy()[..., None] * 0.6
    overlay = (image.permute(1, 2, 0).numpy() * (1 - alpha) + color * alpha).astype("uint8")

    # Transform to PIL Image
    buffer = io.BytesIO()
    Image.fromarray(overlay).save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
