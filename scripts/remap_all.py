import json, re, shutil, torch
from pathlib import Path
import stable_worldmodel as swm
from hydra.utils import instantiate
from omegaconf import OmegaConf

H = Path(swm.data.utils.get_cache_dir())
CK = Path(swm.wm.utils.get_cache_dir(sub_folder="checkpoints"))

def remap(k):
    m = re.match(r"encoder\.encoder\.layer\.(\d+)\.(.*)", k)
    if not m:
        return k
    i, rest = m.group(1), m.group(2)
    table = {
        "attention.attention.query": "attention.q_proj",
        "attention.attention.key": "attention.k_proj",
        "attention.attention.value": "attention.v_proj",
        "attention.output.dense": "attention.o_proj",
        "intermediate.dense": "mlp.fc1",
        "output.dense": "mlp.fc2",
    }
    for old, new in table.items():
        if rest.startswith(old):
            return f"encoder.layers.{i}.{rest.replace(old, new, 1)}"
    return f"encoder.layers.{i}.{rest}"

for env in ["pusht", "cube", "reacher"]:
    src = H / f"hf_{env}"
    sd = torch.load(src / "weights.pt", map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    new_sd = {remap(k): v for k, v in sd.items()}
    cfg = OmegaConf.create(json.loads((src / "config.json").read_text()))
    model = instantiate(cfg)
    model.load_state_dict(new_sd, strict=True)  # raises on mismatch
    dst = CK / env / "lewm"
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(new_sd, dst / "weights.pt")
    shutil.copy(src / "config.json", dst / "config.json")
    n = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    print(f"{env}: STRICT_OK params(M)={n} -> {dst}")
