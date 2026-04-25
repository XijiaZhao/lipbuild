"""Phase 1 — Build FacesetC (motor-babbling-equivalent) from one face.

Stand-in for real robot motor babbling. We feed the single reference
face + many TTS variations to Wav2Lip, assigning a preset 10-DoF
command vector to every generated frame. Result: ~1000 {image, command}
pairs that play the paper's FacesetC role.

Outputs:
    outputs/facesetC/
        images.npz         — (N, 64, 64) uint8 grayscale lip crops
        commands.npy       — (N, 10) float32 descriptors
        faceset_wall.png   — mosaic of all 1000 lip frames
        sample_strip.png   — strip of 20 sampled frames
        source_clips/      — raw 96x96 frame sequences + wavs
"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config, set_seed, ensure_dir, get_device
from src.wav2lip_data import (
    load_reference_face, generate_faceset, frames_to_grayscale_crops,
    save_strip, save_gif, save_mosaic,
)


# A diverse text corpus producing wide coverage of English phonemes.
# Many short sentences so each clip is short (fast Wav2Lip run).
FACESET_C_TEXTS = [
    "the quick brown fox jumps over the lazy dog",
    "sphinx of black quartz judge my vow",
    "how vexingly quick daft zebras jump",
    "pack my box with five dozen liquor jugs",
    "amazingly few discotheques provide jukeboxes",
    "we promptly judged antique ivory buckles",
    "a wizard's job is to vex chumps quickly",
    "the five boxing wizards jump quickly",
    "jackdaws love my big sphinx of quartz",
    "glib jocks quiz nymph to vex dwarf",
    "hello world and good morning to everyone",
    "my name is a humanoid robot face",
    "open the door please and come inside",
    "do you understand what i am saying",
    "today is a bright and sunny day outside",
    "please speak more slowly so that i can hear",
    "i love the warm smell of fresh bread",
    "blue birds sing sweet songs at dawn",
    "four calling birds three french hens two turtle doves",
    "roses are red violets are blue",
    "the cat sat on the soft fluffy mat",
    "once upon a time in a faraway kingdom",
    "a ring to rule them all and find them",
    "tomorrow and tomorrow and tomorrow",
    "to be or not to be that is the question",
    "all that glitters is not always gold",
    "an apple a day keeps the doctor away",
    "early to bed and early to rise",
    "actions always speak louder than words",
    "beauty is in the eye of the beholder",
]


def main():
    cfg = load_config(ROOT / "configs/config.yaml")
    set_seed(cfg["seed"])
    device = get_device()
    out_dir = ensure_dir(ROOT / "outputs/facesetC")
    src_dir = ensure_dir(out_dir / "source_clips")

    ref_path = ROOT / "assets/531.jpg"
    ref_face = load_reference_face(ref_path, out_size=96)
    print(f"[01] reference face loaded: {ref_path.name}  shape={ref_face.shape}")

    print(f"[01] generating FacesetC from {len(FACESET_C_TEXTS)} phrases "
          f"(varying TTS rate 120-190 WPM for per-clip diversity)")
    clips = generate_faceset(
        FACESET_C_TEXTS, ref_face,
        sample_rate=cfg["synth"]["sample_rate"],
        fps=cfg["synth"]["fps"],
        hop_ms=cfg["synth"]["hop_ms"],
        assign_commands=True,
        device=device,
        rate_wpm_range=(120, 190),
        desc="FacesetC (Wav2Lip + preset cmds)",
    )

    # gather all frames + commands. Keep BOTH grayscale lip crops (used by
    # the VAE/FAT) and full-colour 96×96 BGR Wav2Lip frames (used at
    # showcase time so the user can see the retrieved face, not just the
    # lip crop).
    imgs64 = []; imgs96 = []; cmds = []
    for ci, c in enumerate(clips):
        crops = frames_to_grayscale_crops(c["frames_bgr"], out_size=64)
        imgs64.append(crops)
        imgs96.append(c["frames_bgr"])
        cmds.append(c["commands"])
        sf.write(src_dir / f"clip_{ci:02d}.wav", c["wav"], c["sr"])
        np.savez_compressed(src_dir / f"clip_{ci:02d}.npz",
                             frames_bgr=c["frames_bgr"],
                             commands=c["commands"],
                             text=c["text"])

    imgs64 = np.concatenate(imgs64, axis=0)
    imgs96 = np.concatenate(imgs96, axis=0)
    cmds = np.concatenate(cmds, axis=0).astype(np.float32)
    TARGET = cfg.get("faceset_c_size", 1000)
    if len(imgs64) > TARGET:
        rng = np.random.default_rng(cfg["seed"])
        sel = rng.choice(len(imgs64), size=TARGET, replace=False)
        imgs64 = imgs64[sel]; imgs96 = imgs96[sel]; cmds = cmds[sel]
    print(f"[01] FacesetC final size: {len(imgs64)}")

    np.savez_compressed(out_dir / "images.npz",
                         images=imgs64, frames_bgr=imgs96, commands=cmds)
    np.save(out_dir / "commands.npy", cmds)

    # strip from first clip (full BGR)
    save_strip(clips[0]["frames_bgr"], out_dir / "sample_strip.png", n_max=20)
    save_gif(clips[0]["frames_bgr"], out_dir / "sample.gif", fps=cfg["synth"]["fps"])

    # wall of ALL FacesetC lip crops
    save_mosaic(imgs64, out_dir / "faceset_wall.png", n_cols=25)

    (out_dir / "summary.json").write_text(json.dumps({
        "reference_image": str(ref_path.name),
        "n_source_clips": len(clips),
        "n_frames_total": int(len(imgs64)),
        "image_size": int(imgs64.shape[-1]),
        "command_dim": int(cmds.shape[-1]),
        "tts_rate_range_wpm": [120, 190],
        "wav2lip_frame_size": 96,
        "command_range_per_dof": [cmds.min(0).tolist(), cmds.max(0).tolist()],
    }, indent=2))
    print(f"[01] saved → {out_dir}")


if __name__ == "__main__":
    main()
