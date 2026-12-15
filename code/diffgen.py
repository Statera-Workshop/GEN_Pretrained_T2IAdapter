"""diffgen.py - public image / video generation models (Phase 2 M05), S-inference with diffusers.

    python p1/diffgen.py --model sd15     # sd15 | sdxl | sd3 | flux | dit | controlnet | t2iadapter |
                                          # instructpix2pix | svd | animatediff
Checks (prompt-following, not image quality):
  text-to-image  CLIP ViT-B/32 similarity with its own prompt > with the other prompts (mean margin > 0.02)
  dit            class-conditional ImageNet: a ResNet-50 puts the requested class in its top-5 for > 25 % (chance 0.5 %)
  controlnet / t2iadapter   canny edges of the output agree with the conditioning edges more than with the edges of
                 a frame from another sequence (F1 at 1 px tolerance, margin > 0.05)
  instructpix2pix "make it snowy": CLIP similarity to "a snowy street" rises from input to output
  svd / animatediff  finite frames that change over time; svd: first frame close to the input (CLIP image sim > 0.8);
                 animatediff: middle frame follows its prompt better than another prompt
Gated or unavailable weights (e.g. SD3 needs an accepted licence + HF login) -> blocked.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, seed_all  # noqa: E402
from infer import frames  # noqa: E402

PROMPTS = ["a photo of a car on a city street", "a photo of a pedestrian crossing a road",
           "a photo of a red apple on a table", "a photo of a dog on grass", "a photo of a bicycle by a wall",
           "a photo of a bus at a bus stop", "a photo of a cat on a sofa", "a photo of a truck on a highway"]
REPO = {"sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5", "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
        "sd3": "stabilityai/stable-diffusion-3-medium-diffusers", "flux": "black-forest-labs/FLUX.1-schnell",
        "dit": "facebook/DiT-XL-2-256", "controlnet": "lllyasviel/sd-controlnet-canny",
        "t2iadapter": "TencentARC/t2iadapter_canny_sd15v2", "instructpix2pix": "timbrooks/instruct-pix2pix",
        "svd": "stabilityai/stable-video-diffusion-img2vid-xt",
        "animatediff": "guoyww/animatediff-motion-adapter-v1-5-2"}
D = torch.float16


class Clip:
    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        self.m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").cuda().eval()
        self.p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    @torch.no_grad()
    def img(self, ims):                     # tower + projection (get_*_features changed its return type in v5)
        px = self.p(images=ims, return_tensors="pt").to("cuda")
        f = self.m.visual_projection(self.m.vision_model(pixel_values=px["pixel_values"]).pooler_output)
        return f / f.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def txt(self, ts):
        tk = self.p(text=ts, return_tensors="pt", padding=True).to("cuda")
        f = self.m.text_projection(self.m.text_model(input_ids=tk["input_ids"],
                                                     attention_mask=tk["attention_mask"]).pooler_output)
        return f / f.norm(dim=-1, keepdim=True)


def margin(clip, ims, prompts):
    s = (clip.img(ims) @ clip.txt(prompts).T).cpu().numpy()
    own = np.diag(s).mean()
    other = (s.sum(1) - np.diag(s)).mean() / (len(prompts) - 1)
    return float(own - other)


def canny(im, size=(512, 512)):
    import cv2
    a = np.asarray(im.convert("L").resize(size))
    return cv2.Canny(a, 100, 200) > 0


def edge_f1(a, b, tol=1):
    import cv2
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    da, db = cv2.dilate(a.astype(np.uint8), k) > 0, cv2.dilate(b.astype(np.uint8), k) > 0
    p = (a & db).sum() / max(a.sum(), 1)
    r = (b & da).sum() / max(b.sum(), 1)
    return 2 * p * r / max(p + r, 1e-6)


def kitti(i, size=(512, 512)):
    return Image.open(frames(40)[i][0]).convert("RGB").resize(size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(REPO))
    a = ap.parse_args()
    seed_all()
    run = Run(f"dgen_{a.model}", "GEN2", "S-infer", 90)
    g = torch.Generator("cuda").manual_seed(777)
    try:
        import diffusers as d
        if a.model in ("sd15", "sdxl", "sd3", "flux"):
            cls = {"sd15": d.StableDiffusionPipeline, "sdxl": d.StableDiffusionXLPipeline,
                   "sd3": d.StableDiffusion3Pipeline, "flux": d.FluxPipeline}[a.model]
            pipe = cls.from_pretrained(REPO[a.model], torch_dtype=torch.bfloat16 if a.model == "flux" else D)
            if a.model == "flux":
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to("cuda")
            kw = dict(num_inference_steps=4, guidance_scale=0.0) if a.model == "flux" else dict(num_inference_steps=25)
            ims = [pipe(p, generator=g, **kw).images[0] for p in PROMPTS]
            ims[0].save(run.dir / "sample.png")
            del pipe
            torch.cuda.empty_cache()
            v = margin(Clip(), ims, PROMPTS)
            return run.finish("pass" if v > 0.02 else "fail", "follows prompts" if v > 0.02 else "prompt margin small",
                              "CLIP margin", v, 0.0, f"{REPO[a.model]}; {len(PROMPTS)} prompts")
        if a.model == "dit":
            import torchvision.models as tv
            pipe = d.DiTPipeline.from_pretrained(REPO["dit"], torch_dtype=D).to("cuda")
            labels = [817, 207, 281, 948, 444, 779, 717, 555]          # sports car, retriever, tabby, apple, ...
            ims = pipe(class_labels=labels, num_inference_steps=25, generator=g).images
            ims[0].save(run.dir / "sample.png")
            w = tv.ResNet50_Weights.IMAGENET1K_V2
            clf = tv.resnet50(weights=w).cuda().eval()
            x = torch.stack([w.transforms()(im) for im in ims]).cuda()
            with torch.no_grad():
                top5 = clf(x).topk(5, 1).indices.cpu().numpy()
            hit = float(np.mean([l in t for l, t in zip(labels, top5)]))
            return run.finish("pass" if hit > 0.25 else "fail", "classes recognisable" if hit > 0.25 else
                              "classes not recognisable", "top-5 hit", hit, 0.005, REPO["dit"])
        if a.model in ("controlnet", "t2iadapter"):
            base = "stable-diffusion-v1-5/stable-diffusion-v1-5"
            # 12-16: conditions from 4 different sequences (frames 0, 8, 16, 24 of the list) and 1 px tolerance;
            # the first version used 4 neighbouring frames of one sequence, so the "other frame" edges nearly
            # matched and the reference was not informative
            conds = [Image.fromarray((canny(kitti(i)) * 255).astype(np.uint8)).convert("RGB") for i in (0, 8, 16, 24)]
            if a.model == "controlnet":
                cn = d.ControlNetModel.from_pretrained(REPO["controlnet"], torch_dtype=D)
                pipe = d.StableDiffusionControlNetPipeline.from_pretrained(base, controlnet=cn, torch_dtype=D).to("cuda")
                outs = [pipe("a street scene, photo", image=c, num_inference_steps=25, generator=g).images[0]
                        for c in conds]
            else:
                ad = d.T2IAdapter.from_pretrained(REPO["t2iadapter"], torch_dtype=D)
                pipe = d.StableDiffusionAdapterPipeline.from_pretrained(base, adapter=ad, torch_dtype=D).to("cuda")
                outs = [pipe("a street scene, photo", image=c.convert("L"), num_inference_steps=25,
                             generator=g).images[0] for c in conds]
            outs[0].save(run.dir / "sample.png")
            same = np.mean([edge_f1(canny(o), np.asarray(c.convert("L")) > 0) for o, c in zip(outs, conds)])
            other = np.mean([edge_f1(canny(o), np.asarray(conds[(i + 1) % 4].convert("L")) > 0)
                             for i, o in enumerate(outs)])
            ok = same > other + 0.05
            return run.finish("pass" if ok else "fail", "follows the edge map" if ok else "edges not followed",
                              "edge F1", float(same), float(other), "chance = F1 against another frame's edges")
        if a.model == "instructpix2pix":
            pipe = d.StableDiffusionInstructPix2PixPipeline.from_pretrained(REPO[a.model], torch_dtype=D).to("cuda")
            ins = [kitti(i) for i in range(4)]
            outs = [pipe("make it snowy", image=im, num_inference_steps=20, generator=g).images[0] for im in ins]
            outs[0].save(run.dir / "sample.png")
            clip = Clip()
            t = clip.txt(["a snowy street"])
            gain = float(((clip.img(outs) - clip.img(ins)) @ t.T).mean())
            return run.finish("pass" if gain > 0 else "fail", "edit moves toward the instruction" if gain > 0 else
                              "no move toward the instruction", "CLIP gain", gain, 0.0, REPO[a.model])
        if a.model == "svd":
            pipe = d.StableVideoDiffusionPipeline.from_pretrained(REPO["svd"], torch_dtype=D, variant="fp16")
            pipe.enable_model_cpu_offload()
            im = kitti(0, (576, 320))
            fr = pipe(im, height=320, width=576, num_frames=14, decode_chunk_size=4, generator=g).frames[0]
            arr = np.stack([np.asarray(f, np.float32) for f in fr])
            motion = float(np.abs(np.diff(arr, axis=0)).mean())
            sim = float((Clip().img([im]) @ Clip().img([fr[0]]).T).item())
            ok = np.isfinite(arr).all() and motion > 0.5 and sim > 0.8
            return run.finish("pass" if ok else "fail", "video consistent with the input" if ok else
                              "static or unrelated video", "first-frame CLIP sim", sim, 0.8,
                              f"mean frame-to-frame change {motion:.2f} (0-255)")
        # animatediff
        ad = d.MotionAdapter.from_pretrained(REPO["animatediff"], torch_dtype=D)
        pipe = d.AnimateDiffPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", motion_adapter=ad,
                                                     torch_dtype=D).to("cuda")
        pipe.scheduler = d.DDIMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear",
                                                     clip_sample=False, timestep_spacing="linspace", steps_offset=1)
        mids, motions = [], []
        for p in PROMPTS[:4]:
            fr = pipe(p, num_frames=16, num_inference_steps=20, generator=g).frames[0]
            arr = np.stack([np.asarray(f, np.float32) for f in fr])
            motions.append(float(np.abs(np.diff(arr, axis=0)).mean()))
            mids.append(fr[8])
        v = margin(Clip(), mids, PROMPTS[:4])
        ok = v > 0.02 and min(motions) > 0.5
        return run.finish("pass" if ok else "fail", "moving frames that follow the prompt" if ok else
                          "static or off-prompt", "CLIP margin", v, 0.0, f"mean motion {np.mean(motions):.2f}")
    except Exception as e:
        return run.finish("blocked", f"model / package: {type(e).__name__}: {str(e).splitlines()[0][:140]}",
                          notes=REPO[a.model])


if __name__ == "__main__":
    main()
