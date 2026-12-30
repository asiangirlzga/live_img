import gc
import tempfile

import streamlit as st
import torch
from PIL import Image, ImageOps
from diffusers.utils import export_to_video

st.set_page_config(page_title="Image to Live Video", page_icon="🎬", layout="wide")

MODELS = {
    "Wan2.2 5B (best quality, prompt-guided, slower)": "wan",
    "Stable Video Diffusion XT (faster, no prompt)": "svd",
}
WAN_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
SVD_ID = "stabilityai/stable-video-diffusion-img2vid-xt"
NEG = ("oversaturated, overexposed, static, blurry details, subtitles, worst quality, low quality, "
       "JPEG artifacts, ugly, deformed, extra fingers, bad hands, bad face, malformed limbs, "
       "fused fingers, still picture, messy background, walking backwards")


@st.cache_resource(show_spinner="Loading model (first run downloads several GB)...")
def load_pipe(kind: str):
    if kind == "wan":
        from transformers import UMT5EncoderModel, BitsAndBytesConfig as TfBnb
        from diffusers import (WanImageToVideoPipeline, WanTransformer3DModel,
                               AutoencoderKLWan, BitsAndBytesConfig as DfBnb)
        dt = torch.bfloat16
        te = UMT5EncoderModel.from_pretrained(
            WAN_ID, subfolder="text_encoder", torch_dtype=dt,
            quantization_config=TfBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt))
        tr = WanTransformer3DModel.from_pretrained(
            WAN_ID, subfolder="transformer", torch_dtype=dt,
            quantization_config=DfBnb(load_in_8bit=True))
        vae = AutoencoderKLWan.from_pretrained(WAN_ID, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanImageToVideoPipeline.from_pretrained(WAN_ID, text_encoder=te, transformer=tr, vae=vae, torch_dtype=dt)
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_tiling()
        return pipe
    from diffusers import StableVideoDiffusionPipeline
    pipe = StableVideoDiffusionPipeline.from_pretrained(SVD_ID, torch_dtype=torch.float16, variant="fp16")
    pipe.enable_model_cpu_offload()
    pipe.unet.enable_forward_chunking()
    return pipe


def run_wan(pipe, image, prompt, quality, frames, steps, guidance, seed):
    long_s, short_s = {"480p": (832, 480), "576p": (1024, 576)}[quality]
    w, h = (long_s, short_s) if image.width >= image.height else (short_s, long_s)
    image = ImageOps.fit(image, (w, h), Image.LANCZOS)
    n = (frames - 1) // 4 * 4 + 1  # must be 4*k + 1
    out = pipe(image=image, prompt=prompt, negative_prompt=NEG, height=h, width=w, num_frames=n,
               num_inference_steps=steps, guidance_scale=guidance,
               generator=torch.Generator("cpu").manual_seed(seed)).frames[0]
    return out, 24


def run_svd(pipe, image, motion, noise, frames, fps, seed):
    image = image.resize((1024, 576))
    out = pipe(image, num_frames=frames, decode_chunk_size=2, motion_bucket_id=motion,
               noise_aug_strength=noise, fps=fps, generator=torch.manual_seed(seed)).frames[0]
    return out, fps


st.title("🎬 Image to Live Video")
st.caption("Upload a still image and bring it to life with AI motion.")

if not torch.cuda.is_available():
    st.error("No GPU detected. This app needs an NVIDIA GPU (e.g. a Colab T4).")
    st.stop()

with st.sidebar:
    st.header("Settings")
    label = st.selectbox("Model", list(MODELS))
    kind = MODELS[label]
    seed = st.number_input("Seed (-1 = random)", value=42, step=1)
    if kind == "wan":
        quality = st.selectbox("Resolution", ["480p", "576p"], help="576p may run out of memory on a T4")
        frames = st.slider("Frames (49 = ~2 s)", 25, 81, 49, step=4)
        steps = st.slider("Steps", 10, 50, 30)
        guidance = st.slider("Guidance", 1.0, 8.0, 5.0, step=0.5)
    else:
        motion = st.slider("Motion", 1, 255, 127)
        noise = st.slider("Noise", 0.0, 0.2, 0.02, step=0.01)
        frames = st.slider("Frames", 8, 25, 25)
        fps = st.slider("FPS", 4, 24, 7)

left, right = st.columns(2)
with left:
    up = st.file_uploader("Input image", type=["png", "jpg", "jpeg", "webp"])
    prompt = ""
    if kind == "wan":
        prompt = st.text_area(
            "Motion prompt",
            "The subject smiles softly and blinks naturally, hair and clothes moving gently in a light breeze, "
            "subtle head movement, slow cinematic camera push-in, realistic, high detail.", height=110)
    if up:
        image = Image.open(up).convert("RGB")
        st.image(image, caption="Input", use_container_width=True)
    go = st.button("Generate video", type="primary", disabled=up is None)

with right:
    if go:
        if st.session_state.get("loaded_kind") not in (None, kind):
            load_pipe.clear()          # free the previous model before loading another
            gc.collect(); torch.cuda.empty_cache()
        try:
            pipe = load_pipe(kind)
            st.session_state["loaded_kind"] = kind
            s = int(seed) if seed >= 0 else int(torch.randint(0, 2**31 - 1, (1,)))
            with st.spinner("Generating... this can take several minutes."):
                if kind == "wan":
                    out, out_fps = run_wan(pipe, image, prompt, quality, frames, steps, guidance, s)
                else:
                    out, out_fps = run_svd(pipe, image, motion, noise, frames, fps, s)
                path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
                export_to_video(out, path, fps=out_fps)
            gc.collect(); torch.cuda.empty_cache()
            st.session_state["video"] = path
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            st.error("GPU ran out of memory. Lower the resolution/frames or switch to Stable Video Diffusion.")
    if "video" in st.session_state:
        st.video(st.session_state["video"], loop=True, autoplay=True)
        with open(st.session_state["video"], "rb") as f:
            st.download_button("Download MP4", f, file_name="live_image.mp4", mime="video/mp4")
