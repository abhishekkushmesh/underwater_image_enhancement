from pathlib import Path

import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import numpy as np

# Load our FUnIE-GAN Generator model from local source
from model import GeneratorFunieGAN

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

MODEL_PATHS = [
    Path('funie_git/PyTorch/models/funie_generator.pth'),
    Path('models/funie_generator.pth'),
    Path('weights/funie_generator.pth'),
    Path('funie_generator.pth'),
]

@st.cache_resource
def load_model():
    model = GeneratorFunieGAN(in_channels=3, out_channels=3).to(device)

    model_path = next((path for path in MODEL_PATHS if path.exists()), None)
    if model_path is None:
        model.eval()
        return model, False, None

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, True, str(model_path)


def enhance_image(model, image):
    # Transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Preprocess
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        output = model(img_tensor)
        
    # Postprocess output
    output_tensor = output.squeeze(0).cpu()
    # De-normalize [-1, 1] to [0, 1]
    output_tensor = output_tensor * 0.5 + 0.5
    # To PIL Image
    enhanced_pil = transforms.ToPILImage()(output_tensor)
    return enhanced_pil

def main():
    st.set_page_config(page_title="Underwater Image Enhancer", layout="wide")
    
    st.title("🌊 Underwater Image Enhancer")
    st.write("Upload an underwater image to see it enhanced using a Convolutional Neural Network (U-Net).")
    
    # Model Loading
    model, is_trained, model_path = load_model()
    
    if not is_trained:
        st.warning(
            "⚠️ No trained model weights found. The app could not locate 'funie_generator.pth' in the repository.")
        st.write("Checked paths:")
        for path in MODEL_PATHS:
            st.write(f"- {path}")
        st.write(
            "If you deployed to Streamlit Cloud, make sure the weight file is included in the main repo and not only inside a nested git submodule."
        )
    else:
        st.success(f"✅ FUnIE-GAN model loaded successfully from `{model_path}`")

    # File uploader
    uploaded_file = st.file_uploader("Choose a distorted underwater image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        if not is_trained:
            st.error(
                "Model weights not found. Please add the trained file and restart the app. "
                "The app will not produce valid enhanced output without a trained model."
            )
        raw_image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Details")
            st.image(raw_image, width=400)
            
        if is_trained:
            with st.spinner('Enhancing image...'):
                enhanced_image = enhance_image(model, raw_image)
                
            with col2:
                st.subheader("Enhanced Result")
                st.image(enhanced_image, width=400)
        else:
            with col2:
                st.subheader("Enhanced Result")
                st.write("No enhanced result because the model weights are missing.")
            
if __name__ == '__main__':
    main()
