# 🌊 Underwater Image Enhancement (UWIE)

This project provides a powerful, deep learning-based tool to enhance underwater images. It uses a **FUnIE-GAN** (Fast Underwater Image Enhancement) implementation to correct color distortion, improve contrast, and enhance clarity in underwater photos.

## 🚀 Features
- **Deep Learning Core**: Powered by a 5-layer U-Net generator (FUnIE-GAN).
- **Interactive Web UI**: Built with Streamlit for easy image uploading and comparison.
- **Fast Performance**: Optimized for quick inference on both CPU and GPU.
- **Side-by-Side Comparison**: View original and enhanced images simultaneously.

## 🛠️ Installation

### 1. Prerequisites
- Python 3.8+
- [Git](https://git-scm.com/)

### 2. Clone the Repository
```bash
git clone https://github.com/abhishekkushmesh/UWIE.git
cd UWIE
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## 💻 Local Usage
To run the Streamlit application locally:
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open your browser to `http://localhost:8501`.

## 📦 Model Weights
The app requires the trained file `funie_git/PyTorch/models/funie_generator.pth`.
- This file is included in the repository and is safe for GitHub because it is under 100 MB.
- If the app cannot load it, you will see a warning and no valid enhanced output.

## 🚢 Deployment

### Option 1: Streamlit Community Cloud (Recommended)
1. **GitHub Setup**: Push this repository to your GitHub account (`abhishekkushmesh`).
2. **Connect Streamlit**:
   - Go to [share.streamlit.io](https://share.streamlit.io).
   - Sign in with your GitHub account.
   - Click "New app", select your `UWIE` repository, the branch, and set the Main file path to `app.py`.
3. **Deploy**: Click "Deploy!". Your app will be live in minutes.

### Option 2: Hugging Face Spaces
1. Create a new Space on [Hugging Face](https://huggingface.co/new-space).
2. Choose **Streamlit** as the SDK.
3. Upload the project files (excluding `EUVP/` and `EUVP.zip`).
4. Hugging Face will automatically build and host the app.

## 📂 Project Structure
- `app.py`: The main Streamlit web application.
- `model.py`: FUnIE-GAN Generator architecture.
- `funie_git/PyTorch/models/`: Contains the pre-trained weights.
- `train.py`: Script for training the model on the EUVP dataset.
- `requirements.txt`: Python dependencies.

## 📜 Acknowledgments
This project is based on the [FUnIE-GAN](https://github.com/xahid6/FUnIE-GAN) paper and implementation. Special thanks to the authors for their contribution to underwater vision research.

## 👤 Author
**Abhishek**  
GitHub: [@abhishekkushmesh](https://github.com/abhishekkushmesh)
