import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ── Model Architecture (must match training exactly) ──────────────────────────

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


class DeepfakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        def stage(in_ch, out_ch, dropout=0.2):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                ResidualBlock(out_ch),
                nn.MaxPool2d(2, 2),
                nn.Dropout2d(dropout),
            )

        self.stage1 = stage(32,  64,  0.15)
        self.stage2 = stage(64,  128, 0.20)
        self.stage3 = stage(128, 256, 0.25)
        self.stage4 = stage(256, 512, 0.30)
        self.gap    = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x)
        return self.classifier(x).squeeze(1)


# ── Load Model ────────────────────────────────────────────────────────────────

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model  = DeepfakeNet().to(DEVICE)

checkpoint = torch.load('deepfake_net_final.pth', map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(image):
    if image is None:
        return "No image provided.", {"Real": 0.0, "Fake": 0.0}

    img    = Image.fromarray(image).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prob_fake = torch.sigmoid(model(tensor)).item()

    prob_real = 1 - prob_fake
    label     = "FAKE" if prob_fake >= 0.5 else "REAL"
    conf      = prob_fake if prob_fake >= 0.5 else prob_real

    emoji  = "🔴" if label == "FAKE" else "🟢"
    result = f"{emoji} {label}  —  {conf * 100:.1f}% confident"

    return result, {"Real": round(prob_real, 4), "Fake": round(prob_fake, 4)}


# ── UI ────────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Deepfake Detector", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🕵️ Deepfake Image Detector
    Upload a face photo or snap one with your webcam — the model will tell you if it's AI-generated.

    | Accuracy | AUC-ROC | F1 Score | Model Size |
    |----------|---------|----------|------------|
    | 94.86%   | 0.9901  | 0.9495   | ~8M params |
    """)

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                label="Input Image",
                sources=["upload", "webcam", "clipboard"],
                type="numpy",
                height=350,
            )
            analyze_btn = gr.Button("🔍 Analyze", variant="primary", size="lg")

        with gr.Column():
            result_text   = gr.Textbox(label="Verdict", lines=2, interactive=False)
            result_scores = gr.Label(label="Confidence", num_top_classes=2)

    analyze_btn.click(
        fn=predict,
        inputs=image_input,
        outputs=[result_text, result_scores],
    )

    gr.Examples(
        examples=[],
        inputs=image_input,
    )

    gr.Markdown("""
    ---
    > ⚠️ **Heads up:** Works best on face images. Model is 94.86% accurate — not perfect.
    > Trained on the [Deepfake and Real Images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) dataset.
    """)

demo.launch()
