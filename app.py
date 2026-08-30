import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from flask import Flask, request, render_template, redirect, url_for, session, flash
import os
import time

# Hyperparameters (must match training)
IMG_SIZE = (224, 224)
PATCH_SIZE = (16, 16)
N_CHANNELS = 1
D_MODEL = 768
NHEAD = 8
DIM_FEEDFORWARD = 3072
BLOCKS = 12
MLP_HEAD_UNITS = [1024, 512, 256]
N_CLASSES = 1
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 3e-5

# Vision Transformer Model (same as training)
class VisionTransformer(nn.Module):
    def __init__(self, img_size, patch_size, n_channels, d_model, nhead, dim_feedforward, blocks, mlp_head_units, n_classes):
        super(VisionTransformer, self).__init__()
        self.num_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
        self.patch_dim = n_channels * patch_size[0] * patch_size[1]
        self.patch_embed = nn.Linear(self.patch_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, d_model))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(transformer_layer, num_layers=blocks)
        mlp_layers = []
        last_units = d_model
        for units in mlp_head_units:
            mlp_layers.extend([
                nn.Linear(last_units, units),
                nn.GELU(),
                nn.Dropout(0.1)
            ])
            last_units = units
        mlp_layers.append(nn.Linear(last_units, n_classes))
        self.mlp_head = nn.Sequential(*mlp_layers)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        B, C, H, W = x.shape
        x = x.unfold(2, PATCH_SIZE[0], PATCH_SIZE[0]).unfold(3, PATCH_SIZE[1], PATCH_SIZE[1])
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
        x = x.view(B, self.num_patches, -1)
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.dropout(x)
        x = self.transformer(x)
        x = x[:, 0]
        x = self.mlp_head(x)
        return x

app = Flask(__name__)
app.secret_key = 'supersecretkey'  # Required for session management

# Set device to CPU
DEVICE = torch.device('cpu')

# Load the trained model
MODEL_PATH = 'vit_breast_cancer_model.pth'
model = VisionTransformer(
    img_size=IMG_SIZE,
    patch_size=PATCH_SIZE,
    n_channels=N_CHANNELS,
    d_model=D_MODEL,
    nhead=NHEAD,
    dim_feedforward=DIM_FEEDFORWARD,
    blocks=BLOCKS,
    mlp_head_units=MLP_HEAD_UNITS,
    n_classes=N_CLASSES
).to(DEVICE)
state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.eval()

# Define transform (matches test_transform from training)
TRANSFORM = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Ensure uploads directory exists
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Hardcoded credentials
ADMIN_USERID = 'admin'
ADMIN_PASSWORD = 'admin'

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        userid = request.form.get('userid')
        password = request.form.get('password')
        if userid == ADMIN_USERID and password == ADMIN_PASSWORD:
            session['logged_in'] = True
            flash('Login successful!', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid userid or password', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))

@app.route('/', methods=['GET', 'POST'])
def index():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    prediction = None
    image_path = None
    invalid_image = False
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file uploaded', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No file selected', 'danger')
            return redirect(request.url)
        if file and (file.filename.lower().endswith(('.png', '.jpg', '.jpeg'))):
            # Save image with timestamp to avoid conflicts
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            # Preserve the original extension
            ext = os.path.splitext(file.filename)[1].lower()
            filename = f"upload_{timestamp}{ext}"
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            
            # Validate image format (only PNGs are valid for histopathology)
            if ext in ('.jpg', '.jpeg'):
                flash('Please upload only histopathology PNG images', 'danger')
                invalid_image = True
                os.remove(filepath)  # Remove invalid image
            else:
                # Proceed with prediction for PNG
                img = Image.open(filepath)
                img = img.convert('L')  # Ensure grayscale for model compatibility
                img_tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    output = model(img_tensor).squeeze()
                    prob = torch.sigmoid(output).item()
                    prediction = 'Cancerous (IDC)' if prob > 0.5 else 'Non-Cancerous (Non-IDC)'
                    confidence = prob if prob > 0.5 else 1 - prob
                    prediction = f'{prediction} (Confidence: {confidence:.2%})'
                    image_path = filename
        else:
            flash('Please upload a PNG or JPEG image', 'danger')
            invalid_image = True
    return render_template('index.html', prediction=prediction, image_path=image_path, invalid_image=invalid_image)

@app.route('/metrics')
def metrics():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return render_template('metrics.html')

if __name__ == '__main__':
    app.run(debug=True, port=8000)