import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import numpy as np
import xarray as xr
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch_geometric.utils import dense_to_sparse
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os

# --- 1. 配置参数 ---
COARSE_DATA_PATH = '/ai/remote/GAT/data/processed/coarse_concatenated.nc'
FINE_DATA_PATH = '/ai/remote/GAT/data/processed/fine_concatenated.nc'
MODEL_SAVE_PATH = './downscaling_gat_cnn_gan.pth' 
RESULT_SAVE_DIR = './results_gat_cnn_gan' 
if not os.path.exists(RESULT_SAVE_DIR): os.makedirs(RESULT_SAVE_DIR)

FINE_VAR_NAME = 'ssrd'
COARSE_VARS = ['SWGDN', 'CLDTOT', 'TAUTOT', 'TS'] 

# --- 模型和训练参数 ---
INPUT_STEPS = 6
HIDDEN_DIM = 128 
NUM_GAT_LAYERS = 2
NUM_HEADS = 4
EPOCHS = 100 
BATCH_SIZE = 4 
LEARNING_RATE_G = 0.00014462147964457316
LEARNING_RATE_D = 0.0003169443151321841 
B1 = 0.5
B2 = 0.999
LAMBDA_PIXEL = 150

# --- 2. 模型定义 ---
class TemporalTransformer(nn.Module):
    def __init__(self, hidden_dim, num_heads=4, num_layers=2, max_steps=INPUT_STEPS):
        super().__init__()
        self.position_embed = nn.Parameter(torch.randn(max_steps, 1, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim*4,
            dropout=0.1, activation='gelu', batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
       
    def forward(self, x):
        seq_len = x.size(0)
        x = x + self.position_embed[:seq_len]
        x = self.transformer(x)
        return self.norm(x[-1])

class GAT_CNN_Generator(nn.Module):
    def __init__(self, input_dim, output_channels=1, hidden_dim=HIDDEN_DIM, 
                 num_layers=NUM_GAT_LAYERS, heads=NUM_HEADS):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gat_layers = nn.ModuleList([
            GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=0.1) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.temporal_encoder = TemporalTransformer(hidden_dim, num_heads=heads)

        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm2d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm2d(hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(hidden_dim // 2, output_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, x, edge_index):
        batch_size, seq_len, height, width, _ = x.shape
        num_nodes = height * width
        
        x_reshaped = x.reshape(batch_size, seq_len, num_nodes, self.input_dim)
        x_last_step = x_reshaped[:, -1, :, :].reshape(-1, self.input_dim) 
        skip_connection_features = self.input_proj(x_last_step)
        
        temporal_spatial_features = []
        edge_index_batch = torch.cat([edge_index + i * num_nodes for i in range(batch_size)], dim=1)
        
        for t in range(seq_len):
            x_t = x_reshaped[:, t, :, :].reshape(-1, self.input_dim)
            h = self.input_proj(x_t)
            for i in range(len(self.gat_layers)):
                h_input = h
                h = self.gat_layers[i](h, edge_index_batch)
                h = self.norms[i](h)
                h = h + h_input 
                h = F.elu(h)    
            temporal_spatial_features.append(h)
        
        time_series_features = torch.stack(temporal_spatial_features, dim=0)
        fused_features = self.temporal_encoder(time_series_features)
        
        combined_features = torch.cat([fused_features, skip_connection_features], dim=1)
        
        feature_map = combined_features.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2)
        
        output_image = self.decoder(feature_map)
        
        return output_image
        
class ConditionalPatchDiscriminator(nn.Module):
    def __init__(self, input_channels, condition_channels):
        super(ConditionalPatchDiscriminator, self).__init__()
        total_channels = input_channels + condition_channels

        def discriminator_block(in_filters, out_filters, stride=2, normalize=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride, 1, bias=False)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(total_channels, 64, normalize=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            nn.Conv2d(256, 1, kernel_size=4, padding=1)
        )

    def forward(self, img, condition):
        x = torch.cat([img, condition], dim=1)
        return self.model(x)

# --- 数据处理与评估函数 ---
def create_grid_edge_index(height, width, device):
    num_nodes = height * width
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for i in range(height):
        for j in range(width):
            node_idx = i * width + j
            if i > 0: adj[node_idx, (i - 1) * width + j] = 1
            if i < height - 1: adj[node_idx, (i + 1) * width + j] = 1
            if j > 0: adj[node_idx, i * width + (j - 1)] = 1
            if j < width - 1: adj[node_idx, i * width + (j + 1)] = 1
    edge_index, _ = dense_to_sparse(adj)
    return edge_index.to(device)

def create_downscaling_sequences(coarse_data, fine_data, input_steps):
    X, Y = [], []
    num_samples = len(coarse_data) - input_steps
    for i in range(num_samples):
        X.append(coarse_data[i : i + input_steps])
        Y.append(fine_data[i + input_steps - 1])
    return np.array(X), np.array(Y)

def evaluate_model(model, loader, edge_index, scaler_y, device):
    model.eval()
    all_preds, all_trues = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            pred = model(X_batch, edge_index).squeeze(1)
            all_preds.append(pred.cpu().numpy())
            all_trues.append(y_batch.cpu().numpy())
    preds_np, trues_np = np.concatenate(all_preds), np.concatenate(all_trues)
    preds_np = (preds_np + 1) / 2.0
    trues_np = (trues_np + 1) / 2.0
    preds_denorm = scaler_y.inverse_transform(preds_np.reshape(-1, 1)).reshape(preds_np.shape)
    trues_denorm = scaler_y.inverse_transform(trues_np.reshape(-1, 1)).reshape(trues_np.shape)
    preds_denorm[preds_denorm < 0] = 0
    rmse = np.sqrt(mean_squared_error(trues_denorm.flatten(), preds_denorm.flatten()))
    mae = mean_absolute_error(trues_denorm.flatten(), preds_denorm.flatten())
    r2 = r2_score(trues_denorm.flatten(), preds_denorm.flatten())
    print(f"Metrics -> RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
    return preds_denorm, trues_denorm


def visualize_result(preds, trues, lats, lons, sample_idx=0, save_path=RESULT_SAVE_DIR):
    # 提取当前样本
    pred_map = preds[sample_idx]
    true_map = trues[sample_idx]
    
    # 计算误差图 
    error_map = pred_map - true_map
    
    # 设置绘图布局
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    # 计算统一的 vmin/vmax
    vmax = max(np.max(true_map), np.max(pred_map))
    vmin = min(np.min(true_map), np.min(pred_map))
    
    # 设置Colormap 
    cmap_data = 'viridis'
    cmap_error = 'RdBu'
    
    # 计算误差范围 (动态计算以适应数据量级)
    error_limit = np.max(np.abs(error_map))
    if error_limit == 0: error_limit = 1
    
    titles = ['Generated', 'Ground Truth', 'Error (Pred - GT)']
    
    # 1. Plot Generated
    im1 = axes[0].imshow(pred_map, cmap=cmap_data, vmin=vmin, vmax=vmax, origin='lower')
    axes[0].set_title(titles[0])
    axes[0].axis('off') 
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # 2. Plot Ground Truth
    im2 = axes[1].imshow(true_map, cmap=cmap_data, vmin=vmin, vmax=vmax, origin='lower')
    axes[1].set_title(titles[1])
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    # 3. Plot Error
    im3 = axes[2].imshow(error_map, cmap=cmap_error, vmin=-error_limit, vmax=error_limit, origin='lower')
    axes[2].set_title(titles[2])
    axes[2].axis('off')
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    filepath = os.path.join(save_path, f'downscaling_gat_cnn_gan_test_sample_{sample_idx}.png')
    plt.savefig(filepath)
    print(f"Visualization saved to {filepath}")
    plt.close()

# --- 主执行流程 ---
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
   
    # 1. 数据加载与处理
    print("Loading datasets...")
    coarse_ds = xr.open_dataset(COARSE_DATA_PATH)
    fine_ds = xr.open_dataset(FINE_DATA_PATH)
    lats = fine_ds['lat'].values
    lons = fine_ds['lon'].values
    

    fine_data = fine_ds[FINE_VAR_NAME].transpose('time', 'lat', 'lon').values / 1_000_000.0
    coarse_ds['SWGDN'] = coarse_ds['SWGDN'] / 1_000_000.0
    coarse_data = coarse_ds[COARSE_VARS].to_array().values.transpose(1, 2, 3, 0)
    
    # 对数据进行归一化
    scaler_x = MinMaxScaler(feature_range=(-1, 1))
    scaler_y = MinMaxScaler(feature_range=(-1, 1))
    coarse_data_scaled = scaler_x.fit_transform(coarse_data.reshape(-1, coarse_data.shape[-1])).reshape(coarse_data.shape)
    fine_data_scaled = scaler_y.fit_transform(fine_data.reshape(-1, 1)).reshape(fine_data.shape)
    
    # 创建时间序列样本
    X, y = create_downscaling_sequences(coarse_data_scaled, fine_data_scaled, INPUT_STEPS)
    
    dataset = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y))

    total_size = len(dataset)
    train_size = int(0.8 * total_size)
    val_size = int(0.1 * total_size)
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(dataset,
                                                           [train_size, val_size, test_size])
    print(f"Dataset split into: Train={len(train_dataset)}, Validation={len(val_dataset)}, Test={len(test_dataset)}")

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    
    # 获取图结构信息
    H, W = X.shape[2], X.shape[3]
    edge_index = create_grid_edge_index(H, W, device)
      
    # 模型和优化器初始化
    num_coarse_channels = len(COARSE_VARS)
    generator = GAT_CNN_Generator(input_dim=num_coarse_channels).to(device)
    discriminator = ConditionalPatchDiscriminator(input_channels=1, condition_channels=num_coarse_channels).to(device)
    criterion_gan = nn.MSELoss(); criterion_pixel = nn.L1Loss()
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE_G, betas=(B1, B2))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=LEARNING_RATE_D, betas=(B1, B2))

    # --- 训练循环 ---
    print("\n--- Starting GAT-CNN-GAN Training ---")
    best_val_mae = float('inf')

    for epoch in range(EPOCHS):
        generator.train(); discriminator.train()
        for i, (batch_X, batch_y) in enumerate(train_loader):
            real_imgs = batch_y.to(device, non_blocking=True).unsqueeze(1)
            coarse_inputs = batch_X.to(device, non_blocking=True)
            condition = coarse_inputs[:, -1, :, :, :].permute(0, 3, 1, 2)
            patch_size = discriminator(real_imgs, condition).shape
            valid = torch.ones(patch_size, device=device, requires_grad=False)
            fake = torch.zeros(patch_size, device=device, requires_grad=False)
            
            # --- 训练生成器 ---
            optimizer_G.zero_grad()
            generated_imgs = generator(coarse_inputs, edge_index)
            loss_gan_G = criterion_gan(discriminator(generated_imgs, condition), valid)
            loss_pixel_G = criterion_pixel(generated_imgs, real_imgs)
            loss_G = loss_gan_G + LAMBDA_PIXEL * loss_pixel_G
            loss_G.backward()
            optimizer_G.step()

            # --- 训练判别器 ---
            optimizer_D.zero_grad()
            loss_real = criterion_gan(discriminator(real_imgs, condition), valid)
            loss_fake = criterion_gan(discriminator(generated_imgs.detach(), condition), fake)
            loss_D = (loss_real + loss_fake) * 0.5
            loss_D.backward()
            optimizer_D.step()
            
            if i % 100 == 0:
                 print(f"[Epoch {epoch+1}/{EPOCHS}] [Batch {i}/{len(train_loader)}] "
                       f"[D loss: {loss_D.item():.4f}] [G loss: {loss_G.item():.4f}]")

        # --- 验证 ---
        generator.eval()
        val_mae = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                real_imgs = batch_y.to(device)
                coarse_inputs = batch_X.to(device)
                generated_imgs = generator(coarse_inputs, edge_index).squeeze(1)
                val_mae += F.l1_loss(generated_imgs, real_imgs).item()
        
        avg_val_mae = val_mae / len(val_loader)
        print(f"\n----> Epoch {epoch+1} Validation MAE (in [-1, 1] scale): {avg_val_mae:.6f} <----")
        
        if avg_val_mae < best_val_mae:
            best_val_mae = avg_val_mae
            torch.save(generator.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> Validation MAE improved. Generator saved to {MODEL_SAVE_PATH}\n")
    
    print("\n--- Final Evaluation on **Test Set** using Best GAT-CNN Generator ---")
    generator.load_state_dict(torch.load(MODEL_SAVE_PATH)) 
    preds_denorm, trues_denorm = evaluate_model(generator, test_loader, edge_index, scaler_y, device)
   
    print("\nVisualizing results from the test set...")
    for i in range(min(5, len(preds_denorm))):
        visualize_result(preds_denorm, trues_denorm, lats, lons, sample_idx=i)