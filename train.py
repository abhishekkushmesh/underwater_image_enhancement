import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import UnderwaterDataset
from model import GeneratorFunieGAN

def train():
    # Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Hyperparameters
    num_epochs = 1
    batch_size = 8
    learning_rate = 1e-4
    
    # Path inside Desktop/UWIE exactly since user runs in it
    dataset_path = 'EUVP/Paired'
    
    if not os.path.exists(dataset_path):
        print(f"Warning: the dataset path '{dataset_path}' does not exist.")
        print("Please ensure EUVP is extracted in your working directory.")
        return

    # Prepare Dataset & DataLoader
    train_dataset = UnderwaterDataset(root_dir=dataset_path, subset='underwater_dark')
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # Initialize Model, Loss, Optimizer
    model = GeneratorFunieGAN(in_channels=3, out_channels=3).to(device)
    
    # Combined Loss: High L1 weight for pixel fidelity + Perceptual might be better but let's stick to L1 + MSE for simplicity
    criterion_l1 = nn.L1Loss()
    criterion_mse = nn.MSELoss()
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    print(f"Starting training for {num_epochs} epochs with {len(train_dataset)} pairs...")
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        
        for batch_idx, (distorted, enhanced) in enumerate(train_loader):
            distorted = distorted.to(device)
            enhanced = enhanced.to(device)
            
            # Forward Pass
            outputs = model(distorted)
            
            # Calculate Loss (weighted combination)
            loss_l1 = criterion_l1(outputs, enhanced)
            loss_mse = criterion_mse(outputs, enhanced)
            loss = loss_l1 + 0.5 * loss_mse
            
            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # Print batch stat every so often
            if (batch_idx + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
        
        avg_loss = epoch_loss / len(train_loader)
        print(f'--- Epoch [{epoch+1}/{num_epochs}] Average Loss: {avg_loss:.4f} ---')
        
        # Save Model Checkpoint
        torch.save(model.state_dict(), f'unet_underwater.pth')
        print("Saved updated model checkpoint.")

if __name__ == '__main__':
    train()
