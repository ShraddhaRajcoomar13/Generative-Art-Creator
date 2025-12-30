import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.utils import save_image
import gradio as gr
import numpy as np
from PIL import Image
import os
from pathlib import Path
import json
from datetime import datetime

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class Generator(nn.Module):
    """Generator network for creating abstract art from noise"""
    def __init__(self, latent_dim=100, img_channels=3, img_size=128):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.init_size = img_size // 16  # 8 for 128x128
        
        # Linear layer to start
        self.fc = nn.Linear(latent_dim, 512 * self.init_size * self.init_size)
        
        # Convolutional layers
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(512, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, img_channels, 3, stride=1, padding=1),
            nn.Tanh()
        )
    
    def forward(self, z):
        out = self.fc(z)
        out = out.view(out.shape[0], 512, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img

class Discriminator(nn.Module):
    """Discriminator network to distinguish real from generated art"""
    def __init__(self, img_channels=3, img_size=128):
        super(Discriminator, self).__init__()
        
        def discriminator_block(in_filters, out_filters, bn=True):
            block = [nn.Conv2d(in_filters, out_filters, 3, 2, 1)]
            if bn:
                block.append(nn.BatchNorm2d(out_filters))
            block.append(nn.LeakyReLU(0.2, inplace=True))
            block.append(nn.Dropout2d(0.25))
            return block
        
        self.model = nn.Sequential(
            *discriminator_block(img_channels, 64, bn=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
        )
        
        # Calculate output size
        ds_size = img_size // 2 ** 4
        self.adv_layer = nn.Sequential(
            nn.Linear(512 * ds_size * ds_size, 1),
            nn.Sigmoid()
        )
    
    def forward(self, img):
        out = self.model(img)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        return validity

class AbstractArtDataset(Dataset):
    """Dataset for generating abstract art patterns"""
    def __init__(self, num_samples=1000, img_size=128):
        self.num_samples = num_samples
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Generate synthetic abstract art patterns
        img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        
        # Random colors and patterns
        num_shapes = np.random.randint(5, 15)
        for _ in range(num_shapes):
            color = np.random.randint(0, 256, 3)
            x, y = np.random.randint(0, self.img_size, 2)
            size = np.random.randint(10, 50)
            
            # Random shape type
            shape_type = np.random.choice(['circle', 'rectangle', 'gradient'])
            
            if shape_type == 'circle':
                y_grid, x_grid = np.ogrid[:self.img_size, :self.img_size]
                mask = (x_grid - x)**2 + (y_grid - y)**2 <= size**2
                img[mask] = color
            elif shape_type == 'rectangle':
                x1, y1 = max(0, x - size), max(0, y - size)
                x2, y2 = min(self.img_size, x + size), min(self.img_size, y + size)
                img[y1:y2, x1:x2] = color
            else:
                # Gradient
                for i in range(self.img_size):
                    for j in range(self.img_size):
                        dist = np.sqrt((i - x)**2 + (j - y)**2)
                        if dist < size:
                            blend = 1 - (dist / size)
                            img[i, j] = (img[i, j] * (1 - blend) + color * blend).astype(np.uint8)
        
        img_pil = Image.fromarray(img)
        return self.transform(img_pil)

class GANTrainer:
    """Trainer class for the GAN"""
    def __init__(self, latent_dim=100, img_size=128, device='cpu'):
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.device = device
        
        # Initialize models
        self.generator = Generator(latent_dim, img_size=img_size).to(device)
        self.discriminator = Discriminator(img_size=img_size).to(device)
        
        # Loss and optimizers
        self.adversarial_loss = nn.BCELoss()
        self.optimizer_G = optim.Adam(self.generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        self.optimizer_D = optim.Adam(self.discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        
        # Create directories
        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.samples_dir = Path("generated_samples")
        self.samples_dir.mkdir(exist_ok=True)
    
    def train(self, dataloader, epochs=100, sample_interval=10):
        """Train the GAN"""
        print(f"Training on {self.device}")
        
        for epoch in range(epochs):
            for i, real_imgs in enumerate(dataloader):
                batch_size = real_imgs.size(0)
                real_imgs = real_imgs.to(self.device)
                
                # Adversarial ground truths
                valid = torch.ones(batch_size, 1, device=self.device)
                fake = torch.zeros(batch_size, 1, device=self.device)
                
                # Train Generator
                self.optimizer_G.zero_grad()
                z = torch.randn(batch_size, self.latent_dim, device=self.device)
                gen_imgs = self.generator(z)
                g_loss = self.adversarial_loss(self.discriminator(gen_imgs), valid)
                g_loss.backward()
                self.optimizer_G.step()
                
                # Train Discriminator
                self.optimizer_D.zero_grad()
                real_loss = self.adversarial_loss(self.discriminator(real_imgs), valid)
                fake_loss = self.adversarial_loss(self.discriminator(gen_imgs.detach()), fake)
                d_loss = (real_loss + fake_loss) / 2
                d_loss.backward()
                self.optimizer_D.step()
                
                if i % 50 == 0:
                    print(f"[Epoch {epoch}/{epochs}] [Batch {i}/{len(dataloader)}] "
                          f"[D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")
            
            # Save samples
            if epoch % sample_interval == 0:
                self.save_sample(epoch)
        
        # Save final model
        self.save_model("final_model.pth")
        print("Training complete!")
    
    def save_sample(self, epoch):
        """Save generated samples"""
        self.generator.eval()
        with torch.no_grad():
            z = torch.randn(16, self.latent_dim, device=self.device)
            gen_imgs = self.generator(z)
            save_image(gen_imgs, self.samples_dir / f"epoch_{epoch}.png", 
                      nrow=4, normalize=True)
        self.generator.train()
    
    def save_model(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'generator': self.generator.state_dict(),
            'discriminator': self.discriminator.state_dict(),
            'optimizer_G': self.optimizer_G.state_dict(),
            'optimizer_D': self.optimizer_D.state_dict(),
            'config': {
                'latent_dim': self.latent_dim,
                'img_size': self.img_size
            }
        }
        torch.save(checkpoint, self.checkpoint_dir / filename)
        print(f"Model saved to {self.checkpoint_dir / filename}")
    
    def load_model(self, filename):
        """Load model checkpoint"""
        checkpoint = torch.load(self.checkpoint_dir / filename, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator'])
        self.discriminator.load_state_dict(checkpoint['discriminator'])
        print(f"Model loaded from {self.checkpoint_dir / filename}")

class GradioInterface:
    """Gradio web interface for the art generator"""
    def __init__(self, generator, latent_dim=100, device='cpu'):
        self.generator = generator
        self.latent_dim = latent_dim
        self.device = device
        self.generator.eval()
        self.output_dir = Path("user_generated")
        self.output_dir.mkdir(exist_ok=True)
    
    def generate_art(self, num_images=1, seed=None, temperature=1.0):
        """Generate art from random noise"""
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        with torch.no_grad():
            z = torch.randn(num_images, self.latent_dim, device=self.device) * temperature
            gen_imgs = self.generator(z)
            
            # Convert to PIL images
            gen_imgs = (gen_imgs + 1) / 2  # Denormalize from [-1, 1] to [0, 1]
            images = []
            
            for i in range(num_images):
                img_np = gen_imgs[i].cpu().permute(1, 2, 0).numpy()
                img_np = (img_np * 255).astype(np.uint8)
                img_pil = Image.fromarray(img_np)
                
                # Save image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = self.output_dir / f"art_{timestamp}_{i}.png"
                img_pil.save(filename)
                images.append(img_pil)
            
            return images[0] if num_images == 1 else images
    
    def launch(self):
        """Launch Gradio interface"""
        with gr.Blocks(title="Generative Art Creator") as demo:
            gr.Markdown("# 🎨 Generative Art Creator")
            gr.Markdown("Generate unique abstract art using a trained GAN. Adjust parameters to create different styles.")
            
            with gr.Row():
                with gr.Column():
                    num_images = gr.Slider(1, 4, value=1, step=1, label="Number of Images")
                    seed = gr.Number(label="Seed (optional, for reproducibility)", value=None, precision=0)
                    temperature = gr.Slider(0.1, 2.0, value=1.0, step=0.1, 
                                          label="Temperature (creativity level)")
                    generate_btn = gr.Button("Generate Art", variant="primary")
                    
                with gr.Column():
                    output_gallery = gr.Gallery(label="Generated Art", columns=2, height=400)
            
            gr.Markdown("### Tips:")
            gr.Markdown("- Use the same seed to reproduce results")
            gr.Markdown("- Higher temperature = more creative/random output")
            gr.Markdown("- Generated images are automatically saved to `user_generated/` folder")
            
            generate_btn.click(
                fn=self.generate_art,
                inputs=[num_images, seed, temperature],
                outputs=output_gallery
            )
            
            # Examples
            gr.Examples(
                examples=[
                    [1, 42, 1.0],
                    [2, 123, 1.5],
                    [4, 999, 0.8],
                ],
                inputs=[num_images, seed, temperature],
            )
        
        demo.launch(share=False)

def main():
    """Main function to train or run the interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generative Art Creator")
    parser.add_argument("--mode", choices=["train", "generate"], default="generate",
                       help="Mode: train the GAN or generate art")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent dimension size")
    parser.add_argument("--img-size", type=int, default=128, help="Image size")
    parser.add_argument("--model", type=str, default="final_model.pth", help="Model checkpoint file")
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if args.mode == "train":
        # Create dataset and dataloader
        dataset = AbstractArtDataset(num_samples=5000, img_size=args.img_size)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
        
        # Train the GAN
        trainer = GANTrainer(latent_dim=args.latent_dim, img_size=args.img_size, device=device)
        trainer.train(dataloader, epochs=args.epochs)
        
    else:  # generate mode
        # Load model and launch interface
        trainer = GANTrainer(latent_dim=args.latent_dim, img_size=args.img_size, device=device)
        
        # Try to load existing model
        checkpoint_path = Path("checkpoints") / args.model
        if checkpoint_path.exists():
            trainer.load_model(args.model)
        else:
            print("No trained model found. Training a quick model with 20 epochs...")
            dataset = AbstractArtDataset(num_samples=1000, img_size=args.img_size)
            dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
            trainer.train(dataloader, epochs=20)
        
        # Launch Gradio interface
        interface = GradioInterface(trainer.generator, latent_dim=args.latent_dim, device=device)
        interface.launch()

if __name__ == "__main__":
    main()