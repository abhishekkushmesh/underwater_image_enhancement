import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class UnderwaterDataset(Dataset):
    def __init__(self, root_dir, subset='underwater_dark', transform=None):
        """
        Args:
            root_dir (string): Directory with all the datasets (e.g., EUVP/Paired/)
            subset (string): Sub-directory name (e.g., underwater_dark)
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.root_dir = root_dir
        self.subset_path = os.path.join(root_dir, subset)
        
        # Paths for distorted and enhanced images
        self.distorted_dir = os.path.join(self.subset_path, 'trainA')
        self.enhanced_dir = os.path.join(self.subset_path, 'trainB')
        
        # Filter only image files
        valid_extensions = ('.png', '.jpg', '.jpeg')
        self.img_names = [f for f in os.listdir(self.distorted_dir) if f.lower().endswith(valid_extensions)]
        
        # Default transforms if none provided
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        
        distorted_path = os.path.join(self.distorted_dir, img_name)
        enhanced_path = os.path.join(self.enhanced_dir, img_name)
        
        # Load images
        distorted_img = Image.open(distorted_path).convert('RGB')
        enhanced_img = Image.open(enhanced_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            distorted_img = self.transform(distorted_img)
            enhanced_img = self.transform(enhanced_img)
            
        return distorted_img, enhanced_img
