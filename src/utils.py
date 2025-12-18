import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import logging
from pathlib import Path


def get_dataloader(config, split='train'):
    dataset_name = config['dataset']['name']
    batch_size = config['training']['batch_size']

    if dataset_name == 'cifar10':
        if split == 'train':
            transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])

        dataset = datasets.CIFAR10(
            root=config['dataset'].get('data_dir', './data'),
            train=(split == 'train'),
            download=True,
            transform=transform
        )

    elif dataset_name == 'cifar100':
        if split == 'train':
            transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
            ])

        dataset = datasets.CIFAR100(
            root=config['dataset'].get('data_dir', './data'),
            train=(split == 'train'),
            download=True,
            transform=transform
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=4,
        pin_memory=True
    )
    return loader


def setup_logging(name: str, log_dir: str = 'results/logs'):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'{log_dir}/{name}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(name)


def save_checkpoint(model, optimizer, epoch, accuracy, filename, save_dir='results/final_models'):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': accuracy
    }, f'{save_dir}/{filename}')
    print(f"Checkpoint saved: {save_dir}/{filename}")


def load_checkpoint(model, optimizer, filename, save_dir='results/final_models'):
    checkpoint = torch.load(f'{save_dir}/{filename}')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['accuracy']
