import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets

def download_data(root, download=True, split="train"):
    data = datasets.StanfordCars(root=root, download=download, split=split)
    return data

full_train = download_data("Stanford Cars/data", True, "train")
test = download_data("Stanford Cars/data", True, "test")
train_size = int(len(full_train) * 0.8)
val_size = int(len(full_train * 0.2))
def random_split(data, train_size, val_size, seed):
    train_row, val_row = random_split(
        data,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )
    return train_row, val_row

class Data(Dataset):
    def __init__(self, dataset, transform):
        super().__init__()
        self.dataset = dataset
        self.transform = transform
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, index):
        image, label = self.dataset[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label

def data_loader(dataset, batch_size, shuffle=True):
    data_loaded = DataLoader(dataset, batch_size, shuffle)
    return data_loaded