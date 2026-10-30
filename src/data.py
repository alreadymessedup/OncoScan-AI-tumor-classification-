from torchvision import datasets, transforms
from torch.utils.data import DataLoader

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tfm = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_tfm = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def get_loaders(root, bs=32, workers=4):
    """Expects root/{train,val,test}/<class_name>/*.jpg"""
    tr = datasets.ImageFolder(f"{root}/train", train_tfm)
    va = datasets.ImageFolder(f"{root}/val", eval_tfm)
    te = datasets.ImageFolder(f"{root}/test", eval_tfm)
    mk = lambda ds, sh: DataLoader(ds, bs, shuffle=sh, num_workers=workers)
    return mk(tr, True), mk(va, False), mk(te, False), tr.classes, tr
