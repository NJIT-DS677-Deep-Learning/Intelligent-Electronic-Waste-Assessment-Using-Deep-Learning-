from torchvision import datasets
from torchvision import transforms

DATASET_PATH = "ETID_PATH"

def get_dataset():

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

    dataset = datasets.ImageFolder(
        DATASET_PATH,
        transform=transform
    )

    return dataset
