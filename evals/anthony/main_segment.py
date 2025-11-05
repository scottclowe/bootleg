import torch.multiprocessing as multiprocessing
from multiprocessing import Queue, Process
from datasets import load_dataset
import random
from torch.utils.data import Dataset, DataLoader
import torch
from torchvision.transforms import (
    Compose,
    ToTensor,
    PILToTensor,
    Normalize,
    CenterCrop,
    RandomHorizontalFlip,
    ColorJitter,
    RandomChoice
)

# custom
from augment import ResizeSmall, gray_scale, Solarization, GaussianBlur
from segmenting import train_model

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class ADE(Dataset):
    def __init__(
        self, split, img_size=518, patch_size=16):

        self.dataset = load_dataset("dankyr/ade20k", split=split)
        self.patch_size = patch_size
        self.split = split
        small_size = img_size

        if split == "train":
            self.transform_img = Compose(
                [   
                    RandomChoice([
                        gray_scale(p=1.0),
                        Solarization(p=1.0),
                        GaussianBlur(p=1.0)
                    ]),
                    ColorJitter(0.3, 0.3, 0.3),
                    ToTensor(),
                    ResizeSmall(small_size, is_annotation=False),
                    CenterCrop((img_size, img_size)),
                    Normalize(mean=torch.tensor(mean), std=torch.tensor(std)),
                ]
            )
        else:
            self.transform_img = Compose(
                [   
                    ToTensor(),
                    ResizeSmall(small_size, is_annotation=False),
                    CenterCrop((img_size, img_size)),
                    Normalize(mean=torch.tensor(mean), std=torch.tensor(std)),
                ]
            )
        self.transform_seg = Compose(
            [   
                PILToTensor(),
                ResizeSmall(img_size, is_annotation=True),
                CenterCrop((img_size, img_size)),
            ]
        )
        self.crop_scale = (0.3, 1.0)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image = self.dataset[index]["image"].convert("RGB")
        segmentation = self.dataset[index]['label']

        # Apply random cropping in training mode (before other transforms)
        if self.split == "train" and random.random() < 0.5:
            # Get original size
            w, h = image.size
            
            # Random crop scale
            scale = random.uniform(self.crop_scale[0], self.crop_scale[1])
            crop_h = int(h * scale)
            crop_w = int(w * scale)
            
            # Random position
            i = random.randint(0, max(0, h - crop_h))
            j = random.randint(0, max(0, w - crop_w))
            
            # Apply same crop to both
            image = image.crop((j, i, j + crop_w, i + crop_h))
            segmentation = segmentation.crop((j, i, j + crop_w, i + crop_h))

        image = self.transform_img(image)
        segmentation = self.transform_seg(segmentation).long()
        segmentation = segmentation - 1  # -1 to 149

        if self.split == "train":
            if random.random() < 0.5:
                image = RandomHorizontalFlip(p=1.0)(image)
                segmentation = RandomHorizontalFlip(p=1.0)(segmentation)

        return (image, segmentation.squeeze(dim=0))
    

def get_ADE(is_train=True, batch_size=32, num_workers=8, img_size=512):
    split = "train" if is_train else "validation"
    dataset = ADE(split, img_size=img_size)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True if is_train else False,
        num_workers=num_workers,
        pin_memory=True,
    )


def main(model_name, lrs):
    max_size = 10
    multiprocessing.set_sharing_strategy("file_system")
    bsz = 16
    train_loader = get_ADE(is_train=True, img_size=512, batch_size=bsz)
    val_loader = get_ADE(is_train=False, img_size=512, batch_size=bsz)
    end_epoch = 100

    queues = []
    processes = []
    config = {}
    config["total_steps"] = int(len(train_loader) * end_epoch)
    config["model_name"] = model_name
    # start processes
    for n in range(2):
        q = Queue(maxsize=max_size)
        p = Process(target=train_model, args=(q, n, config, end_epoch, lrs[n]))
        p.start()
        queues.append(q)
        processes.append(p)

    for epoch in range(end_epoch):
        print(f"From main thread, starting epoch: {epoch}")
        b = 0
        for batch in train_loader:
            for q in queues:
                q.put((batch, "train", epoch))
            b += 1

            if b > 10:
                break

        for q in queues:
            q.put((None, "train", epoch))

        print(f"Starting validation")
        for batch in val_loader:
            for q in queues:
                q.put((batch, "val", epoch))

        for q in queues:
            q.put((None, "val", epoch))

    # finish data_loader
    for q in queues:
        q.put((None, None, epoch))

    # wait until training is done
    for p in processes:
        p.join()
    print("All training done")


if __name__ == "__main__":
    main(model_name="crossmae", lrs=[1e-5, 2e-5])