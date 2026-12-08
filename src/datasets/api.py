"""
Dataset constants and loaders shared by the evaluation modules.
"""

import os

import torchvision.datasets

DOMAINBED_DATASETS = {
    "pacs": {
        "domains": ["photo", "art_painting", "cartoon", "sketch"],
        "num_classes": 7,
        "subdir": "PACS",
    },
    "vlcs": {
        "domains": ["Caltech101", "LabelMe", "SUN09", "VOCPascal2007"],
        "num_classes": 5,
        "subdir": "VLCS",
    },
    "officehome": {
        "domains": ["Art", "Clipart", "Product", "Real_World"],
        "num_classes": 65,
        "subdir": "OfficeHome",
    },
    "terraincognita": {
        "domains": ["location_38", "location_43", "location_46", "location_100"],
        "num_classes": 10,
        "subdir": "terra_incognita",
    },
}


IMAGENET_C_CORRUPTION_TYPES = [
    # Original 15 corruptions
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
    # Extra corruptions
    "speckle_noise",
    "gaussian_blur",
    "spatter",
    "saturate",
]


def fetch_domainbed_datasets(dataset, root=None, transform=None):
    r"""
    Fetch per-domain datasets for a DomainBed benchmark.

    Parameters
    ----------
    dataset : str
        Name of the DomainBed dataset (pacs, vlcs, officehome, terraincognita).
    root : str, optional
        Root directory for datasets.
    transform : callable, optional
        Transform to apply to images.

    Returns
    -------
    domain_datasets : dict
        Mapping from domain name to ImageFolder dataset.
    """
    dataset_key = dataset.lower().replace("-", "").replace("_", "").replace(" ", "")
    if dataset_key not in DOMAINBED_DATASETS:
        raise ValueError(
            f"Unrecognised DomainBed dataset: {dataset}. " f"Valid options: {list(DOMAINBED_DATASETS.keys())}"
        )
    info = DOMAINBED_DATASETS[dataset_key]
    if not root:
        root = "~/datasets"
    root = os.path.expanduser(root)
    base_path = os.path.join(root, info["subdir"])

    domain_datasets = {}
    for domain in info["domains"]:
        domain_path = os.path.join(base_path, domain)
        domain_datasets[domain] = torchvision.datasets.ImageFolder(domain_path, transform=transform)
    return domain_datasets
