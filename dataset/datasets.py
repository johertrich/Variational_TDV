"""Dataset implementations, image transforms, and split selection."""

from functools import cache
import json
from pathlib import Path
import subprocess
import urllib.request
import zipfile

from datasets import load_dataset as load_hf_dataset
from deepinv.datasets import BSDS500, CBSD68, Urban100HR
import h5py
from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Subset
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import pil_loader
from torchvision.transforms.v2 import CenterCrop, Compose, Grayscale, ToDtype, ToImage
from tqdm import tqdm


DATA_ROOT = Path(__file__).resolve().parent / "data"
FASTMRI_ROOT = Path("/restricteddata/fodli/datasets/fastMRI/multicoil_val")

# Images in these datasets differ in size and need individual operators.
variable_size_datasets = ("urban", "LSDIR_val", "CBSD68", "BSD68", "fastMRI_val")


class DRUNET(Dataset):
    """DRUNET (GS-Denoiser) image folder.

    Wraps ``torchvision.datasets.ImageFolder``. Without ``min_size``, items are
    ``(image, label)`` tuples. With ``min_size``, only images at least that large
    in both dimensions are kept and each item is the transformed image alone —
    the form consumed by trainset finetuning.
    """

    def __init__(
        self, root=DATA_ROOT / "DRUNET", download=False, transform=None, min_size=None
    ):
        root = Path(root)
        if download and not (root / "all").is_dir():
            script = Path(__file__).resolve().parent / "download_drunet.sh"
            subprocess.run(["bash", str(script), str(root.parent)], check=True)
        root.mkdir(parents=True, exist_ok=True)

        self.dataset = ImageFolder(
            root=str(root),
            loader=pil_loader,
            transform=transform if min_size is None else ToImage(),
        )
        self.transform = transform if min_size is not None else None
        self.indices = None
        if min_size is not None:
            self.indices = []
            for i, (path, _) in enumerate(
                tqdm(self.dataset.samples, desc=f"Filtering images smaller than {min_size}")
            ):
                with Image.open(path) as img:
                    width, height = img.size
                if height >= min_size and width >= min_size:
                    self.indices.append(i)

    def __len__(self):
        return len(self.dataset) if self.indices is None else len(self.indices)

    def __getitem__(self, idx):
        if self.indices is None:
            return self.dataset[idx]
        img, _ = self.dataset[self.indices[idx]]
        if self.transform is not None:
            img = self.transform(img)
        return img


class LSDIR(Dataset):
    def __init__(
        self,
        root,
        download=True,
        transform=None,
        rotate=False,
        split="train",
    ):
        self.root = Path(root)
        self.rotate = rotate
        self.transform = transform
        self.split = split

        self.root.mkdir(parents=True, exist_ok=True)
        complete_file = self.root / f".{split}_download_complete"

        if download and not complete_file.exists():
            snapshot_download(
                repo_id="danjacobellis/LSDIR",
                repo_type="dataset",
                local_dir=str(self.root),
                allow_patterns=[
                    f"data/{self.split}-*.parquet",
                    "README.md",
                ],
            )

            # Only create this after snapshot_download finishes successfully.
            complete_file.write_text("complete\n")

        elif not download and not complete_file.exists():
            raise FileNotFoundError(
                f"LSDIR split '{self.split}' does not exist locally. "
                "Set download=True to download it."
            )

        parquet_files = sorted(self.root.glob(f"data/{split}-*.parquet"))

        if not parquet_files:
            raise RuntimeError(
                f"No LSDIR {split} Parquet files found in {self.root / 'data'}."
            )

        self.dataset = load_hf_dataset(
            "parquet",
            data_files={split: [str(path) for path in parquet_files]},
            split=self.split,
            cache_dir=str(self.root / ".datasets_cache"),
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img = self.dataset[idx]["image"].convert("RGB")
        img = np.array(img) / 255.0

        if self.transform is not None:
            img = self.transform(img)

        if self.rotate and img.shape[-1] > img.shape[-2]:
            img = img.transpose(-2, -1)

        return img


class HFDatasetWrapper(Dataset):
    """Wrap a HuggingFace image dataset (e.g. ``deepinv/drunet_dataset``).

    Applies ``tf`` to each ``["png"]`` image and returns ``(image, 0)`` so items
    match :class:`DRUNET`'s ``(image, label)`` shape.
    """

    def __init__(self, ds, tf):
        self.dataset = ds
        self.transform = tf

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.transform(self.dataset[idx]["png"].convert("RGB")), 0


class LoDoPaB(Dataset):
    def __init__(self, root, download=True, test=False, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.root.mkdir(parents=True, exist_ok=True)
        for number, split in enumerate(("test", "validation"), start=1):
            archive = self.root / f"download{number}.zip"
            if download:
                if not archive.exists():
                    print(f"Downloading LoDoPaB {split} images...")
                    urllib.request.urlretrieve(
                        f"https://zenodo.org/records/3384092/files/ground_truth_{split}.zip",
                        str(archive),
                    )
                if not (self.root / f"ground_truth_{split}_000.hdf5").exists():
                    with zipfile.ZipFile(archive) as zip_ref:
                        zip_ref.extractall(self.root)
            elif not archive.exists():
                raise FileNotFoundError(
                    "Dataset does not exist. Set download=True for downloading it."
                )
        self.test = test
        if test:
            self.length = 128
        else:
            with h5py.File(self.root / "ground_truth_validation_027.hdf5", "r") as f:
                batch = f["data"][()]
            self.length = 128 * 27 + np.sum(np.sum(np.abs(batch), (1, 2)) > 0)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        batch_idx = idx // 128
        img_idx = idx % 128
        if self.test:
            fname = "ground_truth_test_000.hdf5"
        else:
            fname = f"ground_truth_validation_{batch_idx:03d}.hdf5"
        with h5py.File(self.root / fname, "r") as f:
            img = f["data"][img_idx, :, :]
        if self.transform is not None:
            img = self.transform(img)
        return img


class SortedUrban(Dataset):
    def __init__(self, root, transform=None):
        self.root = Path(root)
        self.transform = transform

    def __len__(self):
        return 100

    def __getitem__(self, idx):
        path = self.root / "Urban100_HR" / f"img_{idx + 1:03d}.png"
        x = pil_loader(str(path))
        if self.transform is not None:
            x = self.transform(x)
        return x


class FastMRI(Dataset):
    """fastMRI brain slice dataset.

    Wraps deepinv.datasets.FastMRISliceDataset when local HDF5 files are
    present in ``root`` (or subdirectories), or falls back to
    deepinv.datasets.SimpleFastMRISliceDataset to download the demo slice subset.
    """

    def __init__(
        self,
        root=FASTMRI_ROOT,
        download=True,
        transform=None,
    ):
        from deepinv.datasets import FastMRISliceDataset, SimpleFastMRISliceDataset

        self.root = Path(root)
        self.transform = transform

        if self.root.exists():
            print(f"Loading fastMRI volumes from {self.root}...")
            self.dataset = FastMRISliceDataset(
                root=str(self.root), slice_index="middle"
            )
        else:
            print(f"fastMRI directory {self.root} is missing; using the demo subset.")
            self.dataset = SimpleFastMRISliceDataset(
                root_dir=str(DATA_ROOT / "fastMRI"),
                anatomy="brain",
                train=False,
                train_percent=0.0,
                download=download,
            )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        target = item[0] if isinstance(item, (tuple, list)) else item

        target = target.to(torch.float32)
        if target.dim() == 2:
            target = target.unsqueeze(0)

        if target.shape[0] == 1:
            complex_target = torch.cat([target, torch.zeros_like(target)], dim=0)
        elif target.shape[0] == 2:
            complex_target = target
        else:
            complex_target = target[:2]

        # Use the same normalization for validation and test slices.
        if bool((complex_target[1:2] == 0).all()):
            low, high = complex_target[0:1].amin(), complex_target[0:1].amax()
            if high > low:
                complex_target = torch.cat(
                    ((complex_target[0:1] - low) / (high - low), complex_target[1:2]), dim=0,
                )
        else:
            scale = complex_target.square().sum(dim=0).sqrt().amax()
            if scale > 0:
                complex_target = complex_target / scale

        if self.transform is not None:
            complex_target = self.transform(complex_target)
        return complex_target


class ColorToComplex(Dataset):
    def __init__(self, base_dataset):
        self.dataset = base_dataset
        self.transform = CenterCrop(256)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img = self.transform(self.dataset[idx])
        amplitude = 0.5 * img[0] + 0.5 * img[1]
        phase = ((img[2] + torch.rand(1).to(img)) % 1) * 2 * torch.pi - torch.pi
        img_cplx = amplitude * torch.exp(1j * phase)
        return torch.stack((img_cplx.real, img_cplx.imag), dim=0)


def _transforms(gray, extra=None):
    ops = [ToImage(), ToDtype(torch.float32, scale=True)]
    if gray:
        ops.append(Grayscale())
    if extra is not None:
        ops.append(extra)
    return Compose(ops)


def get_dataset(key, test=False, transform=None, root=None, rotate=False):
    data_root = Path(root) if root is not None else DATA_ROOT
    if key in ("BSDS500_gray", "BSDS500_color"):
        return BSDS500(
            root=str(data_root / "BSDS500"),
            download=True,
            train=not test,
            transform=_transforms(key == "BSDS500_gray", transform),
            rotate=rotate,
        )
    if key in ("BSD68", "BSD68_color"):
        return CBSD68(
            root=str(data_root / "CBSD68"),
            download=True,
            transform=_transforms(key == "BSD68", transform),
        )
    if key == "LoDoPaB":
        return LoDoPaB(
            root=data_root / "LoDoPaB",
            download=True,
            test=test,
            transform=_transforms(False, transform),
        )
    if key in ("LSDIR_val", "LSDIR_val_color"):
        return LSDIR(
            root=data_root / "LSDIR",
            download=True,
            transform=_transforms(key == "LSDIR_val", transform),
            rotate=rotate,
            split="validation",
        )
    if key == "LoDoPaB_val":
        ds = LoDoPaB(
            root=data_root / "LoDoPaB",
            download=True,
            test=False,
            transform=_transforms(False, transform),
        )
        return Subset(ds, range(5))
    if key == "fastMRI_val":
        location = Path(root) if root is not None else FASTMRI_ROOT
        return FastMRI(
            root=location, download=True, transform=_transforms(False, transform)
        )
    raise ValueError(f"Unknown dataset: {key!r}")


@cache
def _splits():
    with Path(__file__).with_name("splits.json").open() as f:
        return json.load(f)


def get_split_dataset(name, split, *, root=None, transform=None, gray=False, num_val=None, val_seed=None):
    """Load a configured split, optionally converting photographs to grayscale.

    ``num_val`` (fastMRI_val only) selects the first ``num_val`` slices of ``val`` followed by
    ``val_extra``, for validation-size ablations; the default keeps ``val`` unchanged.
    With ``val_seed``, the validation slices are instead the first ``num_val`` of a random
    permutation (seeded by ``val_seed``) of all slices outside the configured test split, so the
    sets of one seed are nested and different seeds draw independently. The test split is unchanged.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown dataset split: {split!r}")
    if num_val is not None and name != "fastMRI_val":
        raise ValueError("num_val is only configured for fastMRI_val")
    if val_seed is not None and num_val is None:
        raise ValueError("val_seed requires num_val")
    if name == "fastMRI_val":
        if split == "train":
            raise ValueError("fastMRI_val has no configured training split")
        dataset = get_dataset(name, root=root)
        if len(dataset) < 2:
            raise ValueError("fastMRI evaluation requires at least two slices for val/test splits")
        val = [i for i in _splits()[name]["val"] if 0 <= i < len(dataset)][:len(dataset) - 1]
        if not val:
            raise ValueError("fastMRI_val has no valid validation indices")
        extra = [i for i in _splits()[name].get("val_extra", []) if 0 <= i < len(dataset)]
        # Validation slices never overlap the test split, including the extra ones.
        val_set = set(val) | set(extra)
        if split == "val":
            if val_seed is not None:
                test_set = set(_splits()[name].get("test") or [])
                if not test_set:
                    raise ValueError("val_seed requires a configured fastMRI_val test split")
                pool = [i for i in range(len(dataset)) if i not in test_set]
                if not 0 < num_val <= len(pool):
                    raise ValueError(f"num_val must be in 1..{len(pool)} for fastMRI_val")
                order = np.random.default_rng(val_seed).permutation(pool)
                return Subset(dataset, [int(i) for i in order[:num_val]])
            if num_val is not None:
                pool = val + [i for i in extra if i not in val]
                if not 0 < num_val <= len(pool):
                    raise ValueError(f"num_val must be in 1..{len(pool)} for fastMRI_val")
                return Subset(dataset, pool[:num_val])
            return Subset(dataset, val)
        test_cfg = _splits()[name].get("test")
        if test_cfg:
            test = [i for i in test_cfg if 0 <= i < len(dataset) and i not in val_set]
            return Subset(dataset, test)
        indices = [i for i in range(len(dataset)) if i not in val_set]
        return Subset(dataset, indices)
    if name == "lodopab":
        if split == "val":
            return get_dataset("LoDoPaB_val")
        if split == "test":
            return get_dataset("LoDoPaB", test=True)
        raise ValueError("LoDoPaB has no configured training split")
    if transform:
        transform = Compose([ToImage(), ToDtype(torch.float32, scale=True), transform])
    else:
        transform = Compose([ToImage(), ToDtype(torch.float32, scale=True)])
    if gray or name == "BSD68":
        transform = Compose([transform, Grayscale()])
    if name in ("CBSD68", "BSD68"):
        if split == "test":
            cbsd = CBSD68(
                download=True, transform=transform, root=str(DATA_ROOT / "CBSD68")
            )
            return Subset(cbsd, _splits()["CBSD68"]["test"])
        # train/val are the BSDS500-val images outside CBSD68, given by filename
        bsds = BSDS500(
            root=str(DATA_ROOT / "BSDS500"),
            download=True,
            splits=["val"],
            transform=transform,
            rotate=True,
        )
        names = [Path(p).name for p in bsds.file_list]
        return Subset(bsds, [names.index(fn) for fn in _splits()["CBSD68"][split]])
    if name == "urban":
        Urban100HR(root=str(DATA_ROOT / "Urban100"), download=True)
        dataset = SortedUrban(root=DATA_ROOT / "Urban100", transform=transform)
        indices = [int(Path(fn).stem[4:]) - 1 for fn in _splits()["urban"][split]]
        return Subset(dataset, indices)
    if name == "LSDIR_val":
        dataset = LSDIR(
            root=DATA_ROOT / "LSDIR",
            download=True,
            transform=transform,
            split="validation",
        )
        return Subset(dataset, _splits()["LSDIR_val"][split])
    path = DATA_ROOT / f"{name}_{split}.npy"
    if path.exists():
        print(f"Loading {name} ({split}) from numpy file.")
        images = torch.from_numpy(np.load(path))
        return Grayscale()(images) if gray else images
    raise ValueError(f"dataset '{name}' ({split}) does not exist")


class ImageNet(Dataset):
    def __init__(self, split="test", root=DATA_ROOT / "ImageNet", transform=None):
        root = Path(root)
        if split == "val":
            entries = (root / "imagenet_10k.txt").read_text().splitlines()[::10][:10]
        elif split == "test":
            entries = (root / "dgp_top1k.txt").read_text().splitlines()
        else:
            raise ValueError(f"Unknown ImageNet split: {split!r}")
        self.files = [root / "val" / Path(line.split()[0]).name for line in entries if line.strip()]
        self.transform = _transforms(False, transform)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # Same center_crop_arr preprocessing as DEFT's datasets/imagenet.py.
        image = pil_loader(str(self.files[idx]))
        while min(image.size) >= 2 * 256:
            image = image.resize(
                tuple(size // 2 for size in image.size), resample=Image.Resampling.BOX
            )
        scale = 256 / min(image.size)
        image = image.resize(
            tuple(round(size * scale) for size in image.size),
            resample=Image.Resampling.BICUBIC,
        )
        image = np.array(image)
        top, left = (image.shape[0] - 256) // 2, (image.shape[1] - 256) // 2
        return self.transform(image[top:top + 256, left:left + 256])
