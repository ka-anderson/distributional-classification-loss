from typing import List
import pandas as pd
import torch
from torchvision.transforms.functional import resize
from matplotlib import pyplot as plt
from os.path import join

def read_pd_markdown(path):
    # https://stackoverflow.com/questions/60154404/is-there-the-equivalent-of-to-markdown-to-read-data
    df = pd.read_table(path, sep="|", header=0, index_col=1, skipinitialspace=True).dropna(axis=1, how='all').iloc[1:] 
    df.columns = df.columns.str.rstrip()
    df.columns = df.columns.str.lstrip()
    df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

    df = df.apply(pd.to_numeric, errors='ignore')

    return df


def torch_to_numpy_image(torch_image:torch.Tensor, normalize=False, size:List[int]|None=None):
    '''
    move an image to the cpu and switch the channel dim, so that we get the default numpy structure (w, h, c)
    '''
    if normalize:
        img_min, img_max = torch.min(torch_image), torch.max(torch_image)
        torch_image = (torch_image - img_min) / (img_max - img_min)

    if size:
        torch_image = resize(torch_image, size)

    if len(torch_image.shape) == 3:
        return torch_image.detach().cpu().permute(1, 2, 0).numpy()
    else:
        return torch_image.detach().cpu().permute(0, 2, 3, 1).numpy()


def plot_image_grid(images, ncols, nrows, output_path=None, figsize=None, norm_min=0, norm_max=1, pretty_plots=False):
    '''
    * figsize (optional): (width, height), default (ncols*image_width/dpi, nrows*image_height/dpi)
    '''
    def show_img_in_ax(img, ax, title=None):
        img = (img - norm_min) / (norm_max - norm_min)

        ax.imshow(img)
        ax.set_xticklabels([])
        ax.set_yticklabels([])

        if not pretty_plots and title != None:
            ax.set_title(title, fontsize=6)
        if pretty_plots:
            ax.set_axis_off()

    if figsize == None:
        figsize = (ncols, nrows)

    image_height, image_width, _ = next(iter(images.values())).shape if isinstance(images, dict) else images[0].shape
    dpi = 20
    figsize = (ncols * image_width / dpi, nrows * image_height / dpi)

    _, axs = plt.subplots(nrows, ncols, figsize=figsize)
    axs = axs.flatten()

    if isinstance(images, dict):
        for (id, img), ax in zip(images.items(), axs):
            show_img_in_ax(img, ax, id)
    else:
        for img, ax in zip(images, axs):
            show_img_in_ax(img, ax)

    if pretty_plots:
        plt.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
    else:
        plt.subplots_adjust(wspace=0, hspace=.5)
        plt.tight_layout()

    plt.show()
    if output_path != None:
        plt.savefig(join(output_path))
        print(join(output_path))