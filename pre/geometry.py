"""Extract a foreground silhouette and rasterize it on the physical FV grid."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


def foreground(path,method='auto',threshold=0.5):
    """
    Select the largest connected foreground object in an oriented image.

    Parameters:
    -----------
    path : Path
        Local photograph or silhouette. EXIF rotation is applied before segmentation.
    method : str
        auto, alpha, vision, background, dark or light.
    threshold : float
        Normalized intensity, opacity or color distance in (0,1).

    Returns:
    --------
    PIL.Image, cropped binary silhouette with the top image row first.
    """
    return extract_subject(path,method,threshold)[0]


def extract_subject(path,method,threshold):
    """
    Segment the oriented source once for both the mesh and physical plots.

    Parameters:
    -----------
    path, method, threshold : Path, str, float
        Local input and segmentation settings as in foreground.

    Returns:
    --------
    PIL images, binary foreground and RGBA subject in identical pixel bounds.
    """
    if not Path(path).is_file():
        raise ValueError(f'Image file does not exist: {path}')
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGBA')
    alpha = np.asarray(image.getchannel('A'))
    if method=='auto':
        if alpha.min()<255*threshold:
            method='alpha'
        else:
            method='vision' if sys.platform=='darwin' else 'background'

    if method=='vision':
        # Run Vision once on the host before spawning any MPI processes.
        if sys.platform!='darwin':
            raise ValueError('Vision needs macOS 14+. Use a transparent PNG with alpha instead.')
        with TemporaryDirectory() as work:
            photo,mask = Path(work)/'input.png',Path(work)/'mask.png'
            image.convert('RGB').save(photo)
            job = subprocess.run(['swift',str(Path(__file__).with_name('foreground.swift')),str(photo),str(mask)],
                                 capture_output=True,text=True)
            if job.returncode:
                raise ValueError('Vision segmentation failed. Try an alpha cutout. '+(job.stdout+job.stderr)[-500:])
            with Image.open(mask) as detected:
                score = np.asarray(detected.convert('L'))/255.
    elif method=='alpha':
        score = alpha/255.
    elif method=='background':
        # Estimate the backdrop from all four edges. Suppress weak color changes.
        rgb = np.asarray(image.convert('RGB'),dtype=np.float32)/255.
        border = np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
        score = np.max(abs(rgb-np.median(border,axis=0)),axis=2)
    elif method in ('dark','light'):
        score = np.asarray(image.convert('L'))/255.
        if method=='dark':
            score = 1.-score
    else:
        raise ValueError('Select auto, vision, alpha, background, dark or light')

    # Retain the dominant component and fill enclosed holes: a sealed fluid
    # pocket would introduce another independent pressure reference.
    labels,count = ndimage.label(score>=threshold)
    if not count or np.all(labels):
        raise ValueError('No distinct subject. Check threshold, transparency and background.')
    largest = np.bincount(labels.ravel())[1:].argmax()+1
    selected = Image.fromarray(ndimage.binary_fill_holes(labels==largest))
    bounds = selected.getbbox()
    subject = image.crop(bounds)
    clipped = selected.crop(bounds)
    # Exclude the source background even where a sealed hole becomes solid.
    subject.putalpha(Image.fromarray(np.where((labels==largest),alpha,0).astype(np.uint8)).crop(bounds))
    return clipped,subject



def image_mask(path,mesh,height,method='auto',threshold=.5,x_start=None):
    """
    Position the subject in a channel while preserving its physical aspect ratio.

    Parameters:
    -----------
    path, method, threshold : Path, str, float
        Source and segmentation controls passed to foreground.
    mesh : Mesh
        Physical domain and Cartesian spacings [m].
    height : float
        Requested solid height [m].

    x_start : float or None
        Distance [m] from inlet to the first resolved solid face. Center if omitted.

    Returns:
    --------
    bool array (nx,ny). True denotes a stationary solid. Origin at lower left.
    """
    shape,subject = extract_subject(path,method,threshold)
    ny = round(height/mesh.dy)
    nx = round(height*shape.width/(shape.height*mesh.dx))
    if not (3<=nx<=mesh.nx-4 and 3<=ny<=mesh.ny-4):
        raise ValueError('Resolve the obstacle with at least 3 cells per axis and two fluid cells on every side')
    # Area-average before thresholding. Top image rows become the highest y indices.
    pixels = shape.convert('L').resize((nx,ny),Image.Resampling.BOX)
    cells = np.asarray(pixels)[::-1,:].T>=128
    if ndimage.label(cells)[1]!=1:
        raise ValueError('Grid splits or erases the subject. Refine dx and dy or simplify the silhouette.')
    # First rasterize, then locate the upstream solid face. Thin leading
    # pixels may disappear under the coverage test on a coarse grid.
    cells = ndimage.binary_fill_holes(cells)
    x,y = np.where(cells)
    if np.ptp(x)<2 or np.ptp(y)<2:
        raise ValueError('Resolved silhouette is too small. Refine the mesh.')
    i,j = (mesh.nx-nx)//2,(mesh.ny-ny)//2
    if x_start is not None:
        if type(x_start) not in (int,float) or not np.isfinite(x_start):
            raise ValueError('image.x_start must be a finite distance in metres')
        first,last = 2*mesh.dx,(mesh.nx-3-int(np.ptp(x)))*mesh.dx
        if not first<=x_start<=last:
            raise ValueError(f'image.x_start must be within [{first:g}, {last:g}] m for two fluid cells on each side')
        i = round(x_start/mesh.dx)-x.min()
    solid = np.zeros((mesh.nx,mesh.ny),dtype=bool)
    solid[i+x,j+y] = True

    # Keep photographic details at the original resolution. Map the crop
    # to the same face coordinates and clip against the final staircase.
    stencil = Image.fromarray(cells.T[::-1])
    inside = stencil.resize(subject.size,Image.Resampling.NEAREST)
    subject.putalpha(Image.fromarray(np.where(np.asarray(inside),np.asarray(subject.getchannel('A')),0).astype(np.uint8)))
    extent = (i*mesh.dx,(i+nx)*mesh.dx,j*mesh.dy,(j+ny)*mesh.dy)
    mesh.subject = (subject,extent)
    return solid


def preview(mesh,directory):
    """
    Save the exact computational mask and a physical-scale human preview.

    Parameters:
    -----------
    mesh : Mesh
        Cell-centered solid mask (nx,ny) and spacings in metres.
    directory : Path
        Existing preprocessing or run folder.

    Returns:
    --------
    None. Write one byte per cell in native [x,y] order and a top-down PNG.
    """
    mesh.subject[0].save(directory/'subject.png')
    mesh.solid.astype(np.uint8).tofile(directory/'solid.bin')
    width = round(1200*mesh.length_x/max(mesh.length_x,mesh.length_y))
    height = round(1200*mesh.length_y/max(mesh.length_x,mesh.length_y))
    picture = Image.fromarray(~mesh.solid.T[::-1])
    picture.resize((max(1,width),max(1,height)),Image.Resampling.NEAREST).save(directory/'geometry.png')


if __name__=='__main__':
    import argparse
    from .case import read_case
    parser = argparse.ArgumentParser(description='Inspect a solid image before running MPI')
    parser.add_argument('case',type=Path)
    args = parser.parse_args()
    case,mesh,_ = read_case(args.case)
    if 'image' not in case:
        parser.error('Select a TOML with [image]')
    output = Path(case['output']['directory'])/'preview'
    output.mkdir(parents=True,exist_ok=True)
    preview(mesh,output)
    print(f'{mesh.solid.sum()} solid cells. Preview: {(output/"geometry.png").resolve()}')
