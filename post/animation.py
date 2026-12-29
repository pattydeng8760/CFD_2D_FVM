"""Stream saved PISO states to GIFs and MP4s with time-independent color scales."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import numpy as np
from .fields import X_LABEL,Y_LABEL,VELOCITY,PRESSURE,figure_size,overlay,draw_subject


def export_mp4(source):
    """Convert a GIF to H.264, preserving frame timing and padding odd dimensions."""
    encoder = shutil.which('ffmpeg')
    if not encoder:
        print('----> MP4 skipped. Install FFmpeg with libx264 and add it to PATH.')
        return
    destination = source.with_suffix('.mp4')
    with TemporaryDirectory(dir=source.parent) as work:
        video = Path(work)/destination.name
        subprocess.run([encoder,'-v','error','-ignore_loop','1','-min_delay','1',
                        '-i',str(source),'-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2',
                        '-c:v','libx264','-crf','16','-pix_fmt','yuv420p',
                        '-movflags','+faststart',str(video)],check=True)
        video.replace(destination)
    print(f'----> Saved {destination}')


def animate(directory,mesh,controls):
    """
    Render vectors, streamlines and pressure from each saved physical step.

    Parameters:
    -----------
    directory : Path
        Run folder with final fields.npz and intermediate step folders.
    mesh : Mesh
        Uniform Cartesian cell locations in metres.
    controls : dict
        Time and output controls including dump spacing and GIF frame rate.

    Returns:
    --------
    None. Publish three GIF and MP4 pairs in animations after all frames succeed.
    """
    from matplotlib import colormaps
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image,GifImagePlugin

    t = controls['time']
    steps = list(range(t['save_interval'],t['steps'],t['save_interval']))+[t['steps']]
    paths = [directory/f'step_{step}'/'fields.npz' for step in steps[:-1]]
    paths.append(directory/'fields.npz')
    delay = round(100/controls['output']['gif_fps'])*10

    # Scan saved states once so identical colors denote identical SI values throughout.
    maximum = bound = 0.
    for path in paths:
        with np.load(path) as data:
            fluid = ~data['solid'] if 'solid' in data else np.s_[:]
            maximum = max(maximum,np.hypot(data['u'],data['v'])[fluid].max())
            bound = max(bound,abs(data['pressure'][fluid]).max())
    maximum = maximum or 1.
    bound = bound or 1.
    x = (np.arange(mesh.nx)+.5)*mesh.dx
    y = (np.arange(mesh.ny)+.5)*mesh.dy
    extent = (0,mesh.nx*mesh.dx,0,mesh.ny*mesh.dy)
    # Keep a single raster canvas in memory and write frames directly to disk.
    folder = directory/'animations'
    folder.mkdir(exist_ok=True)
    fig = Figure(figsize=figure_size(mesh),dpi=110,layout="constrained")
    canvas = FigureCanvasAgg(fig)
    with TemporaryDirectory(dir=folder) as work:
        for name in ('velocity','streamlines','pressure'):
            # Reserve 192 field colors even when most cells have nearly equal values.
            # The remaining 64 shades preserve text, arrows and streamline edges.
            cmap = colormaps['RdBu_r' if name=='pressure' else 'seismic'].resampled(192)
            colors = cmap(np.arange(192),bytes=True)[:,:3]
            gray = np.repeat(np.linspace(0,255,64,dtype=np.uint8)[:,None],3,axis=1)
            palette = Image.new('P',(1,1))
            if mesh.subject is not None:
                # Allocate 64 entries to the same foreground in every frame.
                # Keep 160 field colors and 32 gray levels for labels and lines.
                subject = np.asarray(mesh.subject[0])
                rgb = subject[subject[:,:,3]>0,:3]
                samples = Image.fromarray(rgb.reshape(-1,1,3)).quantize(64)
                swatches = np.asarray(samples.getpalette(),dtype=np.uint8).reshape(-1,3)
                colors = np.vstack((cmap(np.linspace(0.,1.,160),bytes=True)[:,:3],swatches[:64]))
                gray = gray[::2].copy()
                gray[-1] = 255
            palette.putpalette(np.vstack((colors,gray)).tobytes())
            target = Path(work)/f'{name}.gif'
            with target.open('wb') as stream:
                for index,(step,path) in enumerate(zip(steps,paths)):
                    with np.load(path) as data:
                        u,v = data['u'].T,data['v'].T
                        fig.clear()
                        ax = fig.subplots()
                        ax.set(xlabel=X_LABEL,ylabel=Y_LABEL,aspect='equal')
                        ax.set_title(f'{name.capitalize()}    Step {step} / {t["steps"]}\n'
                                     rf'$t={step*t["dt"]:.10g}\,\mathrm{{s}}$')
                        if name=='pressure':
                            values,low,high,label = data['pressure'].T,-bound,bound,PRESSURE
                        else:
                            values,low,high,label = np.hypot(u,v),0.,maximum,VELOCITY
                        if 'solid' in data:
                            mask = data['solid'].T
                            values = np.ma.masked_where(mask,values)
                            u,v = np.ma.masked_where(mask,u),np.ma.masked_where(mask,v)
                            ax.set_facecolor('0.75')
                        image = ax.imshow(values,extent=extent,origin='lower',interpolation='nearest',
                                          vmin=low,vmax=high,cmap=cmap)
                        fig.colorbar(image,ax=ax,label=label)
                        overlay(ax,'vectors' if name=='velocity' else name,x,y,u,v,maximum)
                        draw_subject(ax,mesh)
                        canvas.draw()

                        # Encode the palette locally to preserve labels and colorbars.
                        frame = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB').quantize(palette=palette,dither=Image.Dither.NONE)
                        if index==0:
                            header,_ = GifImagePlugin.getheader(frame,info=dict(loop=0))
                            stream.writelines(header)
                        stream.writelines(GifImagePlugin.getdata(frame,duration=delay,include_color_table=index>0))
                stream.write(b';')
            target.replace(folder/target.name)
            print(f'----> Saved {len(steps)} frames at {1000/delay:g} fps to {folder/target.name}')
            export_mp4(folder/target.name)
