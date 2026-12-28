"""Run diagnostics and physical-time output assembly."""
from pathlib import Path
import numpy as np
from .fields import collect,export


def plot_residuals(directory, transient):
    """
    Plot momentum and continuity defects on a shared logarithmic axis.

    Parameters:
    -----------
    directory : Path
        Run directory containing history.csv.
    transient : bool
        Select physical seconds or steady sweep number.

    Returns:
    --------
    None. Writes residuals.png from every accepted CSV row.
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    history = np.genfromtxt(directory/'history.csv',delimiter=',',names=True,ndmin=1)
    fig = Figure(figsize=(10,7),layout='constrained')
    FigureCanvasAgg(fig)
    axis = fig.subplots()
    x = history['time_s' if transient else 'iteration']
    for key,label in [('u',r'$u$ momentum'),('v',r'$v$ momentum'),
                      ('predicted_div',r'Continuity before projection $\nabla\cdot\mathbf{U}^{*}$')]:
        # Apply the floor only for display on the logarithmic axis.
        axis.semilogy(x,np.maximum(history[key],1e-16),label=label,
                      marker='o' if x.size<20 else None)
    axis.legend()
    axis.grid(True,which='both',alpha=.25)
    axis.set(ylabel=r'Scaled residual $R_{\infty}$',
             xlabel=r'$t\ [\mathrm{s}]$' if transient else r'Iteration $k$')
    fig.suptitle('PISO final-stage residuals' if transient else 'Steady equation residuals')
    fig.savefig(directory/'residuals.png',dpi=180)


def assemble_outputs(directory,mesh,case):
    """
    Validate and reconstruct all saved MPI blocks, then remove temporary files.

    Parameters:
    -----------
    directory : Path
        Fresh output directory containing completed worker files.
    mesh, case : Mesh, dict
        Grid geometry and run controls.

    Returns:
    --------
    dict, final (nx,ny) cell fields and the two sets of shared face flows.
    """
    ranks = case['compute']['ranks']
    density = case['fluid']['density']
    transient = case['numerics']['coupling']=='piso'
    frames = []
    if transient:
        t = case['time']
        steps = list(range(t['save_interval'],t['steps'],t['save_interval']))+[t['steps']]
    else:
        steps = [0]

    # Convert each complete dump before releasing the binary transport files.
    for step in steps:
        folder = directory if step == steps[-1] else directory/f'step_{step}'
        print(f'----> Assembling {ranks} blocks in {folder.name}',flush=True)
        fields = collect(folder,mesh,ranks,density,case)
        export(folder,mesh,fields)
        if transient:
            source = (folder/'solution.vti').relative_to(directory).as_posix()
            frames.append(f'<DataSet timestep="{step*t["dt"]:.16g}" file="{source}"/>')
        if folder != directory:
            for rank in range(ranks):
                (folder/f'block_{rank}.bin').unlink()
    if transient:
        (directory/'flow.pvd').write_text('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">'
                                           '<Collection>'+''.join(frames)+'</Collection></VTKFile>')
    return fields
