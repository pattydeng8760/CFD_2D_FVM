"""Reconstruct Cartesian fields after MPI has released its local data."""
import numpy as np


def collect(directory, m, ranks, rho, case=None):
    """
    Read local blocks and audit shared mass fluxes before plotting.

    Parameters:
    -----------
    directory : Path
        Output folder with one binary file per rank.
    m : Mesh
        Global cell counts nx, ny and spacings in metres.
    ranks, rho : int, float
        Block count and mass density [kg/m³].

    Returns:
    --------
    dict, each cell field has shape (nx, ny) in physical coordinate order.
    """
    data = np.full((m.nx,m.ny,7),np.nan)
    for rank in range(ranks):
        with (directory/f'block_{rank}.bin').open('rb') as stream:
            x,y,nx,ny = map(int,np.fromfile(stream,dtype=np.int32,count=4))
            chunk = np.fromfile(stream,dtype=np.float64).reshape(nx,ny,7)
            part = data[x:x+nx,y:y+ny]
            if part.shape != chunk.shape or not np.isnan(part).all():
                raise ValueError(f'Invalid block ownership on rank {rank}')
            part[:] = chunk

    # Two adjacent cells must see identical flows across each shared face.
    if not np.isfinite(data).all():
        raise ValueError('Missing or nonfinite cells')
    u,v,p,w,e,s,n = np.moveaxis(data,-1,0)
    if not np.array_equal(w[1:],e[:-1]) or not np.array_equal(s[:,1:],n[:,:-1]):
        raise ValueError('Shared face flows disagree')
    # Validate every solid cell and all four incident face flows.
    solid = np.zeros_like(u,dtype=bool)
    if case and ('step' in case or 'image' in case):
        if 'image' in case:
            solid = m.solid
            sy = 0
        else:
            sx = round(case['step']['length']/m.dx)
            sy = round(case['step']['height']/m.dy)
            solid[:sx,:sy] = True
        expected = rho*case['boundary']['west']['u']*m.dy
        if not np.allclose(w[0,sy:],expected,rtol=1e-13,atol=0.):
            raise ValueError('Inlet flow differs from the prescribed velocity')
        if any(np.any(q[solid]) for q in (w,e,s,n,u,v)):
            raise ValueError('Flow through the solid obstacle')
        print(f'----> Inlet / outlet mass flow [kg/(m s)] = {w[0].sum():.12g} / {e[-1].sum():.12g}')
        print(f'----> Relative mass imbalance = {abs(e[-1].sum()-w[0].sum())/w[0].sum():.4e}')
        if e[-1].min()<0:
            print('----> Reverse flow at the outlet. Check downstream channel length.')
    elif np.any(w[0]) or np.any(e[-1]):
        raise ValueError('Nonzero side wall penetration')
    if np.any(s[:,0]) or np.any(n[:,-1:]):
        raise ValueError('Nonzero horizontal wall penetration')
    fields = dict(u=u,v=v,pressure=p,divergence=((e-w)+(n-s))/(rho*m.dx*m.dy),
                vorticity=np.gradient(v,m.dx,axis=0,edge_order=2)-np.gradient(u,m.dy,axis=1,edge_order=2),
                fx=np.vstack((w,e[-1:])),fy=np.hstack((s,n[:,-1:])))

    if solid.any():
        # Fit a quadratic through the stationary face and two fluid centers.
        # Reverse the derivative on the negative side of the solid. A narrow
        # one-cell gap uses both stationary wall values.
        def derivative(q,axis,spacing):
            """Return a wall-aware cell derivative (nx,ny) in 1/s."""
            result = np.gradient(q,spacing,axis=axis,edge_order=2)
            for sign in (-1,1):
                wall = np.roll(solid,sign,axis=axis)
                opposite = np.roll(solid,-sign,axis=axis)
                other = np.roll(q,-sign,axis=axis)
                result[wall] = sign*(q[wall]+other[wall]/3)/spacing
                result[wall & opposite] = 0.
            return result

        fields['vorticity'] = derivative(v,0,m.dx)-derivative(u,1,m.dy)
        fields['solid'] = solid
        fields['vorticity'][solid] = 0.
    return fields


def export(directory,m,fields):
    """
    Export a ParaView image grid and raw arrays for subsequent verification.

    Parameters:
    -----------
    directory : Path
        Output folder for this calculation.
    m, fields : Mesh, dict
        Cell data (nx, ny) and conservative mass flows on each face grid.

    Returns:
    --------
    None. Writes solution.vti and fields.npz.
    """
    np.savez(directory/'fields.npz',**fields,dx=m.dx,dy=m.dy)
    extent = f'0 {m.nx} 0 {m.ny} 0 0'
    with (directory/'solution.vti').open('w') as file:
        file.write('<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n')
        file.write(f'<ImageData WholeExtent="{extent}" Origin="0 0 0" Spacing="{m.dx} {m.dy} 1">')
        file.write(f'<Piece Extent="{extent}"><CellData Scalars="pressure" Vectors="velocity">\n')
        # Transpose for VTK where the x index changes fastest.
        velocity = np.column_stack((fields['u'].T.ravel(),fields['v'].T.ravel(),np.zeros(m.nx*m.ny)))
        for name in ('velocity','pressure','divergence','vorticity'):
            values = velocity if name=='velocity' else fields[name].T.ravel()
            file.write(f'<DataArray Name="{name}" type="Float64" NumberOfComponents="{3 if name=="velocity" else 1}" format="ascii">\n')
            np.savetxt(file,values,fmt='%.16g')
            file.write('</DataArray>\n')
        if 'solid' in fields:
            # VTK HIDDENCELL (32) excludes solid cells from ParaView filters.
            file.write('<DataArray Name="vtkGhostType" type="UInt8" format="ascii">')
            np.savetxt(file,32*fields['solid'].T.ravel(),fmt='%d')
            file.write('</DataArray>\n')
        file.write('</CellData></Piece></ImageData></VTKFile>\n')


VELOCITY = r'$\|\mathbf{U}\|\ [\mathrm{m\,s^{-1}}]$'
PRESSURE = r'$p\ [\mathrm{Pa}]$'
X_LABEL = r'$x\ [\mathrm{m}]$'
Y_LABEL = r'$y\ [\mathrm{m}]$'


def figure_size(mesh):
    """
    Size a single physical domain with space for its labels and colorbar.

    Parameters:
    -----------
    mesh : Mesh
        Physical lengths in metres.

    Returns:
    --------
    tuple of two floats, canvas width and height in inches.
    """
    ratio = mesh.length_x/mesh.length_y
    height = min(10.,max(5.5,6./np.sqrt(ratio)))
    width = min(16.,max(5.,height*ratio+1.7))
    return width,height


def overlay(ax,name,x,y,u,v,maximum):
    """
    Add the selected instantaneous velocity representation to the magnitude map.

    Parameters:
    -----------
    ax, name : Axes, str
        Physical plot and overlay selector.
    x, y : arrays (nx,), (ny,)
        Cell centers in metres.
    u, v : masked arrays (ny,nx)
        Cell velocities in m/s, excluding the step.
    maximum : float
        Reference magnitude in m/s shared across the displayed states.

    Returns:
    --------
    None. Draw arrows or streamlines directly on the supplied axes.
    """
    if not maximum:
        return
    # Sample at comparable physical intervals along the two axes.
    dx,dy = x[1]-x[0],y[1]-y[0]
    length = max(len(x)*dx,len(y)*dy)
    if name=='vectors':
        sx,sy = max(1,round(length/(38*dx))),max(1,round(length/(38*dy)))
        i,j = slice(sx//2,None,sx),slice(sy//2,None,sy)
        ax.quiver(x[i],y[j],u[j,i],v[j,i],angles='xy',scale_units='xy',
                  scale=maximum/(.8*max(sx*dx,sy*dy)),color='white',pivot='mid')
    elif name=='streamlines' and np.hypot(u,v).max()>0:
        density = (max(.5,2*len(x)*dx/length),max(.5,2*len(y)*dy/length))
        ax.streamplot(x,y,u,v,color='white',density=density,linewidth=.65,arrowsize=.8)


def draw_subject(ax,mesh):
    """
    Place the cropped foreground over the stationary solid in physical coordinates.

    Parameters:
    -----------
    ax, mesh : Axes, Mesh
        Flow plot and optional image texture at its original resolution.

    Returns:
    --------
    None. Only meshes with an extracted subject add a graphical layer.
    """
    if mesh.subject is not None:
        picture,extent = mesh.subject
        # imshow otherwise replaces the channel limits with the crop bounds.
        ax.set_autoscale_on(False)
        ax.imshow(picture,origin='upper',extent=extent,interpolation='nearest',zorder=4)


def plot(directory,m,fields,case,converged):
    """
    Show cell contours, streamlines and the process boundaries at physical scale.

    Parameters:
    -----------
    directory, m : Path, Mesh
        Case directory and rectangular geometry.
    fields, case, converged : dict, dict, bool
        Reconstructed (nx, ny) quantities, controls and termination status.

    Returns:
    --------
    None. Writes six individual field figures and partitions.png.
    """
    from matplotlib import colormaps
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    x = (np.arange(m.nx)+.5)*m.dx
    y = (np.arange(m.ny)+.5)*m.dy
    u,v = fields['u'].T,fields['v'].T
    if 'solid' in fields:
        mask = fields['solid'].T
        u,v = np.ma.masked_where(mask,u),np.ma.masked_where(mask,v)
    pressure = fields['pressure'].T
    if 'solid' in fields:
        pressure = np.ma.masked_where(mask,pressure)
    magnitude = np.hypot(u,v)
    maximum = float(magnitude.max())
    title = 'Steady incompressible flow'
    if case['numerics']['coupling']=='piso':
        title = r"Transient flow at $t=%g\,\mathrm{s}$" % (case['time']['steps']*case['time']['dt'])

    # Use identical limits for the three magnitude views of the same state.
    views = [('u',u,r'$u\ [\mathrm{m\,s^{-1}}]$'),
             ('v',v,r'$v\ [\mathrm{m\,s^{-1}}]$'),
             ('pressure',pressure,PRESSURE),('umag',magnitude,VELOCITY),
             ('vectors',magnitude,VELOCITY),('streamlines',magnitude,VELOCITY)]
    for name,values,label in views:
        fig = Figure(figsize=figure_size(m),layout='constrained')
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.set_facecolor('0.75')
        limits = dict(vmin=0.,vmax=maximum or 1.) if label==VELOCITY else {}
        image = ax.pcolormesh(x,y,values,shading='nearest',cmap=colormaps['viridis'].resampled(256),**limits)
        fig.colorbar(image,ax=ax,label=label,pad=.02,aspect=22)
        ax.set(xlabel=X_LABEL,ylabel=Y_LABEL,aspect='equal',title=title,
               xlim=(0,m.length_x),ylim=(0,m.length_y))
        if label==VELOCITY:
            overlay(ax,name,x,y,u,v,maximum)
        draw_subject(ax,m)
        fig.savefig(directory/f'{name}.png',dpi=180,bbox_inches='tight')
        fig.clear()

    # Plot the actual extents exported by each worker, including remainder cells.
    from matplotlib.patches import Rectangle
    fig = Figure(figsize=(8,6),layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for rank in range(case['compute']['ranks']):
        i,j,nx,ny = np.fromfile(directory/f'block_{rank}.bin',dtype=np.int32,count=4)
        ax.add_patch(Rectangle((i*m.dx,j*m.dy),nx*m.dx,ny*m.dy,ec='k',fc='aliceblue'))
        ax.text((i+nx/2)*m.dx,(j+ny/2)*m.dy,f'{rank}\n{nx} × {ny}',ha='center',va='center')
    if 'step' in case:
        ax.add_patch(Rectangle((0,0),case['step']['length'],case['step']['height'],
                               ec='black',fc='0.75',hatch='///',zorder=2))
    if 'image' in case:
        ax.contourf(x,y,fields['solid'].T.astype(float),levels=[.5,1.5],colors=['0.5'],zorder=2)
    ax.set(xlim=(0,m.length_x),ylim=(0,m.length_y),aspect='equal',
           title='MPI rank and owned cells',xlabel=X_LABEL,ylabel=Y_LABEL)
    fig.savefig(directory/'partitions.png',dpi=180)
