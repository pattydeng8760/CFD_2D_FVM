"""Input control and uniform physical grid generation."""
from pathlib import Path
from dataclasses import dataclass, field
import math
try:
    import tomllib
except ImportError:
    import tomli as tomllib


# Native scheme IDs in solver/convection.h.
CONVECTION = ('central','upwind','linear_upwind','muscl','quick','limited_quick','tvd')


@dataclass
class Mesh:
    """Uniform rectangular mesh. All lengths and spacings are in metres."""
    length_x: float
    length_y: float
    dx: float
    dy: float
    solid: object = field(default=None,init=False,repr=False)  # Optional (nx,ny) obstacle
    subject: object = field(default=None,init=False,repr=False)  # RGBA cutout and extent [m]

    def __post_init__(self):
        """
        Determine the cell counts without adjusting the prescribed spacings.

        Parameters:
        -----------
        length_x, length_y, dx, dy : positive scalars [m]

        Returns:
        --------
        None. Sets integer nx and ny.
        """
        for axis in 'xy':
            length = getattr(self,'length_'+axis)
            spacing = getattr(self,'d'+axis)
            if any(type(v) not in (float,int) or not math.isfinite(v) or v <= 0
                   for v in (length,spacing)):
                raise ValueError(f'Check length_{axis} and d{axis}')
            count = length/spacing
            if not 3 <= count <= 1e6 or not math.isclose(count,round(count),rel_tol=1e-12):
                raise ValueError(f'length_{axis}/d{axis} must be integral and at least three')
            setattr(self,'n'+axis,round(count))


def read_case(path):
    """
    Prepare the physical inputs and check that each rank has a nonempty block.

    Parameters:
    -----------
    path : Path
        TOML case defining a rectangle with four solid walls.

    Returns:
    --------
    Case dictionary, Mesh and ordered scalar arguments for the C++ solver.
    """
    case = tomllib.loads(Path(path).read_text())
    # Reject unsupported input keys so misspelled controls cannot be ignored.
    keys = dict(mesh='length_x length_y dx dy',fluid='density dynamic_viscosity',
                initial='pressure',boundary='west east south north',
                numerics='coupling convection velocity_relaxation pressure_relaxation tolerance max_iterations momentum_sweeps pressure_tolerance pressure_iterations',
                compute='ranks blocks_x blocks_y',output='directory interval plots')
    # Older TOML files can omit the pressure preconditioner.
    if isinstance(case.get('numerics'),dict):
        case['numerics'].setdefault('pressure_preconditioner','cosine')
        keys['numerics'] += ' pressure_preconditioner'
        for key,default in dict(adaptive_pressure=False,pseudo_cfl=0.,pseudo_max=1000.,coarse_iterations=0).items():
            case['numerics'].setdefault(key,default)
            keys['numerics'] += ' '+key
    if isinstance(case.get('output'),dict):
        case['output'].setdefault('gif',case['output'].get('plots',True))
        case['output'].setdefault('gif_fps',20)
        keys['output'] += ' gif gif_fps'
    if 'image' in case:
        if 'step' in case or not isinstance(case['image'],dict):
            raise ValueError('Select either [step] or [image]')
        case['image'].setdefault('method','auto')
        case['image'].setdefault('threshold',.5)
        keys['image'] = 'file height method threshold'
        if 'x_start' in case['image']:
            keys['image'] += ' x_start'
    if 'step' in case:
        keys['step'] = 'length height'
    if 'time' in case:
        keys['time'] = 'method dt steps cfl_limit correctors max_outer inner_tolerance save_interval'
    if set(case) != set(keys):
        raise ValueError(f'Check case sections: {set(case)^set(keys)}')
    for name, required in keys.items():
        if not isinstance(case[name],dict) or set(case[name]) != set(required.split()):
            raise ValueError(f'Check [{name}]. Expected {required}')
    grid = Mesh(**case['mesh'])
    proc, num = case['compute'],case['numerics']
    fluid, output = case['fluid'],case['output']

    # Validate the Cartesian partition and the iteration limits before launch.
    nx,ny = grid.nx,grid.ny
    bx,by = proc['blocks_x'],proc['blocks_y']
    for group,keys in [(proc,('ranks','blocks_x','blocks_y')),
                       (num,('max_iterations','momentum_sweeps','pressure_iterations')),
                       (output,('interval',))]:
        for key in keys:
            if type(group[key]) is not int or not 1 <= group[key] < 2**31:
                raise ValueError(f'Expected positive integer {key}')
    if bx*by != proc['ranks'] or bx > nx or by > ny or nx*ny >= 2**29:
        raise ValueError('Check rank product, block sizes and mesh index range')
    if num['coupling'] not in ('simple','simplec','piso'):
        raise ValueError('Select simple, simplec or piso')
    if num['convection'] not in CONVECTION:
        raise ValueError('Select convection from '+', '.join(CONVECTION))
    if type(output['plots']) is not bool or not isinstance(output['directory'],str) or not output['directory'].strip():
        raise ValueError('Check output.plots and output.directory')

    if type(output['gif']) is not bool or type(output['gif_fps']) is not int or not 1<=output['gif_fps']<=50:
        raise ValueError('Choose boolean gif and integer gif_fps from 1 to 50')

    # A backward-facing step occupies the lower left corner of the rectangle.
    image = case.get('image')
    step = case.get('step')
    channel = step is not None or image is not None
    walls = []
    lengths = [0.]*4  # Navier lengths [m] in west, east, south, north order
    if channel:
        west,east = case['boundary']['west'],case['boundary']['east']
        if set(west)!={'type','u'} or west['type']!='velocity_inlet':
            raise ValueError('Specify west velocity_inlet with u in m/s')
        if set(east)!={'type','pressure'} or east['type']!='pressure_outlet':
            raise ValueError('Specify east pressure_outlet with pressure in Pa')
        for value in (west['u'],east['pressure']):
            if type(value) not in (float,int) or not math.isfinite(value):
                raise ValueError('Expected finite step and boundary inputs')
        if west['u']<=0:
            raise ValueError('Expected positive inlet velocity')
        if image:
            if not isinstance(image['file'],str) or not image['file'].strip():
                raise ValueError('Select a local image file')
            for value in (image['height'],image['threshold']):
                if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                    raise ValueError('Expected a positive height and threshold')
            if image['threshold']>=1:
                raise ValueError('Use a threshold strictly between zero and one')
            sx,sy = 0,0
        else:
            for value in step.values():
                if type(value) not in (int,float) or not math.isfinite(value):
                    raise ValueError('Expected finite step dimensions')
            sx,sy = step['length']/grid.dx,step['height']/grid.dy
            if not (1<=sx<=nx-2 and 1<=sy<=ny-2 and west['u']>0 and
                    abs(sx-round(sx))<1e-8 and abs(sy-round(sy))<1e-8):
                raise ValueError('Use a grid-aligned step, positive inlet speed and at least two open cells per direction')
        walls = [0.,0.]
    for side,component in zip(('west','east','south','north'),'vvuu'):
        if channel and side in ('west','east'):
            continue
        wall = case['boundary'][side]
        # A free-slip face supplies no tangential force. Accept the existing
        # zero component so switching the type alone works on channel walls.
        if wall.get('type')=='slip':
            if set(wall)-{'type',component} or wall.get(component,0.)!=0.:
                raise ValueError(f'Free-slip {side} takes no wall speed or slip_length')
            wall.setdefault(component,0.)
            lengths[len(walls)] = math.inf
        elif wall.get('type')=='wall' and component in wall and set(wall)<={'type',component,'slip_length'}:
            length = wall.get('slip_length',0.)
            if type(length) not in (float,int) or not math.isfinite(length) or length<0:
                raise ValueError(f'Use a finite nonnegative slip_length [m] on {side}')
            lengths[len(walls)] = length
        else:
            raise ValueError(f'Expected wall with tangential {component} or slip on {side}')
        walls.append(wall[component])
    physical = [fluid['density'],fluid['dynamic_viscosity'],case['initial']['pressure'],*walls]
    settings = [num[k] for k in ('velocity_relaxation','pressure_relaxation','tolerance','pressure_tolerance')]
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in physical+settings):
        raise ValueError('Expected finite physical and numerical inputs')
    if min(*physical[:2],*settings) <= 0 or max(settings[:2]) > 1 or settings[3] >= 1:
        raise ValueError('Check density, viscosity, relaxation factors and tolerances')
    preconditioners = ('jacobi','cosine','multigrid')
    if num['pressure_preconditioner'] not in preconditioners:
        raise ValueError('Choose pressure_preconditioner = jacobi, cosine or multigrid')
    args = [nx,ny,bx,by,grid.dx,grid.dy,*physical,*settings,num['max_iterations'],
            num['momentum_sweeps'],num['pressure_iterations'],output['interval'],
            CONVECTION.index(num['convection']),preconditioners.index(num['pressure_preconditioner'])]
    if num['coupling']=='simplec' and settings[0]>=1:
        raise ValueError('SIMPLEC requires velocity relaxation below one')
    # Steady acceleration controls leave the physical time integration intact.
    adaptive = num['adaptive_pressure']
    start,limit = num['pseudo_cfl'],num['pseudo_max']
    coarse = num['coarse_iterations']
    if type(adaptive) is not bool or type(coarse) is not int or not 0<=coarse<2**31:
        raise ValueError('Expected boolean adaptive_pressure and nonnegative integer coarse_iterations')
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in (start,limit)) or not 0<=start<=limit or limit<=0:
        raise ValueError('Require 0 <= pseudo_cfl <= pseudo_max and positive pseudo_max')
    accelerated = adaptive or start>0 or coarse>0 or num['pressure_preconditioner']=='multigrid'
    slip = any(lengths)
    if num['coupling']=='piso':
        if 'time' not in case:
            raise ValueError('Missing [time] for PISO')
        if adaptive or start or coarse:
            raise ValueError('Adaptive pressure, pseudo-time and coarse startup require SIMPLE or SIMPLEC')
        args.extend(time_controls(case,grid))
    elif channel or accelerated or slip or num['coupling']=='simplec':
        args.extend([int(num['coupling']=='simplec'),0,2,1,1,0.,1.,1e-9,'steady'])

    if channel:
        if any(walls) or num['pressure_preconditioner']=='cosine':
            raise ValueError('Open channels require stationary walls and jacobi or multigrid pressure preconditioning')
        args.extend([round(sx),round(sy),west['u'],east['pressure']])
    elif slip or (accelerated and num['coupling']!='piso'):
        args.extend([0,0,0.,0.])

    # Coarse and fine ranks must own exactly the same physical subdomains.
    if coarse and (nx%(2*bx) or ny%(2*by) or min(nx,ny)<6 or
                   (step and (round(sx)%2 or round(sy)%2 or nx-round(sx)<4 or ny-round(sy)<4))):
        raise ValueError('Coarse startup needs even local block sizes and a grid-aligned half-resolution case')
    if slip or (accelerated and num['coupling']!='piso'):
        args.extend([int(adaptive),start,limit,coarse])
    if image:
        from .geometry import image_mask
        source = Path(path).resolve().parent/image['file']
        grid.solid = image_mask(source,grid,image['height'],image['method'],image['threshold'],image.get('x_start'))
    # Append wall data after the existing optional controls. Preserve the
    # established launch argument sequence for all no-slip inputs.
    if slip:
        args.extend(lengths)
    return case,grid,args


def time_controls(case,m):
    """
    Check time controls and the initial Courant number at the four walls.

    Parameters:
    -----------
    case, m : dict, Mesh
        Parsed physical case and rectangular geometry.

    Returns:
    --------
    Nine scalar native controls, including the effective Courant ceiling.
    """
    t = case['time']
    method = t['method']
    if method not in ('forward_euler','backward_euler','rk2','ab2','crank_nicolson'):
        raise ValueError('Unknown time.method')
    for key,minimum in [('steps',1),('correctors',2),('max_outer',1),('save_interval',1)]:
        if type(t[key]) is not int or not minimum <= t[key] < 2**31-1:
            raise ValueError(f'Check time.{key}')
    implicit = method in ('backward_euler','crank_nicolson')
    limit = 500. if implicit else t['cfl_limit']
    for value in (t['dt'],limit,t['inner_tolerance']):
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError('Check dt, CFL and inner tolerance')
    if not implicit and limit>1:
        raise ValueError('Explicit CFL must be at most one')
    walls = case['boundary']
    rate = max(abs(walls[k]['u']) for k in ('north','south'))/m.dx
    rate = max(rate,abs(walls['west'].get('u',0.))/m.dx)
    rate += max(abs(walls[k].get('v',0.)) for k in ('west','east'))/m.dy
    if not implicit:
        nu = case['fluid']['dynamic_viscosity']/case['fluid']['density']
        rate += 3*nu*(m.dx**-2+m.dy**-2)
        if method=='ab2':
            rate *= 2
    if rate*t['dt']>limit:
        raise ValueError(f'CFL check failed for {method}, maximum startup dt = {limit/rate:g} s')
    return [0,t['steps'],t['correctors'],t['max_outer'],t['save_interval'],
            t['dt'],limit,t['inner_tolerance'],method]
