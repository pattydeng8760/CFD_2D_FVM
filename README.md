# 2D Finite-Volume CFD Solver

Block-distributed, double-precision finite volumes for steady and transient 2D incompressible Newtonian flow. The first reference case is a closed lid-driven cavity at Re 200 in the supplied case. A wall speed belongs to a physical boundary, so changing the moving face or the aspect ratio requires only case edits.

## Build and run on Apple silicon

Use Python 3.11+ with NumPy and Matplotlib, or Python 3.10 with tomli as well. The native solver uses C++17, MPI and the header-only rarray library. The installed header on this Mac is under `~/.local/rarray/include`. From the CFD_2D_FVM folder, with pd_env activated, run

```bash
make
python run_cfd.py transient.toml  # Short four-rank example
python run_cfd.py backward_step.toml  # Open channel with a sudden expansion
python run_cfd.py image_example.toml     # Centered no-slip silhouette
python run_cfd.py cavity.toml     # 1000 x 1000 steady case
python -B -m unittest discover -s tests
```

The local build uses the project MPICH prefix and Apple Clang. On a new Apple silicon machine with the Xcode command line tools, install the Python dependencies and local MPI runtime if needed.

```bash
python -m pip install numpy matplotlib pillow scipy "tomli; python_version < '3.11'"
python -m pip install --prefix "$PWD/.mpi" --no-deps --only-binary=:all: mpich==5.0.3
make RARRAY_DIR="$HOME/.local/rarray/include"
```

For a system MPI installation use `make clean` then `make MPI_DIR=/nonexistent CXX=mpicxx RARRAY_DIR=/path/to/include`. Point MPIEXEC to that installation's matching mpiexec. Run Python once. The runner launches the MPI job. Starting the Python runner itself through mpiexec would launch multiple jobs.

## Backward-facing step

Run `python run_cfd.py backward_step.toml` after building. The [reference input](backward_step.toml) uses four MPI ranks and steady SIMPLE. The dimensions below are in metres. The origin is the lower left corner of the bounding rectangle.

```text
y = 1.0   +-----------------------------------------------+
          |                                               |
U = 1  -> |                                               | -> p = 0 Pa
y = 0.5   +-----------+                                   |
          |   solid   |     recirculation                 |
y = 0     +-----------+-----------------------------------+
          0           2                                   8  x
```

The `[step]` length locates the riser from the inlet. Its height sets the expansion. Both dimensions must be integer multiples of the cell spacings. The upstream passage height is $H-h$ and the downstream height is $H$. The expansion ratio is 2. With the specified inlet speed and step height the Reynolds number is

$$
Re_h=\frac{\rho U_{in}h}{\mu}=20.
$$

The uniform inlet develops along the default no-slip upstream walls. The initial state extends this jet horizontally across the domain with the lower layer at rest, giving the same integrated flow through every vertical section. The step top, riser and outer horizontal walls are stationary and no-slip. Each cell next to a solid face uses the half-cell diffusion distance. MPI blocks may cut through the solid. The solver removes fluid–solid links from the momentum and pressure stencils and assigns unit rows to inactive cells. Higher-order reconstruction reverts to the donor cell when its second upstream sample is unavailable.

### Velocity inlet and static pressure outlet

Set `boundary.west.u` in m/s for the uniform velocity inlet with zero transverse velocity. Its prescribed mass rate per unit depth is

$$
\dot m'_{in}=\rho U_{in}(H-h).
$$

The inlet momentum source includes prescribed convection and half-cell diffusion. Pressure correction has zero normal derivative there, so projection preserves the specified flow. At the east face set `boundary.east.pressure` in Pa. The solver extrapolates velocity from the adjacent cell with zero normal derivative and measures internal pressure relative to the outlet. Exported pressure includes the prescribed offset.

For cell mobility $d_P=V/a_P$, the east outlet pressure correction vanishes at the face. The resulting outward mass-flow correction is

$$
F'_e=\frac{2\rho A_e d_P}{\Delta x}p'_P.
$$

The factor two follows from the half-cell distance. This positive coefficient enters the pressure diagonal. The outlet fixes the pressure reference, so PCG retains the full continuity right-hand side and skips the closed-cavity gauge shift. Use Jacobi or steady multigrid for this mixed boundary system. The cosine preconditioner assumes a full rectangular Neumann problem. Place the outlet downstream of recirculation and check the log for local backflow.

### Verification and interpretation

The supplied 80 × 10 grid has 700 fluid cells. The output audit checks the imposed inlet flow and impermeable solid faces and prints inlet and outlet totals. In ParaView the solid is hidden through `vtkGhostType`. In `fields.npz`, select fluid cells with `~fields['solid']`. Use the face array `fx.sum(axis=1)` to check conservation across each streamwise station. The expected value is 0.5 kg/(m s).

The first change from negative to positive streamwise velocity along the first downstream cell row estimates reattachment. Linear interpolation between those centers gave the following results for first-order upwind and steady SIMPLE.

| Grid | Cells per step height | Distance from riser divided by step height |
|---|---:|---:|
| 80 × 10 | 5 | 1.173 |
| 160 × 20 | 10 | 1.300 |

The first-row sample moves closer to the wall under refinement. These values are grid-sensitive diagnostics. For quantitative validation compare the wall-shear zero crossing on finer grids with a reference using matching inlet profile, Reynolds number definition and expansion ratio.

## Flow around a subject extracted from an image

Run the [cat silhouette example](image_example.toml) first. It includes a synthetic [illustrated subject](examples/cat.png) so a photograph and a segmentation model are optional. From the project root, with the Python environment active:

```bash
python -m pip install -r requirements.txt
make
python -m pre.geometry image_example.toml
python run_cfd.py image_example.toml
```

The preview command only runs preprocessing. Inspect `results/image/preview/geometry.png` before spending time on MPI. Black denotes the solid used by the solver. The same preview is saved in each calculation folder beside the field data. To use your own cat, copy the example TOML and replace its existing image section:

```toml
[image]
file = "examples/my_cat.jpg"
height = 0.6
x_start = 1.5 # optional distance from the inlet [m]
method = "auto"
threshold = 0.5
```

For a personal case, copy `image_example.toml` to `image.toml`. Git ignores the local copy and photographs under `examples/`. The image path resolves relative to the TOML. A clear side view gives a useful cross-section. Prefer one complete subject with separation from other objects. If the preview includes the floor or loses an ear, try a transparent cutout and refine the grid before interpreting the wake.

### Subject extraction

[pre/geometry.py](pre/geometry.py) applies EXIF orientation, then selects a dimensionless foreground score. A pixel belongs to the foreground when its score meets or exceeds the threshold in (0,1).

| method | Source of the foreground score |
|---|---|
| `auto` | Transparency when available, otherwise Vision on macOS and background color distance elsewhere |
| `vision` | Apple Vision foreground instance segmentation. Requires macOS 14+ and the Swift command-line tools. Runs locally before MPI. |
| `alpha` | Opacity of a transparent PNG, with opaque pixels inside the body |
| `background` | Largest absolute RGB channel difference from the median image border color, for uniform backdrops |
| `dark`, `light` | Inverted or ordinary normalized grayscale intensity, for binary silhouettes |

The preprocessor keeps the largest four-connected component, fills sealed holes, and crops to its bounding box. A disconnected region of fluid surrounded entirely by walls would need a separate pressure datum. The retained subject is a single impermeable body. The photo stays on the host. MPI receives only the binary cell classification.

### Physical scaling and boundary conditions

For the cropped width and height $W_{px},H_{px}$ in pixels, choose the physical height $H_b$ in metres. The nominal number of cells occupied in each direction is

$$
N_{bx}=\operatorname{round}\left(\frac{H_b W_{px}}{\Delta x H_{px}}\right).
$$

$$
N_{by}=\operatorname{round}\left(\frac{H_b}{\Delta y}\right).
$$

Set `[image].x_start` in metres from the inlet to the upstream face of the first occupied cell. Position is rounded to the nearest mesh face after rasterization. For example, `x_start = 1.5` with `dx = 0.005` leaves 300 fluid columns upstream. The subject remains vertically centered. Omit the setting for centered placement. The runner prints the actual first face and rejects positions with fewer than two clear columns on either side.

The code centers the rectangle by default, reverses the image row direction to align with positive $y$, then area-averages the silhouette and uses a 50% coverage threshold. The stored mask has shape `(nx,ny)` in physical axis order. Each side needs at least two clear cells. This is a minimum stencil requirement. Allow extra clearance to reduce confinement, and increase downstream length if outlet backflow appears. A split silhouette triggers an input error. Refine the mesh to retain thin features.

The west inlet prescribes $u=U_{in}$ and $v=0$. East pressure is prescribed at the outlet face. The channel walls default to no slip and can use [slip conditions](#wall-boundary-conditions-and-matrix-contributions). The image obstacle always has stationary no-slip faces. A face bordering a solid contributes zero normal mass flow and no pressure-correction conductance. For either velocity component $q$ in a neighboring fluid cell, the wall diffusion term per unit depth is

$$
D_w(q_w-q_P)=-\frac{2\mu A_w}{\Delta n}q_P.
$$

Here $q_w=0$ and the distance to the wall is half the normal grid spacing. The equal and opposite momentum transfer acts on the body. Fluid pressure gradients use the adjacent cell pressure at impermeable faces. The obstacle is a fixed two-dimensional staircase extrusion of the projected shape. A photograph supplies its outline. The TOML supplies the physical size, material properties and flow conditions.

Choose `jacobi` or `multigrid` pressure preconditioning for SIMPLE, SIMPLEC or PISO. Pressure multigrid sums face conductances while excluding solid pressure rows. With positive `coarse_iterations`, a coarse cell is solid only if all four children are solid. Keeping open paths prevents isolated fluid pockets. The solver drops coarse startup when the obstacle disappears there. It restores the exact fine mask before the first fine sweep, clears blocked flows and projects the new fluid face fluxes. Set `coarse_iterations = 0` for direct startup. The `[step]` and `[image]` sections are mutually exclusive.

### Foreground in the flow figures

Image cases save the oriented subject in **subject.png** with transparent surroundings. The plots place it over the same physical cell bounds as the obstacle. The six field PNGs and the transient GIFs and MP4s show the original subject colors. GIFs reserve 64 palette entries for the subject, 160 for the fluid and 32 for grayscale annotations. The flow scale stays fixed across frames. A binary source gives a binary subject. For photographic detail, provide an original photo with `method = "vision"` on macOS or a transparent color cutout with `method = "alpha"`.

**geometry.png** remains the binary wall preview. The partitions, raw numerical arrays and ParaView solution retain the computational geometry. The closed cavity and backward-facing step use their own original rendering without a foreground layer. The image case output contains the extracted subject, so check the saved figures and cutout before sharing results publicly.

### Inspecting the flow

The image controls are user-editable. Check the mesh dimensions, blockage and Reynolds number in run.log. Compare **streamlines.png** with **geometry.png** to inspect the wake. The runner audits every face adjoining the solid, reports total mass balance and exports the Boolean mask in **fields.npz**. ParaView uses the hidden-cell flag to omit the obstacle interior. For transient runs remove the steady acceleration keys (adaptive_pressure, pseudo_cfl, pseudo_max and coarse_iterations), start with the time controls in [transient.toml](transient.toml), switch coupling to `piso`, select Jacobi or multigrid and check the timestep.

For grid verification keep the physical size and inlet conditions fixed, halve both grid spacings, and compare projected area, blockage, mass imbalance and wake profiles at the same downstream locations. Features narrower than a cell may disappear or merge. An instantaneous streamline in a transient case represents the velocity field at that instant.

## Case definition

Edit [cavity.toml](cavity.toml) or supply another TOML path. SI quantities use one metre of depth. The lower left corner is the origin. The closed cavity starts at rest with the initial pressure as its reference. The closed cavity fixes the pressure gauge at the first global cell.

| Section | Controls |
|---|---|
| mesh | length_x, length_y, dx and dy in m. Both length/spacing ratios must be integers ≥ 3. |
| fluid | density in kg/m³ and dynamic_viscosity in Pa s |
| initial | pressure in Pa |
| boundary.west, boundary.east | type = "wall" with tangential v in m/s or type = "slip" on closed sides |
| boundary.south, boundary.north | type = "wall" with tangential u in m/s or type = "slip" |
| compute | ranks = blocks_x times blocks_y. One nonempty block per MPI rank. |
| numerics | simple and simplec for steady flow or piso for transient flow. Choose a convection scheme from the face reconstruction table below. velocity_relaxation and pressure_relaxation in (0,1]. momentum_sweeps gives fixed predictor passes. pressure_tolerance gives the relative inverse-diagonal weighted residual norm. pressure_iterations caps PCG. See [steady acceleration](#steady-convergence-acceleration) for multigrid, adaptive_pressure, pseudo_cfl, pseudo_max and coarse_iterations. tolerance and max_iterations govern outer convergence. |
| time | Required when coupling is piso. See the physical time controls below. |
| output | directory relative to the working directory or absolute, interval in steady sweeps, plots true or false, optional gif and gif_fps for transient animations |

For a 2 m × 1 m rectangle with 200 × 80 cells use the following replacement section. With 6 × 3 blocks the x partitions contain 34, 34, 33, 33, 33 and 33 cells. In y they contain 27, 27 and 26 cells.

```toml
[mesh]
length_x = 2.0
length_y = 1.0
dx = 0.01
dy = 0.0125
```

## Running transient and steady cases

Start with the small four-rank [transient example](transient.toml). From the project root run

```bash
make -j3
python run_cfd.py transient.toml
```

The example advances an initially quiescent 16 × 16 cavity at Re 200 to 0.05 s. It saves at 0.025 and 0.05 s. In ParaView open **flow.pvd**, click Apply, reset the camera, select velocity magnitude and press Play. The two frames check the output path. For a longer animation increase the step count and choose a suitable save interval.

Select one coupling under the existing `[numerics]` header. The [million-cell case](cavity.toml) defaults to steady SIMPLE. Keep an independent copy for physical time studies.

| coupling | Meaning of one advance | Active stopping controls |
|---|---|---|
| `simple` | One steady predictor and pressure correction | tolerance and max_iterations |
| `simplec` | Steady iteration with consistent velocity corrections | Same as SIMPLE with velocity relaxation strictly below one |
| `piso` | One physical timestep, with projections at intermediate stages | steps, inner_tolerance, max_outer and corrected continuity tolerance |

For PISO add or edit the following section. All entries are required for a transient run. Steady runs ignore this section.

```toml
[time]
method = "backward_euler"
dt = 0.005
steps = 10
cfl_limit = 1.0
correctors = 2
max_outer = 40
inner_tolerance = 1e-9
save_interval = 5
```

| Setting | Meaning |
|---|---|
| method | `forward_euler`, `backward_euler`, `rk2`, `ab2`, `crank_nicolson` |
| dt | Positive fixed time increment in seconds |
| steps | Number of physical steps. Final time equals steps times dt |
| cfl_limit | Explicit stability budget in (0,1]. Implicit transport uses a hardcoded advective limit of 500 |
| correctors | Number of implicit PISO projections per predictor, minimum 2 including the first |
| max_outer | Maximum number of nonlinear predictor passes per implicit step |
| inner_tolerance | Positive bound on normalized momentum defects and change in oriented face speed |
| save_interval | Number of physical steps between dumps. The final accepted state is always included |

The steady relaxation controls and max_iterations remain valid TOML entries in a PISO case. The physical solver uses unit pressure updates and a mass diagonal. It applies no steady under-relaxation. The [case reader](pre/case.py) validates the configuration before the Python runner starts MPI.

## Numerical formulation

### Control volumes, pressure and velocity

For a constant-density fluid take the velocity vector $\mathbf{u}=(u,v)$, pressure $p$, density $\rho$ and dynamic viscosity $\mu$. The pressure is defined relative to the initial pressure of the global southwest cell. The physical equations are

$$
\nabla\cdot\mathbf{u}=0. \tag{1}
$$

$$
\rho\partial_t\mathbf{u}+\nabla\cdot(\rho\mathbf{u}\mathbf{u})=-\nabla p+\mu\nabla^2\mathbf{u}. \tag{2}
$$

The components of the convective flux tensor are $\rho u_i u_j$. Let $s$ and $\mathbf{w}$ denote scalar and vector test functions, with $\mathbf{w}$ vanishing on the prescribed walls. Integration by parts gives

$$
\int_\Omega s\nabla\cdot\mathbf{u}\,dV=0. \tag{3}
$$

$$
\int_\Omega \rho\mathbf{w}\cdot\partial_t\mathbf{u}\,dV
-\int_\Omega \rho(\mathbf{u}\mathbf{u}):\nabla\mathbf{w}\,dV
+\int_\Omega \mu\nabla\mathbf{u}:\nabla\mathbf{w}\,dV
-\int_\Omega p\nabla\cdot\mathbf{w}\,dV=0. \tag{4}
$$

To obtain the cell balance, integrate (1) and (2) over each control volume and retain the surface terms on its boundary. The cell test weight is constant inside the cell. Apply the divergence theorem with the outward unit normal $\mathbf{n}_f$. For either velocity component $q$ and the corresponding pressure derivative along $x_q$, the result per unit depth is

$$
\rho V\frac{dq_P}{dt}+\sum_f F_f q_f
=\sum_f \mu A_f(\nabla q)_f\cdot\mathbf{n}_f-V(\partial_{x_q}p)_P. \tag{5}
$$

The advection term in (5) uses the conservative shared normal mass flow. The tangential lid motion enters via the north diffusive source. All prescribed wall-normal velocities are zero. The steady algorithms drop the time derivative.


### Wall boundary conditions and matrix contributions

Use `type = "slip"` for impermeable, shear-free outer walls. For example, replace the two existing sections in an image or step case to remove the upper and lower channel boundary layers while keeping the obstacle stationary and no-slip.

```toml
[boundary.south]
type = "slip"

[boundary.north]
type = "slip"
```

Use `type = "wall"` for prescribed tangential motion. A finite, nonnegative `slip_length` in metres gives Navier slip. Omission gives the original no-slip condition. The following independent example keeps the north wall at rest with partial slip.

```toml
[boundary.north]
type = "wall"
u = 0.0
slip_length = 0.0025
```

| Outer face | Normal component | Tangential component for `wall` | Half-cell distance |
|---|---|---|---|
| West, east | $u$ | $v$ | $\Delta x/2$ |
| South, north | $v$ | $u$ | $\Delta y/2$ |

All four cavity walls can be selected independently. Open channels retain their west velocity inlet and east pressure outlet. Their north and south walls must be stationary. A free-slip section accepts an omitted or zero tangential velocity. A normal velocity, nonzero speed or additional slip length in that section is rejected. Internal faces of the step and image retain no slip. A free-slip north wall removes the tangential lid forcing, so keep a moving `wall` on the driven lid. Ghia comparisons apply only to the original no-slip cavity.

#### Face elimination in the momentum row

Consider an impermeable wall face $f$ adjacent to fluid cell $P$. Use $A_f$ for area per unit depth, $\delta$ for normal distance from the center to the face, $L_s$ for slip length and $U_w$ for tangential wall speed. The inward normal points into the fluid. On a flat wall the Navier relation is

$$
q_f-U_w=L_s\,\partial_{n_{in}}q_f.
$$

Linear interpolation between the wall face and the cell gives

$$
q_f=\frac{\delta U_w+L_s q_P}{\delta+L_s}.
$$

The integrated tangential diffusion contribution on the right side of the physical balance is

$$
\mu A_f\frac{q_f-q_P}{\delta}=G_t(U_w-q_P).
$$

$$
G_t=\frac{\mu A_f}{\delta+L_s},
\qquad
G_n=\frac{\mu A_f}{\delta}.
$$

The normal component remains zero at the face. Its full conductance $G_n$ stays in the normal momentum diagonal. For a north or south face the local increment to the two-component cell block and its source is

$$
\Delta\mathbf{A}_{PP}=\begin{bmatrix}G_t&0\\0&G_n\end{bmatrix},
\qquad
\Delta\mathbf{b}_P=\begin{bmatrix}G_t U_w\\0\end{bmatrix}.
$$

For a west or east face interchange the component order.

$$
\Delta\mathbf{A}_{PP}=\begin{bmatrix}G_n&0\\0&G_t\end{bmatrix},
\qquad
\Delta\mathbf{b}_P=\begin{bmatrix}0\\G_t U_w\end{bmatrix}.
$$

There is no exterior neighbor entry. Corner cells sum the two wall blocks and sources. For example, at the north wall $A_f=\Delta x$ and $\delta=\Delta y/2$.

| Condition | Tangential diagonal increment | Tangential right-hand side |
|---|---:|---:|
| Stationary no slip | $2\mu\Delta x/\Delta y$ | $0$ |
| Moving no slip | $2\mu\Delta x/\Delta y$ | $2\mu\Delta x U_w/\Delta y$ |
| Finite Navier slip | $\mu\Delta x/(\Delta y/2+L_s)$ | $G_t U_w$ |
| Free slip | $0$ | $0$ |

When $L_s=\Delta y/2$, the north wall contributes half the no-slip tangential conductance. Hold $L_s$ fixed in metres during grid refinement. Reduced wall shear is a physical boundary change and differs from iteration under-relaxation.

#### Pressure correction and time integration

For all three wall treatments, the prescribed normal face velocity fixes the wall flux to zero. The pressure correction has zero normal derivative there. No correction conductance crosses the wall and no convective mass enters the cell. The deferred high-order scheme uses the same face law in its ghost sample:

$$
q_G=q_P+2\frac{\delta}{\delta+L_s}(U_w-q_P).
$$

Free slip copies the tangential component and reflects the normal component with opposite sign. The shared MPI halo at a block interface still takes its neighbor value.

[Momentum assembly](solver/finite_volume.cpp) adds these terms before relaxation. Let $a_{P,k}$ denote the resulting unrelaxed diagonal for component $k$. Steady prediction divides it by $\alpha_u$ and adds $(1/\alpha_u-1)a_{P,k}q_P^{old}$ to the source. The face predictor uses $d_{P,k}=V/(a_{P,k}/\alpha_u)$. SIMPLEC subtracts the neighbor sum from the denominator as in (8). East and west conductances use $d_u$, while north and south use $d_v$. Thus a wall changes neighboring pressure coefficients even though its own normal pressure correction is zero.

For a PISO predictor with stage duration $h$ and implicit transport fraction $\theta$, each diagonal is $\rho V/h+\theta a_{P,k}$. The known transport source includes the remaining explicit wall term. Component-specific diagonals also enter the velocity projection and neighbor correctors. For explicit stages the mobilities reduce to $h/\rho$.

### Momentum convection and face reconstruction

Set `convection = "muscl"` in the numerics section of either case to use the Van Leer limiter. Both examples default to `upwind`. SIMPLE, SIMPLEC and PISO share the same [face reconstruction](solver/convection.h).

For each velocity component $q$, order the samples along the corrected mass flow. Let $UU$ denote the second upstream cell, $U$ the immediate upstream cell and $D$ the downstream cell. Define $a=q_U-q_{UU}$ and $b=q_D-q_U$. The transported value is $q_f=q_U+\delta q_f$. Reversing the flow reverses the sample order.

| TOML value | Face increment $\delta q_f$ | Interpretation |
|---|---|---|
| `upwind` | $0$ | First-order donor cell |
| `central` | $b/2$ | Centered interpolation |
| `linear_upwind` | $(a+b)/4$ | Centered upstream gradient extrapolated half a cell |
| `muscl` | $ab/(a+b)$ | Van Leer limited linear reconstruction |
| `quick` | $(a+3b)/8$ | Quadratic interpolation with weights $(-1,6,3)/8$ |
| `limited_quick` | $\mathrm{sign}(b)\min(\lvert(a+3b)/8\rvert,\lvert a\rvert,\lvert b\rvert)$ | Bounded QUICK correction |
| `tvd` | $\mathrm{sign}(b)\max(\min(2\lvert a\rvert,\lvert b\rvert),\min(\lvert a\rvert,2\lvert b\rvert))/2$ | Superbee limiter |

MUSCL, limited QUICK and Superbee set the increment to zero whenever $ab\leq 0$. This suppresses extrapolation at extrema. Unlimited QUICK and linear upwind can overshoot. The limiter acts on each velocity component separately and does not guarantee monotonicity of the coupled multidimensional solution.

Central and first-order upwind enter the matrix directly. For the other five schemes the solver retains the upwind predictor and adds the following correction to the integrated source using outward mass flows.

$$
S_P^{\mathrm{corr}}=-\sum_f F_{P,f}\,\delta q_f.
$$

The correction is evaluated at each steady assembly or transient transport evaluation. Opposite signs on the two cells sharing a face conserve momentum. MPI blocks exchange a second sample along each axis, including across single-cell blocks. At a no-slip wall the missing sample is $2q_{wall}-q_U$. The wall itself has zero normal mass flow.

The regression suite compares each added scheme on an 8 × 6 grid using one rank and a 2 × 4 partition. It checks both velocity components to an absolute tolerance of $10^{-10}$ m/s and peak corrected divergence below $10^{-9}$ per second.

### Global matrix and SIMPLEC

Use $k=i n_y+j$ for the zero-based global cell index. Each interior row has offsets $-n_y,-1,0,1,n_y$ in west, south, center, north and east order. The global predictor matrix has one block per x location. East and west blocks are diagonal, while north and south entries lie in the tridiagonal block shown below.

$$
\mathbf{A}=
\begin{bmatrix}
\mathbf{B}_0&-\mathbf{E}_0&&\\
-\mathbf{W}_1&\mathbf{B}_1&-\mathbf{E}_1&\\
&\ddots&\ddots&\ddots\\
&&-\mathbf{W}_{n_x-1}&\mathbf{B}_{n_x-1}
\end{bmatrix}. \tag{6}
$$

$$
\mathbf{B}_i=\operatorname{tridiag}(-a_S,a_P,-a_N). \tag{7}
$$

Both momentum equations use the sparsity pattern (6) with separate relaxed diagonals and sources. Each rank evaluates only its own rows using adjacent ghost strips. The pressure matrix has the pattern (6) with positive diagonal equal to the sum of face conductances and off-diagonal entries equal to their negatives. The pressure equation is solved globally with PCG. A rank interface carries exactly the same coefficient on each side.

SIMPLE uses the inverse relaxed diagonal for cell correction. SIMPLEC approximates each neighboring velocity increment by the local value. Moving that contribution to the left gives the row-sum mobility

$$
d_P^C=\frac{V}{a_P/\alpha_u-\sum_N a_N}. \tag{8}
$$

The predicted flow retains the diagonal mobility. SIMPLEC replaces it in both the pressure increment operator and the cell and face corrections. The denominator must stay positive. The steady pressure relaxation still applies. Compare final equation defects and centerline errors when tuning either algorithm.

### Steady convergence acceleration

Run the reference [accelerated step](step_accelerated.toml) using `python run_cfd.py step_accelerated.toml`. It has its own output folder. The following controls belong inside the existing `[numerics]` section. Each option is independent for SIMPLE and SIMPLEC. For PISO choose Jacobi or multigrid on open channels and omit the steady acceleration settings.

```toml
coupling = "simplec"
velocity_relaxation = 0.92
pressure_relaxation = 0.85
pressure_preconditioner = "multigrid"
pressure_iterations = 5000
pressure_tolerance = 1e-9
adaptive_pressure = true
pseudo_cfl = 10.0
pseudo_max = 1000.0
coarse_iterations = 700
```

The relaxation factors above were tested on the 400 × 400 upwind step. Retain the original relaxation factors for an isolated preconditioner comparison. When starting from an existing Jacobi case, change just `pressure_preconditioner` first and measure the number of PCG iterations at fixed pressure accuracy.

#### Geometric multigrid inside PCG

The [V-cycle](solver/multigrid.cpp) groups neighboring Cartesian cells in pairs along each direction within each rank. A cell pair never crosses the step surface. Odd strips form smaller aggregates. Adjacent ranks agree on the transverse grouping and exchange halo values at each resolution. There is no global fine-grid gather.

Let $P$ copy each coarse value into its children. The residual is an integrated mass imbalance, so restriction sums it over each parent. For the pressure increment matrix $A$ the coarse problem is

$$
A_H=P^T A_h P.
$$

$$
r_H=P^T(r_h-A_h z_h).
$$

Internal conductances cancel when adding child equations. The remaining boundary conductances retain the prescribed outlet pressure contribution. Solid rows are isolated. Closed cavities retain the pressure gauge treatment of the fine solver. The operator hierarchy is rebuilt for each new momentum mobility and stays fixed across the inner PCG iterations.

One smoothing pass solves each local vertical tridiagonal system by the Thomas algorithm with the other lines held fixed. The update weight is $2/3$. This treats the strong diffusion coupling along $y$ on the step mesh where $\Delta x/\Delta y=4$. A V-cycle applies one pass before restriction and one after adding the coarse correction. The bottom level uses 18 fixed passes once there are at most 64 aggregate cells globally or no further local grouping is possible. Symmetric smoothing and transpose restriction keep the cycle suitable for PCG. Coarse work still uses all MPI ranks, which can dominate timings for small local grids.

#### Adaptive pressure accuracy

The default `adaptive_pressure = false` uses a fixed relative target. With adaptation enabled the first target is the larger of 0.05 and the supplied pressure tolerance. Let $R_k$ be the maximum of the four globally scaled steady defects after sweep $k$. The next relative target is

$$
\epsilon_{k+1}=\max(\epsilon_p,\min(0.05,0.05\sqrt{R_k})).
$$

Here $\epsilon_p$ is `pressure_tolerance`. Choose a small value such as `1e-9` to permit tightening. The solver retains the same diagonal-weighted norm for all three preconditioners. Adaptive PCG also requires the largest remaining integrated mass defect to fall below half the outer continuity budget, $0.5\,\rho V U_{ref}\,\mathrm{tolerance}$. Meeting the relative target alone can therefore require further PCG work. The iteration cap remains active. The global steady test still checks both physical momentum equations and both continuity defects.

#### Pseudo-transient continuation

A positive `pseudo_cfl` temporarily increases the predictor diagonal and adds a source frozen at the preceding outer iterate. The two terms for a velocity component $q$ are

$$
\Delta\tau=C_\tau\frac{\min(\Delta x,\Delta y)}{U_{ref}}.
$$

$$
a_P^*=a_P+\rho V/\Delta\tau.
$$

$$
b_P^*=b_P+(\rho V/\Delta\tau)q_P^k.
$$

After two sweeps the solver grows the pseudo-CFL by 15% per sweep, or halves it if the maximum defect increases by more than 20%. The starting value is the lower bound. At `pseudo_max` or below ten times the steady tolerance the solver removes the term for subsequent sweeps. Only an unmodified sweep may declare convergence because face interpolation depends on the predictor diagonal. Set `pseudo_cfl = 0.0` to disable continuation. No physical time elapses.

#### Coarse-to-fine initialization

Set `coarse_iterations` to a positive sweep cap to start on a mesh with twice the spacing along both axes. The same ranks cover the same physical blocks, so each fine block must have even dimensions and both step coordinates must remain aligned after coarsening. Zero disables this pass. The coarse solve stops on convergence or at its cap. A partial solution may initialize the fine run.

Each parent transfers pressure and cell velocities to its four children. Split each corrected coarse face flow equally between its two fine faces and average the opposing split flows on the new internal faces. Each child inherits one quarter of the integrated parent imbalance. The first fine pressure projection enforces the fine continuity tolerance. Every fine sweep tests the original physical balances.

The runner stores `coarse_history.csv` separately from `history.csv`. Both record the relative pressure target and pseudo-CFL used on each sweep. Sum the two solver times when comparing total work and include MPI startup and output when comparing end-to-end wall time. On a refined mesh compare corrected mass balance and the wall shear zero crossing at equal outer tolerance.


### Pressure accuracy during PISO

Each transient pressure projection checks both the relative pressure residual and the largest integrated cell imbalance. With cell volume $V$ per unit depth, density $\rho$, reference speed $U_{ref}$ and pressure residual $r_P$, the additional limit is

$$
\max_P |r_P| < 0.5\,\rho V U_{ref}\,\mathrm{tolerance}.
$$

The solver still verifies the corrected face fluxes after projection. `pressure_tolerance` may be relatively loose when integrated cell continuity requires more iterations. The `pressure_iterations` limit applies to each projection. Multigrid reuses the hierarchy across pressure correctors for one frozen predictor. Adaptive steady pressure targets, pseudo-time and coarse initialization remain steady-only.

## Physical-time discretization

### Predictor and correction

[time_stepping.cpp](solver/time_stepping.cpp) advances the same owned cells using the same MPI halo, spatial assembly and global pressure operators. Let $\mathbf{Q}$ contain both velocity components at every cell, $M=\rho V$ per unit depth and $\mathbf{H}=\mathbf{b}-\mathbf{A}\mathbf{Q}$ denote integrated transport including wall forcing and excluding pressure. Let $\mathbf{G}$ denote the integrated cell gradient. A stage of duration $h$ from the accepted state n satisfies

$$
\frac{M}{h}(\mathbf{Q}^{s}-\mathbf{Q}^n)=
\mathbf{K}+\theta\mathbf{H}^{s}-\mathbf{G}p^s. \tag{9}
$$

The force $\mathbf{K}$ is known before this stage. Freeze the current advecting face flows during one momentum predictor. The corresponding matrix and source are

$$
\mathbf{A}_t=\frac{M}{h}\mathbf{I}+\theta\mathbf{A}. \tag{10}
$$

$$
\mathbf{A}_t\mathbf{Q}^*=\frac{M}{h}\mathbf{Q}^n+\mathbf{K}+\theta\mathbf{b}-\mathbf{G}p. \tag{11}
$$

Implicit predictors perform momentum_sweeps simultaneous Jacobi passes using (11). Write $\mathbf{D}$ for the diagonal matrix of (10). The transient face predictor carries the accepted mass flow forward, averages the integrated pressure-free acceleration across the face and adds the local pressure jump.

$$
F_f^*=F_f^n+\rho A_f\overline{
\frac{\mathbf{K}+\theta(\mathbf{b}-\mathbf{A}\mathbf{Q}^{*})}{M/h}}
\cdot\mathbf{n}_f-hA_f\frac{p_N-p_P}{\delta_{PN}}. \tag{12}
$$

Equation (12) uses the physical duration in the compact pressure term. The correction uses the cell mobility $V/D_{PP}$ in the pressure conductances. For the first pass, solve the pressure increment equation and apply the complete velocity and face corrections. With $\delta\mathbf{Q}$ equal to the last corrected velocity increment, the next pass accounts for the neighbor response

$$
\boldsymbol{\eta}=\mathbf{D}^{-1}(\mathbf{D}-\mathbf{A}_t)\delta\mathbf{Q}. \tag{13}
$$

Add its averaged normal component times density and area to the shared flux. Solve continuity again and update the cells by

$$
\delta\mathbf{Q}_{new}=\boldsymbol{\eta}-\mathbf{D}^{-1}\mathbf{G}p'. \tag{14}
$$

Pressure receives the full increment. The coupled correction acts on local arrays and shared face strips. All ranks use the same global pressure gauge. For explicit transport the predictor is diagonal and (13) vanishes, so each stage requires one projection.

Implicit steps refresh the convective coefficients after the requested correctors. Repeat the predictor until both momentum defects from (9), divided by $MU/h$, and the largest change in normal face speed divided by $U$ are below inner_tolerance. The corrected continuity defect must meet numerics.tolerance. A failed inner solve or unstable stage terminates the job. Reduce dt if implicit iterations fail to converge.

### Adaptive damping of implicit PISO iterations

Backward Euler and Crank–Nicolson both iterate on the new velocity and pressure at fixed physical time. Near a sharp velocity gradient, successive predictors can alternate between two states. The [PISO stage](solver/time_stepping.cpp) applies under-relaxation when these iterations make little progress. The same rule applies at every admissible timestep.

Let $\mathbf{X}^{k-1}$ be the starting state of outer pass $k$ and $\widehat{\mathbf{X}}^k$ the full pressure-corrected candidate. Each state contains cell velocities, gauge pressure and oriented face mass flows. For cell $P$, let $r_{u,P}$ and $r_{v,P}$ denote the integrated momentum defects from (9). With stage duration $h$, cell mass $M$, reference speed $U$ and face area $A_f$, the solver computes the following maxima across all MPI ranks.

$$
R_u^k=\max_P\frac{|r_{u,P}|}{MU/h}
$$

$$
R_v^k=\max_P\frac{|r_{v,P}|}{MU/h}
$$

$$
R_F^k=\max_f\frac{|\widehat{F}_f^k-F_f^{k-1}|}{\rho A_f U}
$$

$$
D_k=\max(R_u^k,R_v^k,R_F^k)
$$

The solver checks corrected continuity separately against `numerics.tolerance`. It accepts the full candidate when $D_k$ is strictly below `time.inner_tolerance`. The continuity curve in the residual plot shows divergence before projection. The flux change $R_F^k$ measures how much the projected face velocities change between passes, even when both iterates satisfy continuity.

For an unsuccessful pass, the next predictor starts from

$$
\mathbf{X}^{k}=(1-\omega_k)\mathbf{X}^{k-1}+\omega_k\widehat{\mathbf{X}}^k.
$$

$$
\omega_k=
\begin{cases}
1/2 & k\geq 9\ \text{and}\ D_k\geq 0.8D_{k-1},\\
1 & \text{otherwise}.
\end{cases}
$$

The first eight passes use full updates. From pass nine onward, a decrease of 20% or less triggers averaging for that pass. Averaging two projected mass-flow fields preserves continuity because the discrete divergence is linear. Testing the full candidate before averaging prevents a smaller update from artificially satisfying the stopping criterion.

The previous physical time level and the Crank–Nicolson old transport term stay fixed. Damping changes the path to convergence within the step. It leaves the physical timestep and temporal weights intact. Explicit stages use a single projection and skip this iteration.

Rank zero reports the three defects only when the outer iteration limit is exhausted. The damping constants are fixed in the solver. If the defects keep oscillating or growing, reduce `dt`. Increasing `max_outer` is useful when the defects are still falling at the limit. Check temporal accuracy separately by comparing solutions at equal physical times with a smaller timestep.

### Five time schemes

Let $\Delta t$ be the fixed timestep. Each formula below includes a pressure projection. The stage pressure supplies the force enforcing continuity over that stage. A pressure from an interval-averaged equation may differ from instantaneous endpoint pressure.

**Forward Euler** evaluates transport at the old physical time. Use a full step with zero implicit fraction.

$$
\mathbf{K}=\mathbf{H}^{n},\qquad \theta=0. \tag{15}
$$

**Backward Euler** evaluates transport at the new physical time. It damps fast diffusive modes and requires an implicit solve.

$$
\mathbf{K}=\mathbf{0},\qquad \theta=1. \tag{16}
$$

**RK2** uses the explicit midpoint method. First project a half-step, then evaluate both convection and diffusion using the midpoint cell velocities and corrected fluxes. Start the final update from the original accepted state.

$$
\mathbf{Q}^{n+1/2}=\mathbf{Q}^n+\frac{\Delta t}{2M}(\mathbf{H}^n-\mathbf{G}p^{a}). \tag{17}
$$

$$
\mathbf{Q}^{n+1}=\mathbf{Q}^n+\frac{\Delta t}{M}(\mathbf{H}^{n+1/2}-\mathbf{G}p^{b}). \tag{18}
$$

**AB2** stores one previous transport field per velocity component. Integrating its linear extrapolation gives the following explicit source after a single Forward Euler startup.

$$
\mathbf{K}=\frac{3\mathbf{H}^n-\mathbf{H}^{n-1}}{2}. \tag{19}
$$

**Crank–Nicolson** uses the trapezoidal average. The old contribution stays frozen during all outer passes. Rapid lid startup can produce weakly damped high-frequency transients.

$$
\frac{M}{\Delta t}(\mathbf{Q}^{n+1}-\mathbf{Q}^n)=
\frac{\mathbf{H}^{n+1}+\mathbf{H}^{n}}{2}-\mathbf{G}p^s. \tag{20}
$$

### CFL and temporal resolution

The preprocessor estimates startup speed from the fastest horizontal and vertical walls. The MPI solver then reduces domain maxima for both cell speeds including walls and internal oriented face flows. Taking the larger directional sum gives the per-step Courant estimate,

$$
C=\Delta t\max\left(\frac{\max|u|}{\Delta x}+\frac{\max|v|}{\Delta y},
\frac{\max|F_x|+\max|F_y|}{\rho V}\right). \tag{21}
$$

Explicit methods include a corner diffusion allowance from the two half-cell wall distances. The safety multiplier s is one for Forward Euler and RK2 and two for AB2.

$$
s\left[C+3\frac{\mu\Delta t}{\rho}
\left(\frac{1}{\Delta x^2}+\frac{1}{\Delta y^2}\right)\right]\le C_{limit}. \tag{22}
$$

Equation (22) is a startup and runtime screen. Forward Euler with centered pure advection can still be unstable below this limit. For implicit transport the operational limit is 500 on (21). Physical time resolution and convergence of the nonlinear passes usually impose smaller steps. The code checks before stepping, at the RK midpoint and after the final projection. Invalid timesteps stop with an estimated upper bound. The timestep remains fixed throughout AB2.

## Progress, residual plots and field dumps

Open the timestamped directory printed by the runner. The terminal and **run.log** contain the same sections for input, mesh, solver, reconstruction and timing. Only rank zero reports numerical progress. Steady runs print on the first sweep, each output interval and at termination. PISO prints every physical step. Both modes flush **history.csv** after each row.

| Diagnostic | Steady | PISO |
|---|---|---|
| Horizontal and vertical momentum | Maximum unrelaxed scaled defects | Maximum scaled time-equation imbalance after the last stage |
| Predicted divergence | Before pressure correction | Before the first correction of the last accepted predictor |
| Corrected divergence | Corrected conservative face imbalance | Same physical diagnostic at the accepted time |
| CG | Pressure iterations per sweep | All pressure iterations in the accepted step, including RK stages and outer passes |
| Time | Seconds since start of solver | Physical seconds, last step wall seconds and cumulative solver wall seconds |

The terminal reports the physical timestep and target time separately. Step wall time includes scheduled intermediate rank writes. The run summary includes MPI startup, reconstruction and figure generation. Explicit momentum defects can be near machine precision while temporal truncation error is large. Inspect changes with dt as well as residual histories.

Each successful run contains the case copy, **fields.npz** and **solution.vti**. Open the VTI in ParaView, click Apply and reset the camera. Select Surface With Edges and color by velocity magnitude. The image grid carries cell velocity, gauge pressure, vorticity and corrected divergence. The NPZ also contains both sets of oriented face mass flows. Arrays use x as the first axis and y as the second. VTU-style reconstruction is unnecessary on a uniform rectangular grid.

With plots enabled the final directory includes:

- **residuals.png** overlays both momentum components and continuity before projection on one logarithmic axis. The CSV retains corrected divergence for conservation checks. The transient log shows local date and time, physical time, step duration and cumulative solver wall time.

For PISO, set `gif = true` and `gif_fps = 20` under `[output]`. Install FFmpeg with libx264 on your PATH to also save matching H.264 MP4 files beside each GIF. Both formats use gif_fps. When gif is omitted, animation generation follows `plots` and defaults to 20 fps. The runner streams each saved state including the final step into **animations/velocity.gif**, **animations/streamlines.gif** and **animations/pressure.gif**. Choose a save_interval smaller than the step count for multiple frames. Velocity magnitude spans zero to the largest saved cell magnitude. Pressure limits are symmetric about zero using the largest saved absolute gauge pressure. Both scales stay fixed across frames. Matplotlib MathText renders the equations and SI labels without a separate TeX installation.

- **u.png**, **v.png**, **pressure.png** and **umag.png** each show one field at equal physical axis scale. The canvas adapts to the domain dimensions.
- **vectors.png** and **streamlines.png** overlay velocity arrows and instantaneous streamlines separately on the same velocity magnitude scale as **umag.png**.
- **partitions.png** with actual per-rank cell counts and block extents.

For transient runs, open **flow.pvd** to animate saved states in ParaView. Each intermediate step folder has a VTI and NPZ. The last time always appears, even when steps is not divisible by save_interval. Each rank writes its owned cells temporarily to block_RANK.bin. The serial postprocessor validates coverage, finite values, identical interface flows and impermeable walls, then exports each frame. After successful assembly it removes the temporary rank files. A failed run can retain unprocessed blocks for diagnosis. Disk usage during simulation scales with the number of scheduled dumps. Use a coarser save interval on million-cell cases.

## Verification and regression

Run `python -B -m unittest discover -s tests` after rebuilding. The MPI tests exercise rectangular partitions with remainder cells, gauge fixing, PCG choices, SIMPLEC agreement, all five integrators, CFL rejection, plots, cleanup and time-series indexing. The velocity benchmark for a steady square case uses [Ghia, Ghia and Shin (1982)](https://doi.org/10.1016/0021-9991(82)90058-4). Transient output skips the steady benchmark overlay.

For temporal verification start the 8 × 6 cavity from rest with Re 10 and central convection. Compare the combined velocity components at 0.08 seconds after 16, 32 and 64 equal steps. The discrete self-convergence estimate is

$$
p_t=\log_2\frac{\Vert\mathbf{Q}_{16}-\mathbf{Q}_{32}\Vert_2}
{\Vert\mathbf{Q}_{32}-\mathbf{Q}_{64}\Vert_2}. \tag{23}
$$

| Method | Expected order | Measured velocity order |
|---|---:|---:|
| Forward Euler | 1 | 1.026 |
| Backward Euler | 1 | 0.975 |
| Midpoint RK2 | 2 | 2.060 |
| AB2 | 2 | 2.036 |
| Crank–Nicolson | 2 | 2.001 |

The same test compares one and two ranks at 16 steps. The 16-rank 1000 × 1000 Re 200 startup used Backward Euler at 1e-5 s with two correctors. The first two steps required 18 and 17 outer passes. Corrected continuity was below 6e-14 in both. These are short startup checks. They do not establish pressure order or a timestep-independent long-time solution.


A 40 × 40 unit cavity with first-order upwind at Re 100 reached 1e-6 in 651 sweeps on 1 and 18 ranks. Peak inter-run differences in u, v and pressure were 2.22e-16 m/s, 1.67e-16 m/s and 3.61e-16 Pa. The 18-rank peak divergence was 5.55e-15 1/s. Maximum errors at five interior stations per component were 0.01866 and 0.01648 in lid speed units against [Ghia, Ghia and Shin (1982), Tables I and II](https://doi.org/10.1016/0021-9991(82)90058-4).

Original Jacobi PCG single-run solver timings excluding launch and plotting were 0.477 s on one rank and 24.635 s on 18. With only about 89 cells per rank, pressure reductions dominate. For a speed study compare identical grids, methods and tolerances on 1 × 1, 2 × 2, 3 × 2, 4 × 3 and 6 × 3 blocks. Run one case at a time. Inspect CG counts and wall seconds. MPI ranks request processes, and macOS schedules them across the available cores.

The rectangular test checks unequal dx and dy and all four wall speeds on 11 × 7 cells across 1, 6 and 18 ranks. These are decomposition and benchmark checks. Further work includes scalable pressure preconditioning, higher-order halo widths, 3D blocks and inlet/outlet conditions. The existing Lid_Driven_Cavity project provides the additional physics and solver references.
