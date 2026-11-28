#=
# Thermomechanical cyclic loading
When a metal is loaded cyclically into the plastic regime, most of the plastic work is dissipated as heat.
In this tutorial, we simulate a flat steel dogbone specimen subjected to 20 strain-controlled load cycles,
and solve for the displacements, ``\boldsymbol{u}``, and the temperature, ``T``, monolithically.
The specimen is thin, so we assume plane stress and a constant temperature through the thickness.

The full script without intermediate comments is available at the
[bottom of this page](@ref thermomechanical_dogbone_plain_program).

## Governing equations
The mechanical problem is the standard quasi-static equilibrium,
```math
\int_\Omega \left[\boldsymbol{\delta u}\otimes\nabla\right]^\mathrm{sym} : \boldsymbol{\sigma}\ \mathrm{d}\Omega = 0
```
where the stress, ``\boldsymbol{\sigma}``, is given by an elastoplastic material model with combined isotropic and
kinematic hardening, evaluated for the mechanical strain,
``\boldsymbol{\varepsilon}_\mathrm{m} = \boldsymbol{\varepsilon} - \alpha [T - T_\infty] \boldsymbol{I}``,
where ``\alpha`` is the thermal expansion coefficient and ``T_\infty = 20\ ^\circ\mathrm{C}`` the ambient
(and initial) temperature. All material parameters are assumed independent of the temperature.

For the thermal problem, we consider heat conduction with conductivity ``k`` and heat capacity ``\rho c``.
Heat is lost by convection to the surroundings, with the heat transfer coefficient ``h``, both from the
flat sides of the specimen (with thickness ``t``) and from its edges. Since the temperature is assumed constant
through the thickness, the convection from the flat sides becomes a volume term. A part ``\chi`` (the Taylor-Quinney
coefficient) of the plastic work rate, ``\boldsymbol{\sigma}:\dot{\boldsymbol{\varepsilon}}_\mathrm{p}``, is converted
into heat. Using backward Euler time integration, the weak form becomes
```math
\int_\Omega \delta T \left[\rho c \frac{T - {}^\mathrm{n}T}{\Delta t} + \frac{2h}{t}\left[T - T_\infty\right] - \dot{q}\right]
+ k \nabla \delta T \cdot \nabla T \ \mathrm{d}\Omega
+ \int_{\Gamma_\mathrm{R}} \delta T\ h \left[T - T_\infty\right] \mathrm{d}\Gamma = 0,
\quad \dot{q} = \frac{\chi}{\Delta t} \boldsymbol{\sigma} : \left[\boldsymbol{\varepsilon}_\mathrm{p} - {}^\mathrm{n}\boldsymbol{\varepsilon}_\mathrm{p}\right]
```
where ``{}^\mathrm{n}\bullet`` denotes the value at the previous time step, and ``\Gamma_\mathrm{R}``
are the edges of the specimen, except at the grip ends where the temperature is prescribed.
The in-plane plastic strain is calculated as ``\boldsymbol{\varepsilon}_\mathrm{p} = \boldsymbol{\varepsilon}_\mathrm{m} - \mathsf{S} : \boldsymbol{\sigma}``,
where ``\mathsf{S}`` is the plane stress elastic compliance.

We use the `Plastic` material model from
[MechanicalMaterialModels.jl](https://github.com/KnutAM/MechanicalMaterialModels.jl),
and solve for ``\sigma_{33} = 0`` in each quadrature point by using the `ReducedStressState` wrapper from
[MaterialModelsBase.jl](https://github.com/KnutAM/MaterialModelsBase.jl).
=#
using Ferrite, FerriteAssembly, VTKHDF
import MaterialModelsBase as MMB
import MechanicalMaterialModels as MMM
import CairoMakie as CM

# ## Material definition
# We use the units mm, s, N, and °C, such that stresses are given in MPa and heat in mJ (N mm).
# Our material contains the plane stress material model, the thermal parameters, and the plane stress
# elastic compliance, `S`, used to calculate the plastic strain.
struct ThermoPlastic{M, TS, T}
    material::M     # Plane stress elastoplastic material model
    S::TS           # Plane stress elastic compliance [1/MPa]
    α::T            # Thermal expansion coefficient [1/°C]
    ρc::T           # Heat capacity [MPa/°C = mJ/(mm³ °C)]
    k::T            # Thermal conductivity [mW/(mm °C)]
    h::T            # Heat transfer coefficient [mW/(mm² °C)]
    t::T            # Thickness [mm]
    T∞::T           # Ambient temperature [°C]
    χ::T            # Taylor-Quinney coefficient [-]
end
function ThermoPlastic(; elastic, yield, isotropic, kinematic, α, ρc, k, h, t, T∞, χ)
    plastic = MMM.Plastic(; elastic, yield, isotropic, kinematic)
    material = MMB.ReducedStressState(MMB.PlaneStress(), plastic)
    elastic_ps = MMB.ReducedStressState(MMB.PlaneStress(), elastic)
    _, De, _ = MMB.material_response(elastic_ps, zero(SymmetricTensor{2, 2}), MMB.initial_material_state(elastic))
    return ThermoPlastic(material, inv(De), α, ρc, k, h, t, T∞, χ)
end;

# In each quadrature point, we save the state of the material model and the in-plane plastic strain.
function FerriteAssembly.create_cell_state(m::ThermoPlastic, cv::NamedTuple, args...)
    s = (material = MMB.initial_material_state(m.material), ϵp = zero(SymmetricTensor{2, 2}))
    return [s for _ in 1:getnquadpoints(cv.u)]
end
FerriteAssembly.allocate_cell_cache(m::ThermoPlastic, args...) = MMB.allocate_material_cache(m.material);

# ## Element routine
# To solve the problem monolithically with Newton iterations, we need the full tangent stiffness, including the
# coupling terms. The derivative of the mechanical strain with respect to the temperature is ``-\alpha \boldsymbol{I}``,
# giving the stiffness contribution ``\partial \boldsymbol{\sigma}/\partial T = -\alpha \mathsf{D}:\boldsymbol{I}``,
# where ``\mathsf{D}`` is the algorithmic tangent stiffness. The heat source, ``\dot{q}``, depends on the mechanical strain,
# both directly through the stress and the plastic strain, giving
# ```math
# \frac{\partial \dot{q}}{\partial \boldsymbol{\varepsilon}_\mathrm{m}} = \frac{\chi}{\Delta t}\left[
# \mathsf{D} : \left[\boldsymbol{\varepsilon}_\mathrm{p} - {}^\mathrm{n}\boldsymbol{\varepsilon}_\mathrm{p}\right]
# + \boldsymbol{\sigma} - \mathsf{D} : \mathsf{S} : \boldsymbol{\sigma} \right]
# ```
# where ``\partial \dot{q}/\partial \boldsymbol{\varepsilon} = \partial \dot{q}/\partial \boldsymbol{\varepsilon}_\mathrm{m}`` and
# ``\partial \dot{q}/\partial T = -\alpha\ \partial \dot{q}/\partial \boldsymbol{\varepsilon}_\mathrm{m} : \boldsymbol{I}``.
function FerriteAssembly.element_routine!(Ke, re, state, ae, m::ThermoPlastic, cv::NamedTuple, buffer)
    cvu, cvT = cv.u, cv.T
    dru, drT = dof_range(buffer, :u), dof_range(buffer, :T)
    Δt = FerriteAssembly.get_time_increment(buffer)
    aeold = FerriteAssembly.get_aeold(buffer)
    state_old = FerriteAssembly.get_old_state(buffer)
    cache = FerriteAssembly.get_user_cache(buffer)
    I2 = one(SymmetricTensor{2, 2})
    c_T = m.ρc / Δt + 2 * m.h / m.t # Coefficient for the T * δT terms
    for q_point in 1:getnquadpoints(cvu)
        dΩ = getdetJdV(cvu, q_point)
        ## Mechanical response
        ϵ = function_symmetric_gradient(cvu, q_point, ae, dru)
        T = function_value(cvT, q_point, ae, drT)
        ϵm = ϵ - m.α * (T - m.T∞) * I2
        σ, D, material_state = MMB.material_response(m.material, ϵm, state_old[q_point].material, Δt, cache)
        ## Heat source from plastic dissipation, and its derivative
        ϵp = ϵm - m.S ⊡ σ
        Δϵp = ϵp - state_old[q_point].ϵp
        q̇ = m.χ * (σ ⊡ Δϵp) / Δt
        dq̇dϵ = (m.χ / Δt) * (D ⊡ Δϵp + σ - D ⊡ (m.S ⊡ σ))
        state[q_point] = (material = material_state, ϵp = ϵp)
        ## Thermal response
        Told = function_value(cvT, q_point, aeold, drT)
        ∇T = function_gradient(cvT, q_point, ae, drT)
        qflux = -m.k * ∇T

        for (iᵤ, Iᵤ) in pairs(dru)
            ∇δNu = shape_symmetric_gradient(cvu, q_point, iᵤ)
            re[Iᵤ] += (∇δNu ⊡ σ) * dΩ
            ∇δNu_D = ∇δNu ⊡ D
            for (jᵤ, Jᵤ) in pairs(dru)
                ∇Nu = shape_symmetric_gradient(cvu, q_point, jᵤ)
                Ke[Iᵤ, Jᵤ] += (∇δNu_D ⊡ ∇Nu) * dΩ
            end
            for (jₜ, Jₜ) in pairs(drT)
                NT = shape_value(cvT, q_point, jₜ)
                Ke[Iᵤ, Jₜ] -= m.α * (∇δNu_D ⊡ I2) * NT * dΩ
            end
        end
        for (iₜ, Iₜ) in pairs(drT)
            δNT = shape_value(cvT, q_point, iₜ)
            ∇δNT = shape_gradient(cvT, q_point, iₜ)
            re[Iₜ] += (δNT * (m.ρc * (T - Told) / Δt + 2 * m.h / m.t * (T - m.T∞) - q̇) - ∇δNT ⋅ qflux) * dΩ
            for (jᵤ, Jᵤ) in pairs(dru)
                ∇Nu = shape_symmetric_gradient(cvu, q_point, jᵤ)
                Ke[Iₜ, Jᵤ] -= δNT * (dq̇dϵ ⊡ ∇Nu) * dΩ
            end
            for (jₜ, Jₜ) in pairs(drT)
                NT = shape_value(cvT, q_point, jₜ)
                ∇NT = shape_gradient(cvT, q_point, jₜ)
                Ke[Iₜ, Jₜ] += (δNT * (c_T + m.α * (dq̇dϵ ⊡ I2)) * NT + m.k * (∇δNT ⋅ ∇NT)) * dΩ
            end
        end
    end
end;

# ## Convection on the edges
# The heat loss from the edges is a Robin boundary condition (see also [Robin boundary conditions](@ref)),
# which only affects the temperature dofs.
struct Convection{T}
    h::T    # Heat transfer coefficient
    T∞::T   # Ambient temperature
end
function FerriteAssembly.facet_routine!(Ke, re, ae, bc::Convection, fv::NamedTuple, buffer)
    fvT = fv.T
    drT = dof_range(buffer, :T)
    for q_point in 1:getnquadpoints(fvT)
        dΓ = getdetJdV(fvT, q_point)
        T = function_value(fvT, q_point, ae, drT)
        for (iₜ, Iₜ) in pairs(drT)
            δNT = shape_value(fvT, q_point, iₜ)
            re[Iₜ] += δNT * bc.h * (T - bc.T∞) * dΓ
            for (jₜ, Jₜ) in pairs(drT)
                Ke[Iₜ, Jₜ] += δNT * bc.h * shape_value(fvT, q_point, jₜ) * dΓ
            end
        end
    end
end;

# ## Geometry and mesh
# The dogbone specimen has the total length 150 mm, grip width 25 mm, gauge width 10 mm, gauge length 30 mm,
# and a transition radius of 50 mm between the gauge section and the grips. The origin is placed in the center of the
# specimen, and we define the half width as a function of the ``x``-coordinate.
const L_total, W_grip, W_gauge, L_gauge, R_transition = 150.0, 25.0, 10.0, 30.0, 50.0
const x_transition = L_gauge / 2 + sqrt(R_transition^2 - (R_transition - (W_grip - W_gauge) / 2)^2)
function half_width(x)
    ξ = abs(x)
    ξ ≤ L_gauge / 2 && return W_gauge / 2
    ξ ≤ x_transition && return W_gauge / 2 + R_transition - sqrt(R_transition^2 - (ξ - L_gauge / 2)^2)
    return W_grip / 2
end;

# We create a structured mesh by mapping a rectangular grid, such that the element edges coincide
# with the start and end of the transition regions. The facetsets `"left"` and `"right"` are then the
# grip ends, while `"top"` and `"bottom"` are the specimen edges.
function create_dogbone_grid(n_scale = 1; n_grip = 8, n_transition = 16, n_gauge = 20, n_width = 8)
    counts = [n_grip, n_transition, n_gauge, n_transition, n_grip] * n_scale
    ξ_breaks = -1 .+ 2 .* cumsum([0; counts]) ./ sum(counts)
    x_breaks = [-L_total / 2, -x_transition, -L_gauge / 2, L_gauge / 2, x_transition, L_total / 2]
    function mapping(p::Vec{2})
        i = clamp(searchsortedlast(ξ_breaks, p[1]), 1, length(counts))
        x = x_breaks[i] + (p[1] - ξ_breaks[i]) * (x_breaks[i + 1] - x_breaks[i]) / (ξ_breaks[i + 1] - ξ_breaks[i])
        return Vec(x, p[2] * half_width(x))
    end
    grid = generate_grid(Quadrilateral, (sum(counts), n_width))
    transform_coordinates!(grid, mapping)
    return grid
end
grid = create_dogbone_grid();

# ## Setup
# We use linear interpolations for both fields
ip_u = Lagrange{RefQuadrilateral, 1}()^2
ip_T = Lagrange{RefQuadrilateral, 1}()
dh = DofHandler(grid)
add!(dh, :u, ip_u)
add!(dh, :T, ip_T)
close!(dh);

# The material parameters are chosen to represent a steel, with the elastoplastic parameters
# giving a reasonable cyclic response.
T∞ = 20.0
material = ThermoPlastic(;
    elastic = MMM.LinearElastic(E = 210.0e3, ν = 0.3),
    yield = 250.0,
    isotropic = MMM.Voce(Hiso = 10.0e3, κ∞ = 100.0),
    kinematic = MMM.ArmstrongFrederick(Hkin = 50.0e3, β∞ = 150.0),
    α = 12.0e-6, ρc = 3.6, k = 50.0, h = 15.0e-3, t = 3.0, T∞, χ = 0.9,
);

# The cell domain contains both fields, while the convection is applied on the edges.
qr = QuadratureRule{RefQuadrilateral}(2)
cv = (u = CellValues(qr, ip_u), T = CellValues(qr, ip_T))
fqr = FacetQuadratureRule{RefQuadrilateral}(2)
fv = (T = FacetValues(fqr, ip_T),)
edges = union(getfacetset(grid, "top"), getfacetset(grid, "bottom"))
db_cells = setup_domainbuffer(DomainSpec(dh, material, cv); threading = true)
db_edges = setup_domainbuffer(DomainSpec(dh, Convection(material.h, T∞), fv; set = edges));

# ## Boundary conditions and loading
# The left grip end is fixed, while the right grip end is moved cyclically along the specimen with the amplitude `u_max`.
# The temperature is prescribed to ``T_\infty`` at both grip ends.
u_max = 0.35            # Displacement amplitude [mm]
frequency = 0.5         # Load frequency [Hz]
num_cycles = 20
steps_per_cycle = 20
u_grip(t) = u_max * sin(2π * frequency * t)

ch = ConstraintHandler(dh)
add!(ch, Dirichlet(:u, getfacetset(grid, "left"), Returns(zero(Vec{2}))))
add!(ch, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> Vec(u_grip(t), 0.0)))
add!(ch, Dirichlet(:T, union(getfacetset(grid, "left"), getfacetset(grid, "right")), Returns(T∞)))
close!(ch);

# For checking convergence, we consider the residuals of the mechanical and thermal problems separately,
# and we use the reaction force on the right grip end for postprocessing.
# We therefore create a function to get the global dofs of a field.
function get_field_dofs(dh, field)
    dofs = Set{Int}()
    for cell in CellIterator(dh)
        union!(dofs, celldofs(cell)[dof_range(dh, field)])
    end
    return sort!(collect(dofs))
end
u_dofs = get_field_dofs(dh, :u)
T_dofs = get_field_dofs(dh, :T)
reaction_dofs = let ch_x = ConstraintHandler(dh)
    add!(ch_x, Dirichlet(:u, getfacetset(grid, "right"), Returns(0.0), [1]))
    close!(ch_x).prescribed_dofs
end;

# ## Solving
# In each time step, we solve the monolithic problem with Newton iterations, and write the displacements and the
# temperature to a single VTKHDF file. Prescribing the new displacements directly would give large strains in the
# elements next to the right grip end in the first iteration. Instead, the first iteration solves the problem linearized
# around the previous solution, ``\boldsymbol{K}\Delta\boldsymbol{a} = -\boldsymbol{r}``, with the prescribed
# dofs in ``\Delta\boldsymbol{a}`` given by the increments of the prescribed values, `Δg`.
# We also save the force (for the actual thickness) and the temperature in the center of the specimen.
function solve(dh, ch, db_cells, db_edges, material; filename = "dogbone.vtkhdf",
        tol_u = 1.0e-6, tol_T = 1.0e-8, maxiter = 20)
    a = zeros(ndofs(dh))
    apply_analytical!(a, dh, :T, Returns(material.T∞))
    aold = copy(a)
    sim_cells = Simulation(db_cells, a, aold)
    sim_edges = Simulation(db_edges, a, aold)
    K = allocate_matrix(dh)
    r = zeros(ndofs(dh))
    Δt = 1 / (frequency * steps_per_cycle)
    set_time_increment!(sim_cells, Δt)
    center = PointEvalHandler(Ferrite.get_grid(dh), [zero(Vec{2})])

    time = [0.0]
    displacement = [0.0]
    force = [0.0]
    T_center = [material.T∞]
    VTKHDFGridFile(filename, dh; temporal = true) do vtk
        write_timestep(vtk, 0.0) do io
            write_solution(io, dh, a)
        end
        for step in 1:(num_cycles * steps_per_cycle)
            t = step * Δt
            update!(ch, t)
            Δg = copy(a)
            apply!(Δg, ch)
            Δg .-= a # Increments of the prescribed values
            for iter in 1:(maxiter + 1)
                assembler = start_assemble(K, r)
                work!(assembler, sim_cells)
                work!(assembler, sim_edges)
                rf = sum(i -> r[i], reaction_dofs)
                r .+= K * Δg
                apply_zero!(K, r, ch)
                if norm(r[u_dofs]) < tol_u && norm(r[T_dofs]) < tol_T
                    push!(force, rf * material.t)
                    break
                end
                iter > maxiter && error("Newton iterations did not converge at t = $t")
                a .+= Δg .- K \ r
                fill!(Δg, 0)
            end
            update_states!(sim_cells)
            copyto!(aold, a)
            push!(time, t)
            push!(displacement, u_grip(t))
            push!(T_center, only(evaluate_at_points(center, dh, a, :T)))
            write_timestep(vtk, t) do io
                write_solution(io, dh, a)
            end
        end
    end
    return time, displacement, force, T_center
end;

time, displacement, force, T_center = solve(dh, ch, db_cells, db_edges, material);

# ## Results
# The force-displacement response shows the cyclic hardening, while the temperature in the center of the specimen
# increases with each cycle, from 20 °C to about 35 °C, as most of the plastic work is converted into heat.
# The heating rate decreases with time, as the heat losses increase with the temperature. The temperature field and the
# deformation can be visualized by opening `dogbone.vtkhdf` in e.g. ParaView.
fig = CM.Figure(size = (800, 300))
ax_f = CM.Axis(fig[1, 1]; xlabel = "Grip displacement [mm]", ylabel = "Force [kN]")
CM.lines!(ax_f, displacement, force / 1000)
ax_T = CM.Axis(fig[1, 2]; xlabel = "Time [s]", ylabel = "Center temperature [°C]")
CM.lines!(ax_T, time, T_center)
fig

using Test                                  #src
@test 33 < T_center[end] < 37             #src

#md # ## [Plain program](@id thermomechanical_dogbone_plain_program)
#md #
#md # Here follows a version of the program without any comments.
#md # The file is also available here: [`thermomechanical_dogbone.jl`](thermomechanical_dogbone.jl).
#md #
#md # ```julia
#md # @__CODE__
#md # ```
