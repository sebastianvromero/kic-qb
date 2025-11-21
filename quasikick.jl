using ITensors, ITensorMPS
using Plots
using Printf

# =========================================================
# Centered Blackman kicks (Strang-symmetric, maximally prebuilt)
#   Per period:  DOWN[-dt/2,0] → HI(1−dt) → UP[0,dt/2]; measure after UP
#
#   Strang per half-slice:
#     Z(θ/2) → XX(odd, JΔ/2) → XX(even, JΔ) → XX(odd, JΔ/2) → Z(θ/2)
#   Strang on the flat HI(1−dt):
#     XX(odd, J(1−dt)/2) → XX(even, J(1−dt)) → XX(odd, J(1−dt)/2)
# =========================================================

# -------- Blackman window (even), normalized over FULL width dt --------
Φ(t, dt)      = 21/50 + 0.5*cos(2π*t/dt) + (2/25)*cos(4π*t/dt)
ϕ_norm(t, dt) = Φ(t, dt) / (21*dt/50)              # ∫_{-dt/2}^{dt/2} ϕ = 1

# -------- Closed-form gate constructors (zero exp(op)) --------
function gate_xx_closed_form(si, sj, θ)
    Ii = op("Id", si); Ij = op("Id", sj)
    Xi = op("X",  si); Xj = op("X",  sj)
    return cos(θ) * (Ii * Ij) - 1im * sin(θ) * (Xi * Xj)
end

function onsite_pauli_gate(si, pauli::String, θ)
    @assert pauli == "X" || pauli == "Y" || pauli == "Z"
    Ii = op("Id", si); Pi = op(pauli, si)
    return cos(θ) * Ii - 1im * sin(θ) * Pi
end

# -------- Cache keys & structures --------
@inline quantize_angle(θ::Float64, tol::Float64) = (θ == 0.0 ? 0.0 : round(θ / tol) * tol)

mutable struct GateCaches
    xx_layers::Dict{Float64,Tuple{Vector{ITensor},Vector{ITensor}}} # angle → (odd,even)
    z_lists::Dict{Float64,Vector{ITensor}}                          # angle → [Z(θ) at all N sites]
    function GateCaches()
        new(Dict{Float64,Tuple{Vector{ITensor},Vector{ITensor}}}(),
            Dict{Float64,Vector{ITensor}}())
    end
end

# Build/fetch odd/even XX layers at angle θ
function get_xx_layers!(C::GateCaches, sites, θ; pbc::Bool=true, tol::Float64=1e-14)
    qθ = quantize_angle(θ, tol)
    if haskey(C.xx_layers, qθ); return C.xx_layers[qθ]; end
    N = length(sites)
    last = pbc ? N : N - 1
    odd  = ITensor[]; sizehint!(odd,  cld(last,2))
    even = ITensor[]; sizehint!(even, fld(last,2))
    for i in 1:2:last
        j = (i == N) ? 1 : i + 1
        push!(odd, gate_xx_closed_form(sites[i], sites[j], qθ))
    end
    for i in 2:2:last
        j = (i == N) ? 1 : i + 1
        push!(even, gate_xx_closed_form(sites[i], sites[j], qθ))
    end
    C.xx_layers[qθ] = (odd, even)
    return C.xx_layers[qθ]
end

# Build/fetch the N on-site Z(θ) gates (one per site)
function get_z_list!(C::GateCaches, sites, θ; tol::Float64=1e-14)
    qθ = quantize_angle(θ, tol)
    if haskey(C.z_lists, qθ); return C.z_lists[qθ]; end
    N = length(sites)
    lst = ITensor[]; sizehint!(lst, N)
    for i in 1:N
        push!(lst, onsite_pauli_gate(sites[i], "Z", qθ))
    end
    C.z_lists[qθ] = lst
    return lst
end

# -------- Precompute θ-grid once & deduplicate θ for Z-cache --------
# Returns (Δ, t_mid[1..m], θZ[1..m], unique_θZ::Vector)
function precompute_half_angles(dt::Float64, b::Float64, m::Int)
    @assert m >= 1
    Δ = (dt/2) / m
    tmid  = [ (n - 0.5) * Δ for n in 1:m ]                  # in [0, dt/2]
    θZ    = [ b * ϕ_norm(t, dt) * Δ for t in tmid ]         # area per slice
    # Deduplicate with a tolerance matching quantization
    tol = 1e-14
    uniq = Float64[]
    for θ in θZ
        qθ = quantize_angle(θ, tol)
        if isempty(uniq) || abs(qθ - uniq[end]) > 0.0
            push!(uniq, qθ)
        else
            push!(uniq, qθ) # keep alignment; Dict will reuse objects
        end
    end
    return Δ, tmid, θZ, uniq
end

# -------- Strang-symmetric ONE half-window gate sequence (UP == DOWN) --------
function build_halfwindow_sequence_strang!(
    seq::Vector{ITensor}, C::GateCaches, sites;
    J, b, dt, trotter_steps::Int,
    pbc::Bool=true, tol::Float64=1e-14
)
    empty!(seq)
    @assert trotter_steps >= 1
    Δ, tmid, θZ_list, _ = precompute_half_angles(dt, b, trotter_steps)

    # Reserve roughly per slice: 2×Z lists + 3×bond layers
    N = length(sites); nbonds = pbc ? N : N - 1
    sizehint!(seq, trotter_steps * (2N + 3nbonds))  # rough overestimate

    # Prebuild bond layers we will reuse each slice
    odd_half, even_half = get_xx_layers!(C, sites, J*(Δ/2); pbc=pbc, tol=tol)
    odd_full, even_full = get_xx_layers!(C, sites, J*Δ;     pbc=pbc, tol=tol)

    # Build Strang-symmetric slices
    for n in 1:trotter_steps
        θ = θZ_list[n]
        if θ != 0.0
            append!(seq, get_z_list!(C, sites, θ/2; tol=tol))  # Z half-step
        end
        append!(seq, odd_half)                                  # odd half
        append!(seq, even_full)                                 # even full
        append!(seq, odd_half)                                  # odd half
        if θ != 0.0
            append!(seq, get_z_list!(C, sites, θ/2; tol=tol))  # Z half-step
        end
    end

    # Sanity: midpoint integral ≈ 1/2
    half_int = sum(ϕ_norm(t, dt) * Δ for t in tmid)
    @printf "Half integral (dt=%.6f, m=%d): ≈ %.12f (target 0.5)\n" dt trotter_steps half_int
    return seq
end

# -------- Bundle prebuilt sequences for a given dt (Strang everywhere) --------
struct PeriodSequences
    U_half::Vector{ITensor}   # UP=DOWN
    U_flat::Vector{ITensor}   # HI(1−dt) as Strang block
    U_period::Vector{ITensor} # [U_half; U_flat; U_half]
end

function build_period_sequences_strang(
    sites; J, b, dt, trotter_steps::Int,
    pbc::Bool=true, ang_tol::Float64=1e-14
)
    C = GateCaches()

    # Half windows: Strang per slice
    U_half = ITensor[]
    build_halfwindow_sequence_strang!(
        U_half, C, sites; J=J, b=b, dt=dt,
        trotter_steps=trotter_steps, pbc=pbc, tol=ang_tol
    )

    # Flat HI window: Strang across odd/even with total angle θ_tot = J*(1-dt)
    U_flat = ITensor[]
    if 1 - dt > 0
        θ_tot = J * (1 - dt)
        odd_half, even_half = get_xx_layers!(C, sites, θ_tot/2; pbc=pbc, tol=ang_tol)
        odd_full, even_full = get_xx_layers!(C, sites, θ_tot;   pbc=pbc, tol=ang_tol)
        append!(U_flat, odd_half); append!(U_flat, even_full); append!(U_flat, odd_half)
    end

    U_period = ITensor[]
    sizehint!(U_period, length(U_half) + length(U_flat) + length(U_half))
    append!(U_period, U_half); append!(U_period, U_flat); append!(U_period, U_half)

    return PeriodSequences(U_half, U_flat, U_period)
end

# -------- Observable (same as your ramp code) --------
function build_energy_observable(sites)
    N = length(sites)
    H = OpSum()
    for i in 1:N; H += 0.5, "Z", i; end
    H += 0.5 * N, "Id", 1
    return MPO(H, sites)
end

# -------- Optional: compile the full period to an MPO (do heavy work once) --------
# function compile_period_to_mpo(sites, U_period; cutoff=1e-12, maxdim=∞)
#     # Build an MPO approximating the time-ordered product represented by U_period,
#     # compress it once with a tight cutoff, then reuse that MPO in the loop.
#     # return M_period::MPO
# end

# -------- Evolution driver: one prebuilt apply per period (Strang) --------
function evolve_centered_blackman_kicks_prebuilt(
    N::Int, num_kicks::Int;
    J=π/4, b=-π/4, dt::Float64=0.1,
    trotter_steps::Int=1000,             # slices per half-window
    cutoff::Float64=1e-5, maxdim::Int=200, pbc::Bool=true,
    ang_tol::Float64=1e-14
)
    s   = siteinds("Qubit", N)
    psi = productMPS(s, ["1" for _ in 1:N])

    # Strang-symmetric builders
    seqs = build_period_sequences_strang(
        s; J=J, b=b, dt=dt, trotter_steps=trotter_steps,
        pbc=pbc, ang_tol=ang_tol
    )

    H_obs = build_energy_observable(s)

    energies = Float64[]                 # store energy *density* at t=0,1,2,...
    push!(energies, 0.0)                 # initial product state energy density

    # Convenience: function to compute total energy (not per site)
    E_total() = real(inner(psi, Apply(H_obs, psi)))  # total ⟨H⟩

    for k in 1:num_kicks
        psi = apply(seqs.U_period, psi; cutoff=cutoff, maxdim=maxdim)
        normalize!(psi)

        E_k = E_total()                  # total energy after this kick
        e_k_density = E_k / N
        push!(energies, e_k_density)

        @printf "Kick %d done (E_total = %.6f)\r" k e_k_density
    end
    println()  # newline after the \r prints
    return energies
end

# ---------------- Run & plot (same dt set as your ramp script) ----------------
let
    N = 20
    num_kicks = N
    TROTTER_STEPS = 200

    cutoff = 1e-10
    maxdim = 2000
    ang_tol = 1e-12

    for dt in (0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25)
        energies = evolve_centered_blackman_kicks_prebuilt(
            N, num_kicks; J=π/4, b=-π/4, dt=dt,
            trotter_steps=TROTTER_STEPS, pbc=true,
            cutoff=cutoff, maxdim=maxdim, ang_tol=ang_tol
        )

        println("\ndt = $dt, trotter_steps = $(TROTTER_STEPS)")
        println(energies)  # energy per site at times 0..num_kicks

        plt = plot(
            0:num_kicks, energies;
            xlabel = "Kicks (t = 0, 1, 2, ...)",
            ylabel = "Energy / N (dt=$(dt), m=$(TROTTER_STEPS))",
            title  = "Centered Blackman kicks (Strang; cached odd/even XX; midpoint θZ)",
            legend = false, ylim = (0, 1)
        )
        display(plt)
    end
end
