using ITensors, ITensorMPS
using Plots
using Printf

# =========================================================
# Model:
#   H0  = Σ_i Z_i                (used ONLY during the ramp on [-dt, 0])
#   HI  = J Σ_i X_i X_{i+1}      (interaction between kicks; duration = 1 each period)
#   HK  = b Σ_i Z_i              (instantaneous kick at natural times t = 1,2,... ; 0 excluded)
#
# Schedule:
#   1) Ramp from t=-dt to t=0 with λ(t) (time-ordered, Strang-split per slice)
#   2) Then for k = 1..num_kicks: evolve HI for time 1, then apply kick
#
# Gates are built via exact closed forms:
#   exp(-i θ X⊗X) = cosθ * (I⊗I) - 1im * sinθ * (X⊗X)
#   exp(-i θ P)   = cosθ * I      - 1im * sinθ * P        (P ∈ {X,Y,Z})
# =========================================================

# ---------------------------
# Helpers: gate constructors
# ---------------------------

# Two-site XX gate: exp(-i * theta * X_i X_{i+1})
function gate_xx_closed_form(si, sj, theta)
    Ii = op("Id", si)
    Ij = op("Id", sj)
    Xi = op("X",  si)
    Xj = op("X",  sj)
    I2 = Ii * Ij
    XX = Xi * Xj
    return cos(theta) * I2 - 1im * sin(theta) * XX
end

# Build all two-site XX gates for a given theta (PBC optional)
function build_xx_gates(sites, theta; pbc::Bool=true)
    N = length(sites)
    gates = ITensor[]
    last = pbc ? N : N - 1
    for i in 1:last
        j = (i == N) ? 1 : i + 1
        push!(gates, gate_xx_closed_form(sites[i], sites[j], theta))
    end
    return gates
end

# One-site Pauli gate: exp(-i * theta * P) via closed form (P ∈ {X,Y,Z})
function build_onsite_gates(sites, pauli::String, theta)
    gates = ITensor[]
    @assert pauli == "X" || pauli == "Y" || pauli == "Z" "Unsupported pauli=$pauli"
    for i in 1:length(sites)
        Ii = op("Id", sites[i])
        Pi = op(pauli,  sites[i])
        push!(gates, cos(theta) * Ii - 1im * sin(theta) * Pi)
    end
    return gates
end

# ------- small helper: one-site MPO like Z_i or Id_i -------
function one_site_mpo(sites, opname::String, i::Int)
    H = OpSum()
    H += 1.0, opname, i
    return MPO(H, sites)
end

# Observable: sum_i (1/2) Z_i + (1/2) N * I  (∈ [0,1])
function build_energy_observable(sites)
    N = length(sites)
    H = OpSum()
    for i in 1:N
        H += 0.5, "Z", i
    end
    H += 0.5 * N, "Id", 1
    return MPO(H, sites)
end

# -----------------------------------------------
# Polynomial schedule λ(t) on (-dt, 0):
# λ(t) = 0 (t ≤ -dt); 3x^2 - 2x^3 with x=(t+dt)/dt ∈ (0,1); 1 (t ≥ 0)
# -----------------------------------------------
@inline function lambda_poly(t, dt)
    if t <= -dt
        return 0.0
    elseif t >= 0.0
        return 1.0
    else
        x = (t + dt) / dt
        return 3x^2 - 2x^3
    end
end

# ---------------------------------------------------------
# Ramp on [-dt, 0] with Strang splitting inside each slice:
# For each slice n (Δt = dt/m, t_mid = -dt + (n-0.5)Δt):
#   U_n ≈ exp[-i (Δt/2)(1-λ_n) Σ Z]
#          · exp[-i (Δt λ_n J) Σ XX]
#          · exp[-i (Δt/2)(1-λ_n) Σ Z]
# The total ramp is ∏_n U_n (earliest slice first).
# ---------------------------------------------------------
function build_ramp_polynomial_Z_to_XX(sites; J, dt, m::Int, pbc::Bool)
    @assert m >= 1 "trotter_steps (m) must be ≥ 1 for the ramp"
    Δt = dt / m
    ramp = ITensor[]  # earliest slice first

    for n in 1:m
        t_mid = -dt + (n - 0.5) * Δt
        λ = lambda_poly(t_mid, dt)

        θZ_half = 0.5 * (1 - λ) * Δt      # half-step for onsite Z
        θXX     =        λ * Δt * J       # full step for XX

        if θZ_half != 0.0
            append!(ramp, build_onsite_gates(sites, "Z", θZ_half))
        end
        if θXX != 0.0
            append!(ramp, build_xx_gates(sites, θXX; pbc=pbc))
        end
        if θZ_half != 0.0
            append!(ramp, build_onsite_gates(sites, "Z", θZ_half))
        end
    end
    return ramp
end

# ---------------------------------------------------------
# Evolution driver:
#   - Apply ONLY the ramp on [-dt,0]  → U_λ(dt)
#   - Then for k = 1..num_kicks:
#         evolve HI for time 1 (→ exp(-i J Σ XX)), then apply kick
#
# Returns: energies at times {0, 1, 2, ..., num_kicks}
# (first point is after the ramp at t=0, then after each kick)
# ---------------------------------------------------------
function evolve_ramp_then_natural_kicks_xxZ(
    N::Int, num_kicks::Int;
    J=π/4, b=-π/4, dt::Float64=0.1,
    cutoff=1e-5, maxdim::Int=400, pbc::Bool=true, trotter_steps::Int=1,
    ramp_cutoff::Float64=1e-12           # tighter truncation only during the ramp
)
    @assert trotter_steps >= 1 "trotter_steps must be ≥ 1 (Strang ramp uses slices)"
    # Lattice & initial product state |1⟩^{⊗N}
    s = siteinds("Qubit", N)
    psi = productMPS(s, ["1" for _ in 1:N])
    psi0 = copy(psi)  # keep the initial state for fidelity check

    # Build Strang-sliced ramp
    U_ramp = build_ramp_polynomial_Z_to_XX(s; J=J, dt=dt, m=trotter_steps, pbc=pbc)

    # Gates for the bulk periods
    U_I_full = build_xx_gates(s, J; pbc=pbc)    # HI for duration 1
    U_K      = build_onsite_gates(s, "Z", b)    # kick HK

    # Observable
    H_obs = build_energy_observable(s)

    # ---------- Sanity prints: accumulated angles over the ramp ----------
    Δt = dt / trotter_steps
    acc_Z  = 0.0
    acc_XX = 0.0
    for n in 1:trotter_steps
        t_mid = -dt + (n - 0.5) * Δt
        λ = lambda_poly(t_mid, dt)
        acc_Z  += (1 - λ) * Δt
        acc_XX += λ * Δt * J
    end
    @printf "RAMP totals  (dt=%.6f):  Σ(1-λ)Δt ≈ %.6f   ΣλΔt·J ≈ %.6f\n" dt acc_Z acc_XX

    # Energies from t = 0 onward
    energies = Float64[]

    # Step 1: ramp only (reach t = 0) — use tighter cutoff so slices aren't truncated away
    psi = apply(U_ramp, psi; cutoff=ramp_cutoff, maxdim=maxdim)
    normalize!(psi)

    # ---------- Sanity check: fidelity & ⟨Z_i⟩ right after the ramp ----------
    ov  = inner(psi0', psi)                # MPS•MPS (fine)
    fid = abs(ov)^2
    println("Fidelity with initial state after ramp: ", fid)
    for i in 1:N
        Zi = one_site_mpo(s, "Z", i)
        # use Apply to avoid priming warnings
        println("⟨Z[$i]⟩ @ t=0 = ", real(inner(psi, Apply(Zi, psi))))
    end

    # Record energy at t = 0 (post-ramp)  — use Apply to avoid warning
    push!(energies, real(inner(psi, Apply(H_obs, psi))) / N)
    println("Completed ramp [-dt,0]; starting kicks at t = 1,2,...")

    # Step 2: natural-time kicks (per period: HI(1) then kick)
    U_period = vcat(U_I_full, U_K)

    for k in 1:num_kicks
        psi = apply(U_period, psi; cutoff=cutoff, maxdim=maxdim)
        normalize!(psi)
        push!(energies, real(inner(psi, Apply(H_obs, psi))) / N)  # energy after k-th kick
        print("Kick $k done\r")
    end

    return energies
end

# -----------------
# Run & plot
# -----------------
let
    N = 20
    num_kicks = N
    TROTTER_STEPS = 200   # ramp time resolution (increase to reduce Trotter/time-step error)

    for dt in (0.1, 0.25, 0.5, 0.75, 1.0)
        energies = evolve_ramp_then_natural_kicks_xxZ(
            N, num_kicks; J=π/4, b=-π/4, dt=dt,
            trotter_steps=TROTTER_STEPS, pbc=true,
            cutoff=1e-10, maxdim=2000,
            ramp_cutoff=1e-12          # keep tight so small-angle slices aren't truncated away
        )

        println("\ndt = $dt, trotter_steps = $(TROTTER_STEPS)")
        println(energies)

        plt = plot(
            0:num_kicks, energies;
            xlabel = "Kicks (t = 0, 1, 2, ...)",
            ylabel = "Energy / N (dt=$(dt), m=$(TROTTER_STEPS))",
            title  = "Ramp [-dt,0] with λ(t) (Strang per slice);  HI = J Σ XX;  HK = b Σ Z",
            legend = false,
            ylim   = (0, 1)
        )
        display(plt)
    end
end
