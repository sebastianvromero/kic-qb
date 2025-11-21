using ITensors, ITensorMPS
using Statistics
using Random
using Printf
using Plots
# Uncomment for multithreading
# using Base.Threads

# Reproducible RNG
rng = MersenneTwister(13)

# Simulation parameters
N = 20               # Number of sites
tau = 1.0            # Kick interval
ttotal = N           # Total time
cutoff = 1e-3        # Truncation cutoff
ndis = 10            # Disorder realizations
J = π / 4            # Base coupling
b = -π / 4           # Transverse field strength
maxJ = J / 2         # Disorder strength
times = 0.0:tau:ttotal
T = length(times)

# Result array: each row = one realization, each col = time step
sigz_data = zeros(ndis, T)

# Simulation loop
# Threads.@threads for dis in 1:ndis   # Uncomment for multithreading
for dis in 1:ndis
  println("\nDisorder realization $dis")

  # Disordered couplings J_i ∈ [J - maxJ, J + maxJ]
  Ji = [J + maxJ * (2 * rand(rng) - 1) for _ in 1:N]

  # Create site indices and cache operators
  sites = siteinds("Qubit", N)
  σz = [op("σz", s) for s in sites]
  σx = [op("σx", s) for s in sites]

  # Prebuild gates (XX + Z rotations)
  gates = ITensor[]

  # Add nearest-neighbor XX gates (periodic)
  for j in 1:N
    j_next = j % N + 1
    h = Ji[j] * σz[j] * σz[j_next]
    push!(gates, exp(-1im * tau * h))
  end

  # Add Z rotation gates
  for j in 1:N
    h = b * σx[j]
    push!(gates, exp(-1im * tau * h))
  end

  # Initialize state to eigenstate of σy: (|0⟩ - i|1⟩)/√2
  psi = MPS(sites)
  for j in 1:N
    psi[j] = (state(sites[j], "0") - im * state(sites[j], "1")) / √2
  end

  # Time evolution loop
  for (ti, t) in enumerate(times)
    sigz = sum(expect(psi, "σy")) / (2N) + 0.5
    sigz_data[dis, ti] = sigz
    @printf("t = %2.1f  ⟨σy⟩ = %.6f\n", t, sigz)

    t ≈ ttotal && break

    psi = apply(gates, psi; cutoff)
    # normalize!(psi)           # Optional: only if instability appears
  end
end

# Compute mean and std across realizations (vectorized)
means = mean(sigz_data, dims=1)[:]
stds = std(sigz_data, dims=1)[:]

# Print summary
println("\n[mean, std] of ⟨σy⟩ at each time:")
for (ti, t) in enumerate(times)
  m, s = round(means[ti], digits=6), round(stds[ti], digits=6)
  println("[$m, $s],")
end

# Plot with shaded error ribbon (±1 std)
plot(times, means;
     ribbon = stds,
     label = "⟨σy⟩ (mean ± std)",
     xlabel = "Time",
     ylabel = "⟨σz⟩",
     lw = 2,
     legend=:bottomright,
     title = "Disorder-Averaged ⟨σy⟩",
     size=(700, 400))

display(current())
