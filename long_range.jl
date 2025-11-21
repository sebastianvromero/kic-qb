using ITensors, ITensorMPS
using Plots
using Base.Threads

function entropy_von_neumann_parallel(psi::MPS, sites::Vector{T}) where T<:Index
  N = length(sites)
  SvN = zeros(Float64, N)

  # Bonds 1 to N-1 (standard cuts)
  Threads.@threads for b in 1:N-1
    psi_copy = copy(psi)
    orthogonalize!(psi_copy, b)
    _, S = svd(psi_copy[b], (linkind(psi_copy, b), sites[b + 1]))
    Svals = [s^2 for s in diag(S)]
    SvN[b] = sum(-p * log2(p) for p in Svals if p > 1e-12)
  end
  println(SvN)

  # Final bond N ↔ 1 (PBC cut)
  psi_copy = copy(psi)
  orthogonalize!(psi_copy, N)
  _, S = svd(psi_copy[N], (linkind(psi_copy, 1), sites[N]))  # cut between N and 1
  Svals = [s^2 for s in diag(S)]
  SvN[N] = sum(-p * log2(p) for p in Svals if p > 1e-12)

  # # println("Bond entropies (including periodic bond N ↔ 1):")
  # for (i, S) in enumerate(SvN)
  #   println("Bond $(i): $S")
  # end
  println("")

  return sum(SvN)
end

let
  N = 20
  tau = 1.0
  ttotal = N
  J = π / 4
  b = -π / 4
  α = 6  # Power-law decay exponent. Use Inf for KIC
  cutoff = 1e-4

  sites = siteinds("Qubit", N)

  # Cache σx and σz operators
  σx_ops = [op("σx", s) for s in sites]
  σz_ops = [op("σz", s) for s in sites]

  # Initial state: eigenstate of σy
  init_config = [(state(sites[j], "0") - im * state(sites[j], "1")) / √2 for j in 1:N]
  psi = MPS(init_config)
  orthogonalize!(psi, 1)

  # Build time evolution gates (cached)
  gates = ITensor[]

  # Long-range interactions
  for j in 1:N
    for k in j+1:N
      dist = min(k - j, N - (k - j)) # k - j (for OBC)
      J_eff = J / dist^α
      if J_eff != 0
        push!(gates, exp(-1im * tau * J_eff * σz_ops[j] * σz_ops[k]))
      end
    end
  end

  # Local X rotations
  for j in 1:N
    push!(gates, exp(-1im * tau * b * σx_ops[j]))
  end

  times = collect(0:tau:ttotal)
  T = length(times)

  expectations = zeros(T)
  entropies = zeros(T)

  for (i, t) in enumerate(times)
    expectations[i] = sum(expect(psi, "σy")) / (2N) + 0.5
    entropies[i] = entropy_von_neumann_parallel(psi, sites)

    # println("t = $t ⟨σy⟩ = $(expectations[i])  Entropy = $(entropies[i])")

    t ≈ ttotal && break
    psi = apply(gates, psi; cutoff)
  end

  # Plot ⟨σy⟩
  plot(times, expectations, label="⟨σy⟩", xlabel="Time", lw=2, legend=:bottomleft)
  display(current())

  # Plot entanglement entropy
  println(entropies)

  plot(times, entropies, label="Entanglement Entropy", xlabel="Time", lw=2, legend=:bottomright)
  display(current())
end
