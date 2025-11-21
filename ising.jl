using ITensors, ITensorMPS
using Plots
using Base.Threads

# Parallel von Neumann entropy over all bonds (OPTIONAL)
function entropy_von_neumann_parallel(psi::MPS, s::Vector{<:Index})
  N = length(s)
  entropies = zeros(Float64, nthreads())

  Threads.@threads for b in 2:N
    tid = threadid()
    psi_copy = copy(psi)
    orthogonalize!(psi_copy, b)
    _, S = svd(psi_copy[b], (linkind(psi_copy, b - 1), s[b]))
    for p in diag(S)
      p2 = p^2
      if p2 > 1e-12
        entropies[tid] -= p2 * log2(p2)
      end
    end
  end
  return round(sum(entropies))
end

let
  # Parameters
  N = 104
  tau = 1 / 100
  ttotal = 2.0
  cutoff = 1e-5
  J = π / 4
  b = -π / 4

  # Indices and operators
  s = siteinds("Qubit", N)
  σx = [op("σz", s[j]) for j in 1:N]
  σz = [op("σx", s[j]) for j in 1:N]

  # Time-evolution gates
  gates = ITensor[]

  for j in 1:N-1
    push!(gates, exp(-1im * tau * J * σx[j] * σx[j+1]))
  end
  push!(gates, exp(-1im * tau * J * σx[N] * σx[1]))  # periodic

  for j in 1:N
    push!(gates, exp(-1im * tau * b * σz[j]))
  end

  # Initial state (eigenstate of σy)
  psi = MPS(s)
  for j in 1:N
    # psi[j] = state(s[j], "1")  # customize if needed
    psi[j] = (state(s[j], "0") - im*state(s[j], "1"))/sqrt(2)
  end
  orthogonalize!(psi, 1)

  # Time evolution loop
  steps = collect(0:tau:ttotal)
  expectations = zeros(length(steps))
  # entropies = zeros(length(steps))  # Optional

  for (i, t) in enumerate(steps)
    expectations[i] = sum(expect(psi, "σy")) / (2N) + 0.5

    # # Compute entanglement entropy (optional)
    # entropies[i] = entropy_von_neumann_parallel(psi, s)

    @info "t = $(round(t, digits=3)), ⟨σz⟩ = $(expectations[i])"
    # @info "Entropy = $(entropies[i])"

    t ≈ ttotal && break
    psi = apply(gates, psi; cutoff)
    normalize!(psi)
  end

  # Plot ⟨σz⟩ over time
  plt1 = plot(
    steps,
    expectations;
    label = "⟨σz⟩",
    xlabel = "Time",
    ylabel = "Expectation",
    lw = 2,
    legend = :bottomright,
    title = "Time Evolution of ⟨σz⟩",
    size = (800, 400),
  )
  display(plt1)

  # # Optional: plot entanglement entropy
  # plt2 = plot(
  #     steps,
  #     entropies;
  #     label = "Entanglement Entropy",
  #     xlabel = "Time",
  #     ylabel = "Entropy",
  #     lw = 2,
  #     legend = :bottomright,
  #     title = "Entanglement Entropy Over Time",
  #     size = (800, 400)
  # )
  # vline!([N * tau, 2N * tau, 3N * tau]; label = "", linestyle = :dash, color = :gray)
  # display(plt2)

  return
end
