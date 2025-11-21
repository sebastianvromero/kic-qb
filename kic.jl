import Pkg
using ITensors, ITensorMPS
using Plots


function entropy_von_neumann(psi::MPS, N::Int)
  s = siteinds(psi)
  SvN = 0.0
  dims = [1]
  for b in 2:N
    orthogonalize!(psi, b)
    # _,S = svd(psi[b], (siteind(psi,b),))
    _,S = svd(psi[b], (linkind(psi, b-1), s[b]))
    push!(dims, dim(S, 1))
    for n in 1:dim(S, 1)
      p = S[n,n]^2
      SvN -= p * log(2, p)
    end
  end
  orthogonalize!(psi, 1)
  # _,S = svd(psi[b], (siteind(psi,b),))
  _,S = svd(psi[1], (linkind(psi, 1), s[N]))
  push!(dims, dim(S, 1))
  for n in 1:dim(S, 1)
    p = S[n,n]^2
    SvN -= p * log(2, p)
  end
  # println(dims)
  return Int(round(SvN))#/N
end

# Simulate kicked-Ising chain
let
  N = 18 # number of sites
  cutoff = 1E-3 # cutoff for MPO contraction
  tau = 1 # interval between kicks
  ttotal = 4N # total time
  J = pi / 4
  b = - pi / 4
  w0 = 1

  # Make an array of 'site' indices
  s = siteinds("Qubit", N)

  gates = ITensor[]
  # Kicked-Ising chain
  for j in 1:(N-1) # ZZ contribution
    s1 = s[j]
    s2 = s[j + 1]
    hj =
      J * op("σz", s1) * op("σz", s2)
    Gj = exp(-im * tau * hj)
    push!(gates, Gj)
  end
  # Since periodic boundary conditions are considered, Z_N Z_1 is included
  # Any more clever way of doing this? Takes more time to simulate than 
  # just a linear chain
  s1 = s[N]
  s2 = s[1]
  hj =
    J * op("σz", s1) * op("σz", s2)
  Gj = exp(-im * tau * hj)
  push!(gates, Gj)
  for j in 1:N # X contribution
    s1 = s[j]
    hj =
      b * op("σx", s1)
    Gj = exp(-im * tau * hj)
    push!(gates, Gj)
  end

  # Initialize psi to be a product state (ground state of local σy)
  psi = MPS(s)
  for j in 1:N
    psi[j] = (state(s[j], "0") - im*state(s[j], "1"))/sqrt(2)
  end

  # Compute and print <σy> at each time step
  # then apply the gates to go to the next time
  expectations = []
  entropies = []
  for t in 0.0:tau:ttotal
    sigmay = sum(expect(psi, "σy"))/2N + .5
    push!(expectations, sigmay)

    ent = entropy_von_neumann(psi, N)
    push!(entropies, ent)

    println("$t $sigmay $ent")

    t≈ttotal && break

    psi = apply(gates, psi; cutoff)
    normalize!(psi)

  end

  plt = plot(0:4N, expectations, )
  display(plt)

  plt = plot(0:4N, entropies, )
  plot!(0:4N, entropies, seriestype=:scatter)
  plot!([N-0.5], seriestype="vline")
  plot!([2N-0.5], seriestype="vline")
  plot!([3N-0.5], seriestype="vline")
  display(plt)

  return
end